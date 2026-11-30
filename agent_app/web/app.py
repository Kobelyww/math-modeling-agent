"""精简 Web 界面（phase C 人在环基础）：FastAPI + SSE 流式求解 + 台账查看。

为老 Orchestrator 主链提供 Web 入口，不耦合已移除的 native 运行时。
启动：uvicorn agent_app.web.app:app --reload
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from ..config import APP_ROOT, load_settings
from ..ledger import read_runs
from ..orchestrator import Orchestrator

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="数模多智能体协作系统（精简核心）")


class SolveRequest(BaseModel):
    question: str


class ExecuteRequest(BaseModel):
    question: str
    plan: str


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/runs")
def api_runs():
    return {"runs": read_runs(APP_ROOT / "output")}


@app.post("/api/solve")
def api_solve(req: SolveRequest):
    """SSE 流式求解：各阶段 token 实时推送，结束推送 done/errors。"""
    settings = load_settings()
    orch = Orchestrator(settings)
    q: queue.Queue = queue.Queue()

    def cb(stage: str):
        return lambda token: q.put({"stage": stage, "token": token})

    def run():
        try:
            result = orch.solve_stream(
                req.question,
                on_modeling_token=cb("modeling"),
                on_programming_token=cb("programming"),
                on_writing_token=cb("writing"),
                on_synthesis_token=cb("synthesis"),
            )
            orch._save_outputs(result)
            q.put({"done": True, "errors": result.errors,
                   "tokens": result.total_tokens,
                   "cost_usd": round(result.estimated_cost_usd, 6)})
        except Exception as exc:
            q.put({"error": str(exc)})
        finally:
            q.put(None)

    threading.Thread(target=run, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/plan")
def api_plan(req: SolveRequest):
    """人在环：先生成计划供人审阅，批准后再 /api/execute。"""
    orch = Orchestrator(load_settings())
    plan = orch.plan_only(req.question)
    return {"plan": plan}


@app.post("/api/execute")
def api_execute(req: ExecuteRequest):
    """人在环：用已批准的计划执行求解，SSE 推送进度与结果。"""
    orch = Orchestrator(load_settings())
    q: queue.Queue = queue.Queue()

    def run():
        try:
            q.put({"stage": "execute", "token": "开始按批准的计划执行…\n"})
            result = orch.solve_with_plan(req.question, pre_generated_plan=req.plan)
            orch._save_outputs(result)
            q.put({"done": True, "errors": result.errors,
                   "tokens": result.total_tokens,
                   "cost_usd": round(result.estimated_cost_usd, 6)})
        except Exception as exc:
            q.put({"error": str(exc)})
        finally:
            q.put(None)

    threading.Thread(target=run, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")