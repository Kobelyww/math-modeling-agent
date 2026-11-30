"""精简 Web 界面测试：FastAPI TestClient + mock LLM（离线）。"""
from __future__ import annotations

import os

import pytest
from langchain_core.messages import AIMessage

os.environ.setdefault("DEEPSEEK_API_KEY", "test-key-offline")

import agent_app.llm as llm_mod  # noqa: E402
import langchain_deepseek  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _MockLLM:
    def __init__(self, *a, **k):
        pass

    def _resp(self, messages):
        sys_prompt = getattr(messages[0], "content", "") if messages else ""
        if "论文写作专家" in sys_prompt:
            content = "\\documentclass{article}\\begin{document}摘要\\end{document}"
        elif "工程实现专家" in sys_prompt or "代码审查" in sys_prompt:
            content = "```python\nprint(1)\n```"
        else:
            content = "## 分析\n离线响应。"
        return AIMessage(content=content,
                         usage_metadata={"input_tokens": 5, "output_tokens": 5, "total_tokens": 10})

    def invoke(self, messages):
        return self._resp(messages)

    def stream(self, messages):
        yield self._resp(messages)

    def bind_tools(self, *a, **k):
        return self


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(langchain_deepseek, "ChatDeepSeek", _MockLLM)
    monkeypatch.setattr(llm_mod, "ChatDeepSeek", _MockLLM)
    from agent_app.web.app import app
    return TestClient(app)


def test_index(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "数模" in r.text


def test_runs_endpoint(client):
    r = client.get("/api/runs")
    assert r.status_code == 200
    assert "runs" in r.json()


def test_solve_sse(client):
    r = client.post("/api/solve", json={"question": "测试：Web 流式求解"})
    assert r.status_code == 200
    assert "data:" in r.text
    assert "done" in r.text


def test_plan_then_execute(client):
    """人在环：先 plan 审阅，再 execute 批准的计划。"""
    rp = client.post("/api/plan", json={"question": "测试：计划审批"})
    assert rp.status_code == 200
    plan = rp.json()["plan"]
    assert plan.strip()
    re = client.post("/api/execute", json={"question": "测试：计划审批", "plan": plan})
    assert re.status_code == 200
    assert "done" in re.text