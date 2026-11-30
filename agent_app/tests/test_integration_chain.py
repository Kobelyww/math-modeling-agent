"""集成测试：用假 LLM 离线跑通 solve_with_plan 全链路。

验证 Plan-and-Execute 主链（plan → 建模 → 编程 → 调试 → 写作 → 整合）能端到端
产出 WorkflowResult，不发起真实网络调用。补齐功能时以此作为回归基线。
"""
from __future__ import annotations

import os

import pytest
from langchain_core.messages import AIMessage

os.environ.setdefault("DEEPSEEK_API_KEY", "test-key-offline")

import agent_app.llm as llm_mod
import agent_app.orchestrator as orch_mod
import langchain_deepseek
from agent_app.config import load_settings
from agent_app.orchestrator import Orchestrator


class FakeLLM:
    """按提示词角色返回罐头响应，模拟 DeepSeek 接通。"""

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, messages):
        prompt = messages[-1].content if messages else ""
        if "```" in prompt and "编程" in prompt:
            content = "实现：\n```python\nprint(42)\n```"
        elif "编程" in prompt or "代码" in prompt:
            content = "```python\nprint(42)\n```"
        elif "写作" in prompt or "论文" in prompt or "摘要" in prompt:
            content = "\\documentclass{article}\n\\begin{document}\n摘要。\n\\end{document}"
        else:
            content = "## 分析\n\n这是离线假响应，用于链路测试。"
        return AIMessage(
            content=content,
            usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
        )

    def stream(self, messages):
        yield self.invoke(messages)

    def bind_tools(self, *a, **k):
        return self


@pytest.fixture()
def offline_orchestrator(monkeypatch):
    monkeypatch.setattr(langchain_deepseek, "ChatDeepSeek", FakeLLM)
    monkeypatch.setattr(llm_mod, "ChatDeepSeek", FakeLLM)
    return Orchestrator(load_settings())


def test_solve_with_plan_runs_full_chain(offline_orchestrator):
    result = offline_orchestrator.solve_with_plan("测试：建立一个简单的预测模型")
    assert result.modeling.content
    assert result.programming.content
    assert result.writing.content
    assert result.synthesis
    assert not result.has_errors, f"errors: {result.errors}"
    assert result.total_tokens >= 0


def test_plan_only_offline(offline_orchestrator):
    plan = offline_orchestrator.plan_only("测试：交通流优化")
    assert isinstance(plan, str)
    assert plan.strip()


def test_full_pipeline_offline(offline_orchestrator):
    """完整管线：solve → _save_outputs，验证全部工件落盘（含代码执行/台账）。"""
    from agent_app.config import APP_ROOT
    from agent_app.ledger import read_runs

    result = offline_orchestrator.solve_with_plan("测试：完整管线产出验证")
    assert not result.has_errors, f"errors: {result.errors}"
    log = offline_orchestrator._save_outputs(result)

    out = APP_ROOT / "output"
    assert (out / "modeling_report.md").exists()
    assert (out / "solve.py").exists()
    assert (out / "paper.tex").exists()
    assert (out / "workflow_result.json").exists()
    assert "runs.jsonl" in log
    runs = read_runs(out)
    assert runs and runs[-1]["question"] == "测试：完整管线产出验证"