"""集成测试：验证精简主链的输出管线（_save_outputs）。

用构造的 WorkflowResult 驱动文件生成，确认建模报告 / Python 代码 / LaTeX
论文能被正确提取并落盘。不发起真实 LLM 调用。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("DEEPSEEK_API_KEY", "test-key-offline")

from agent_app.config import load_settings
from agent_app.orchestrator import Orchestrator, StageResult, WorkflowResult


@pytest.fixture()
def orchestrator():
    return Orchestrator(load_settings())


def _make_result() -> WorkflowResult:
    return WorkflowResult(
        question="测试：计算 1+1 并写一段摘要",
        modeling=StageResult(role="modeler", content="# 建模方案\n\n用算术模型。"),
        programming=StageResult(
            role="programmer",
            content="实现如下：\n\n```python\nprint(1 + 1)\n```\n",
        ),
        writing=StageResult(
            role="writer",
            content=(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "测试论文摘要。\n"
                "\\end{document}\n"
            ),
        ),
        synthesis="整合完成。",
    )


def test_save_outputs_creates_artifacts(orchestrator, tmp_path, monkeypatch):
    out = Path(__file__).resolve().parent.parent / "output"
    result = _make_result()
    log = orchestrator._save_outputs(result)

    assert (out / "modeling_report.md").exists()
    assert (out / "solve.py").exists()
    assert (out / "paper.tex").exists()
    assert "modeling_report.md" in log
    assert (out / "solve.py").read_text(encoding="utf-8").strip() == "print(1 + 1)"
    assert "\\documentclass" in (out / "paper.tex").read_text(encoding="utf-8")


def test_workflow_result_serialization():
    result = _make_result()
    result.total_prompt_tokens = 1000
    result.total_completion_tokens = 500
    d = result.to_dict()
    assert d["total_tokens"] == 1500
    assert d["estimated_cost_usd"] > 0
    assert d["modeling"].content.startswith("# 建模方案")