"""运行台账单测：record_run 追加摘要、read_runs 读回。"""
from __future__ import annotations

from agent_app.ledger import read_runs, record_run
from agent_app.orchestrator import StageResult, WorkflowResult


def _result(q="测试问题"):
    return WorkflowResult(
        question=q,
        modeling=StageResult("modeler", "方案"),
        programming=StageResult("programmer", "```python\nprint(1)\n```"),
        writing=StageResult("writer", "论文"),
        synthesis="整合",
        total_prompt_tokens=100,
        total_completion_tokens=50,
        elapsed_seconds=1.5,
    )


def test_record_and_read(tmp_path):
    assert read_runs(tmp_path) == []
    ledger = record_run(_result("第一题"), tmp_path)
    assert ledger.exists()
    record_run(_result("第二题"), tmp_path)
    runs = read_runs(tmp_path)
    assert len(runs) == 2
    assert runs[0]["question"] == "第一题"
    assert runs[1]["question"] == "第二题"
    assert runs[0]["total_tokens"] == 150
    assert runs[0]["estimated_cost_usd"] > 0
    assert "timestamp" in runs[0]
    assert runs[0]["has_errors"] is False


def test_record_errors(tmp_path):
    r = _result()
    r.errors.append("某阶段失败")
    record_run(r, tmp_path)
    runs = read_runs(tmp_path)
    assert runs[0]["has_errors"] is True
    assert runs[0]["errors"] == ["某阶段失败"]