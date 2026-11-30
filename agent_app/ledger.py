"""精简运行台账：把每次求解摘要追加到 output/runs.jsonl，支撑可复现追溯。

AI4Science 的基础是实验可复现。这里只记录轻量摘要（问题、时间、token、费用、
产出文件、错误），不引入旧 runtime 的重型实验台账。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .orchestrator import WorkflowResult


def record_run(result: "WorkflowResult", output_dir: Path) -> Path:
    """Append one run summary to output_dir/runs.jsonl. Returns the ledger path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = output_dir / "runs.jsonl"

    artifacts = [
        name for name in ("modeling_report.md", "solve.py", "paper.tex")
        if (output_dir / name).exists()
    ]
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": result.question,
        "total_tokens": result.total_tokens,
        "estimated_cost_usd": round(result.estimated_cost_usd, 6),
        "elapsed_seconds": round(result.elapsed_seconds, 2),
        "has_errors": result.has_errors,
        "errors": result.errors,
        "artifacts": artifacts,
    }
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return ledger


def read_runs(output_dir: Path) -> list[dict]:
    """Read all run records (oldest first). Empty list if no ledger yet."""
    ledger = Path(output_dir) / "runs.jsonl"
    if not ledger.exists():
        return []
    runs = []
    for line in ledger.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            runs.append(json.loads(line))
    return runs