#!/usr/bin/env python3
"""非交互端到端测试：读赛题 → 求解 → 产出论文，打印摘要与产出路径。

需要 DEEPSEEK_API_KEY（真实 LLM 调用，会产生少量费用）。
  python scripts/run_e2e.py --plan-only          # 最小验证：只跑规划，几分钱
  python scripts/run_e2e.py                       # 完整求解一道样例题
  python scripts/run_e2e.py path/to/problem.md    # 自定义赛题
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_app.config import APP_ROOT, load_settings  # noqa: E402
from agent_app.orchestrator import Orchestrator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="数模主链端到端测试")
    parser.add_argument("problem", nargs="?", default=str(ROOT / "examples" / "sample_problem.md"))
    parser.add_argument("--plan-only", action="store_true", help="只生成计划，不执行（最小费用验证）")
    args = parser.parse_args()

    question = Path(args.problem).read_text(encoding="utf-8")
    settings = load_settings()
    if not getattr(settings, "api_key", None):
        print("缺少 DEEPSEEK_API_KEY，请在 .env 配置。", file=sys.stderr)
        return 2

    orch = Orchestrator(settings)

    if args.plan_only:
        print("=== PLAN ONLY ===")
        print(orch.plan_only(question))
        return 0

    print("=== SOLVE (plan-and-execute) ===")
    result = orch.solve_with_plan(question)
    log = orch._save_outputs(result)
    print(log)
    print("\n=== 摘要 ===")
    print(f"tokens={result.total_tokens}  cost=${result.estimated_cost_usd:.4f}  "
          f"elapsed={result.elapsed_seconds:.1f}s  errors={result.errors}")
    out = APP_ROOT / "output"
    print(f"产出目录: {out}")
    for name in ("modeling_report.md", "solve.py", "paper.tex", "workflow_result.json", "runs.jsonl"):
        p = out / name
        print(f"  {'✅' if p.exists() else '❌'} {name}")
    return 1 if result.has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())