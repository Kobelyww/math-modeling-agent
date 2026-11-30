#!/usr/bin/env python3
"""非交互端到端测试：读赛题 → 求解 → 产出论文，打印摘要与产出路径。

  python scripts/run_e2e.py --offline             # 免费：mock LLM 跑通全管线，产出真实工件
  python scripts/run_e2e.py --plan-only           # 真实最小验证：只跑规划，几分钱
  python scripts/run_e2e.py                        # 真实完整求解一道样例题
  python scripts/run_e2e.py path/to/problem.md     # 自定义赛题

真实模式需要 DEEPSEEK_API_KEY（会产生少量费用）。--offline 不需要 key、不花钱。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# TeX Live 常装在 /Library/TeX/texbin 但不在 PATH（macOS）；探测并补上以便编译 LaTeX。
import os  # noqa: E402
_texbin = "/Library/TeX/texbin"
if Path(_texbin, "pdflatex").exists() and _texbin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _texbin + os.pathsep + os.environ.get("PATH", "")

from agent_app.config import APP_ROOT, load_settings  # noqa: E402
from agent_app.orchestrator import Orchestrator  # noqa: E402


class _OfflineLLM:
    """按 system prompt 角色返回罐头响应，离线演示全管线（不联网）。"""

    def __init__(self, *a, **k):
        pass

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        sys_prompt = getattr(messages[0], "content", "") if messages else ""
        if "论文写作专家" in sys_prompt:
            content = ("\\documentclass{article}\n\\begin{document}\n"
                       "\\begin{abstract} 离线演示摘要。 \\end{abstract}\n"
                       "\\section{模型} 演示模型。\n\\end{document}")
        elif "工程实现专家" in sys_prompt or "代码审查" in sys_prompt:
            content = "演示代码：\n```python\nprint('offline demo')\n```"
        else:
            content = "## 离线演示\n\n这是 mock 响应，用于免费验证全管线。"
        return AIMessage(content=content,
                         usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30})

    def stream(self, messages):
        yield self.invoke(messages)

    def bind_tools(self, *a, **k):
        return self


def _enable_offline():
    import agent_app.llm as llm_mod
    import langchain_deepseek
    langchain_deepseek.ChatDeepSeek = _OfflineLLM
    llm_mod.ChatDeepSeek = _OfflineLLM


def main() -> int:
    parser = argparse.ArgumentParser(description="数模主链端到端测试")
    parser.add_argument("problem", nargs="?", default=str(ROOT / "examples" / "sample_problem.md"))
    parser.add_argument("--plan-only", action="store_true", help="只生成计划，不执行（最小费用验证）")
    parser.add_argument("--offline", action="store_true", help="mock LLM 免费跑通全管线，不联网")
    args = parser.parse_args()

    question = Path(args.problem).read_text(encoding="utf-8")
    if args.offline:
        import os
        os.environ.setdefault("DEEPSEEK_API_KEY", "offline-demo")
        _enable_offline()
    settings = load_settings()
    if not args.offline and not getattr(settings, "api_key", None):
        print("缺少 DEEPSEEK_API_KEY，请在 .env 配置（或用 --offline 免费演示）。", file=sys.stderr)
        return 2

    orch = Orchestrator(settings)

    if args.plan_only:
        print("=== PLAN ONLY ===")
        print(orch.plan_only(question))
        return 0

    print("=== SOLVE (plan-and-execute)%s ===" % (" [OFFLINE]" if args.offline else ""))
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