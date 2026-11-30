# math-modeling-agent

数模多智能体协作系统 —— 自动求解数学建模竞赛（MCM/ICM、CUMCM）问题并产出论文。

这是通往 **AI4Science 全流程科研自动化**的封闭试验场：先在可验证的封闭赛题上跑通
「读题 → 建模 → 跑实验 → 写论文」全链路，再逐步外推到开放科研。

## 结构

精简核心在 [`agent_app/`](agent_app/README.md)：一条基于 DeepSeek 的 Plan-and-Execute
多 Agent 主链（8 专业 Agent + 6 求解策略 + 技能系统 + 记忆 + RAG + 工具沙箱），CLI 入口。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r agent_app/requirements.txt
cp .env.example .env   # 填 DEEPSEEK_API_KEY
python -m agent_app.cli
```

## 分支

- `simplify/lean-core` —— 大幅精简后的核心（当前开发分支）。
- `codex/deepagent-native-rearchitecture` —— 保留完整历史与半成品 DeepAgent 原生重构
  （runtime/、knowledge/ 等），供日后按需取回功能。

详见 [agent_app/README.md](agent_app/README.md)。