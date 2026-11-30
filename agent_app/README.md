# 数模多智能体协作系统（精简核心）

一条精简主链：**读题 → 建模 → 跑实验 → 写论文**。基于 DeepSeek 的多 Agent 协作框架，
面向数学建模竞赛（MCM/ICM、CUMCM）问题的分析求解，作为通往 AI4Science 全流程科研
自动化的**封闭试验场**——先在可验证的封闭题上跑通全流程，再逐步外推到开放科研。

> 本分支 `simplify/lean-core` 做了大幅减法：移除了半成品 DeepAgent 原生重构
> （runtime/ + deepagent/native_*）、knowledge 许可子系统、自进化引擎、Web/GUI 界面、
> CUMCM workflow packs 等实验性层，只留一条能跑通的老 Orchestrator 主链。功能后续按需加回。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r agent_app/requirements.txt
cp .env.example .env   # 填入 DEEPSEEK_API_KEY
python -m agent_app.cli
```

CLI 命令：

```text
/plan <问题>    仅生成求解计划（不执行）
/execute        基于 /plan 的计划执行求解
/solve <问题>   启动多智能体协作求解（默认 agent_loop）
/mode <模式>    切换 plan / explore / sequential / review / parallel / agent_loop
/stream         流式输出
/skills         列出可用技能
/memory         查看记忆系统统计
/help           帮助
/exit           退出
```

求解产出自动保存到 `agent_app/output/`（建模报告、solve.py、paper.tex、整合报告、结果 JSON）。

## 核心架构

- **Plan-and-Execute**：PlannerAgent 先分解子问题、选模型、定计划 → 各专业 Agent 执行 → Synthesizer 整合。
- **8 个专业 Agent**：DataEngineer / Modeler / Programmer / CodeDebugger / Writer / Reviewer / Synthesizer / Planner。
- **6 种求解策略**：agent_loop（默认）/ plan / explore / sequential / review / parallel。
- **渐进式技能系统**：modeling / writing / coding / data 技能按需注入 prompt。
- **子智能体**：explore / research / code / general 四类，上下文隔离、可并行。
- **工具**：Python 安全沙箱、LaTeX 编译、文献检索（arXiv/Semantic Scholar/Crossref）、文件探索、笔记。
- **记忆**：两段式 STM + 多策略压缩 + LTM（SQLite/FTS5，Redis 可选）。
- **RAG**：TF-IDF + Embedding 混合检索。
- **Token 追踪 + 费用估算 + 状态检查点**（WorkflowResult 可序列化恢复）。

## 目录

```text
agent_app/
├── orchestrator.py     编排器（6 策略 + 工具调用 + 文件生成 + 终止条件）
├── agents.py           8 专业 Agent + 渐进式 prompt
├── agent_loop.py       对话驱动 Agent Loop 决策
├── base.py             Agent 基类（invoke/stream/重试）
├── config.py / llm.py  配置 + LLM 工厂
├── memory/             STM/LTM/压缩
├── rag.py              混合 RAG
├── skills/             技能注册表 + 学术技能
├── tools/              工具（legacy.py = TOOLS_FULL）
├── subagent.py         子智能体
├── exploration.py      文件/网络探索工具
├── literature.py       文献检索
├── nature_skills/      绘图模板 + 模型参考 + 写作规范
├── sandbox/            Docker 安全沙箱
└── cli.py              命令行入口
```

## 测试

```bash
pytest agent_app/tests/
```