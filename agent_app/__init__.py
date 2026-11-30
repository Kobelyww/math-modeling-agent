"""数模多智能体协作系统 - agent_app（精简核心）

一条精简主链：读题 → 建模 → 跑实验 → 写论文。
基于 Plan-and-Execute 的多 Agent 协作框架，用于数学建模竞赛问题的分析求解，
作为通往 AI4Science 全流程科研自动化的封闭试验场。

核心模块：
- config: 配置管理（.env + 按 Agent 个性化）
- llm: LLM 工厂
- base: Agent 基类（invoke / stream / 自动重试）
- agents: 专业 Agent（数据/建模/编程/调试/写作/评审/总控/规划）
- orchestrator: 编排器（plan / explore / sequential / review / parallel / agent_loop）
- memory: 共享上下文 + 长短时记忆
- rag: 论文知识库检索增强
- skills: 渐进式技能注入
- tools: 工具（代码执行 / LaTeX / 文献 / 探索 / 子智能体）
- cli: 命令行交互入口
"""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

from .config import Settings, load_settings
from .orchestrator import Orchestrator, WorkflowResult

__all__ = [
    "Settings",
    "load_settings",
    "Orchestrator",
    "WorkflowResult",
]