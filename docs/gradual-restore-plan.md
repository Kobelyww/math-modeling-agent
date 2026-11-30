# 逐渐补齐功能 · 设计方案

> 目标：把精简核心（`simplify/lean-core`）作为基座，按 **AI4Science 封闭→开放** 的主线
> 逐步加回功能。不一次性合并旧重构，而是按需从 `codex/deepagent-native-rearchitecture`
> 分支取回，每加一块都过测试门。

## 现状基线

- 精简核心约 1 万行：一条 Plan-and-Execute 主链（读题→建模→跑实验→写论文）。
- **66 个测试全过**：62 单元 + 2 输出管线集成 + 2 离线全链路集成（mock LLM）。
- 删掉的功能完整保留在 `codex/deepagent-native-rearchitecture`，可随时取回。
- 待办：真实 LLM 端到端验证（需 DeepSeek key + 花钱同意）。

## 原则

1. **只加回服务于「封闭→开放」主线的功能**，不为炫技加层。
2. **每块功能带测试门**：加回前先写/取回测试，加回后 66 测试基线不许红。
3. **选择性取回，不整体合并**：旧重构里很多是过度工程（如 knowledge 许可子系统 2.3 万行），
   只挑有用的部分重写或摘录。
4. **每加一块跑一次端到端**，确认主链仍跑通。

## 分阶段路线图

### 阶段 A — 巩固封闭主链（先跑通、再跑好）

目标：在历年 MCM/ICM 真题上稳定产出完整论文。

| 功能 | 来源 | 价值 | 测试门 |
|------|------|------|--------|
| 真实端到端验证 | 现有主链 | 确认 LLM 驱动真能出论文 | 一道真题产出 modeling_report/solve.py/paper.tex |
| 数据分析工具 | 新写 `data_quality`（旧 `tools/data.py` 是 native 栈 re-export，弃用） | 赛题 CSV 缺失/重复/异常 profiling | ✅ 已加，3 单测 |
| 论文质量打磨 | 新写 `check_paper_structure`（替代旧 evaluators 有用部分） | MCM/ICM 章节完整性 + 摘要/参考文献/字数质检 | ✅ 已加，3 单测 |
| 实验结果可复现 | 新写精简 `ledger.py`（弃旧 runtime 重型台账） | 每次求解摘要追加 runs.jsonl | ✅ 已加，2 单测 |

### 阶段 B — 增强科研能力（封闭题里练科研动作）

目标：把「读文献、管知识、记实验」这些科研动作补进来，仍在可验证的封闭题上。

| 功能 | 来源 | 价值 | 测试门 |
|------|------|------|--------|
| 文献综述自动化 | 新写 `literature_review`（聚合现有 literature 检索） | 多源去重排序成结构化参考文献 | ✅ 已加，2 单测 |
| 轻量知识库 | 现有 RAG + knowledge_base/ + skills 已覆盖；不重建旧许可子系统 | 领域知识渐进注入 | 已由现有 RAG 满足 |
| 记忆增强 | 新写 `/recall` CLI（复用 MemoryManager.recall） | 交互检索长期记忆积累 | ✅ 已加 |

### 阶段 C — 外推开放科研（通往 AI4Science）

目标：从「解给定题」迈向「提新想法、自我迭代」，引入人在环把关。

| 功能 | 来源 | 价值 | 测试门 |
|------|------|------|--------|
| 假设/想法生成 | 新写 `generate_hypotheses` + `/hypotheses` CLI | 开放科研的核心难点 | ✅ 已加，离线测试 |
| 自我评审迭代 | 现有 `solve_with_review`（建模+评审循环），已离线验证 | 论文/实验自动改进 | ✅ 已有，离线测试通过 |
| 人在环 steering | 新写精简 `web/app.py`（FastAPI+SSE，不耦合 native） | Web 流式求解 + 台账查看 | ✅ 已加，3 测试；审批中断待补 |

## 取回机制

```bash
# 从旧分支看某文件原貌
git show codex/deepagent-native-rearchitecture:agent_app/tools/data.py
# 选择性取回单文件（再按需裁剪）
git checkout codex/deepagent-native-rearchitecture -- agent_app/tools/data.py
```

取回后先跑 `pytest agent_app/tests/`，红则修，绿则提交。每阶段结束跑一次真实端到端。

## 下一步（立即）

1. 真实端到端验证（阶段 A 第一项）——等花钱同意。
2. ✅ 已补齐 `data_quality` 数据分析工具 + 3 单测（69 测试全过）。
3. 下一块：论文质量打磨 / 实验结果可复现（阶段 A 剩余）。