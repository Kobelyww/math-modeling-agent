# 数模 DeepAgent 论文生产系统

本项目使用 DeepAgent 构建数学建模竞赛论文生产工作流，支持赛题文本、数据文件和参考文献/PDF 输入，输出 run 级可追踪竞赛提交包。

## 快速开始

```bash
python -m agent_app.cli
```

```text
/attach data/traffic.csv
/attach references/modeling-paper.pdf
/paper 根据交通流量数据建立预测模型，并完成竞赛论文提交包
```

输出目录：

```text
agent_app/output/runs/<run_id>/
```

## Legacy commands

`/solve` remains available during migration for the legacy multi-agent flow. New competition-paper work should use `/paper`.

## Legacy Flow

The old `/solve` commands and `Orchestrator` remain available during migration, but new development should use `CompetitionPaperRunner` and `/paper`. The old multi-strategy orchestrator is a compatibility path, not the primary architecture.

## 功能概览

- **7 个专业智能体**：数据 / 建模 / 编程 / 审码 / 写作 / 评审 / 总控，分工协作 + 因果追溯
- **默认 Agent Loop + legacy 策略**：协调者动态选择探索 / 建模 / 编程 / 调试 / 写作 / 评审 / 总结，也保留固定工作流
- **竞赛知识库**：受治理的 CUMCM + MCM/ICM 来源注册、结构化知识卡、版本化 SQLite/FTS5 索引与可追溯检索；保留旧 TF-IDF + Embedding RAG 兼容层
- **长短时记忆系统**：STM 两段式 + 3 策略压缩 + LTM LLM 自动索引（scope/importance）+ 复合重排序召回
- **18 个工具**：Python 安全沙箱、LaTeX 编译、文献检索、数据分析、笔记管理
- **三界面**：CLI + Streamlit GUI + FastAPI Web（WebSocket 流式 + 健康检查）
- **Token 追踪**：捕获真实 LLM token 消耗，费用估算（DeepSeek V4 定价）
- **状态检查点**：WorkflowResult JSON 序列化/反序列化，支持中断恢复
- **容错恢复**：Agent 失败返回降级文本，保留部分结果不丢失
- **自动重试**：LLM 调用失败指数退避重试（区分可重试/不可重试错误）
- **智能体自进化**：Hermes 7 步 prompt 优化 + GEPA 遗传进化
- **65 个测试**：终止条件 / 记忆系统 / 压缩器 / 重试逻辑 / 自进化

## 项目结构

```
agent_app/
├── __init__.py              # 包入口，导出 Settings / CompetitionPaperRunner / RunSpec / RunResult
├── config.py                # 配置管理（.env / Agent 个性化温度配置）
├── llm.py                   # LLM 工厂（ChatDeepSeek）
├── base.py                  # Agent 基类（invoke / stream / 重试 / 错误分类）
├── agents.py                # 7 个专业 Agent + 工厂函数
├── orchestrator.py          # 编排器（4 策略 + 6 终止条件 + 检查点 + 费用估算）
├── conditions.py            # 6 种可组合终止条件（Token/超时/轮次/质量/外部）
├── tools/                   # 工具包（18 个工具）
├── rag.py                   # 论文知识库（TF-IDF + Embedding 混合检索）
├── literature.py            # 学术文献检索（arXiv / Semantic Scholar / Crossref）
├── cli.py                   # 命令行入口
├── gui.py                   # Streamlit 图形界面入口
├── requirements.txt         # 依赖
├── output/                  # 输出目录（代码执行、LaTeX 编译结果）
├── notes/                   # 笔记存储
├── data/                    # RAG 索引存储
├── knowledge_base/          # 受治理的来源、提取结果、蒸馏卡片与版本化索引
├── memory/                  # 长短时记忆系统
│   ├── short_term.py        # STM：两段式消息总线（compressed_prefix + recent_window）
│   ├── long_term.py         # LTM：SQLite + FTS5 持久化知识存储
│   ├── compressor.py        # 上下文压缩器：3 种策略（sliding_window / summarize / hierarchical）
│   ├── manager.py           # MemoryManager：协调 STM / LTM / 压缩
│   └── redis_backends.py    # Redis Stack 后端（RedisJSON + RediSearch）
├── evolution/               # 智能体自进化引擎
│   ├── evolve.py            # Hermes 风格 7 步进化管道
│   ├── evaluator.py         # 多维度适应度评估
│   ├── constraints.py       # 提示词约束验证
│   ├── gepa_optimizer.py    # GEPA 遗传进化优化器
│   └── tracker.py           # 进化追踪与历史记录
├── web/                     # Web 界面（FastAPI + WebSocket）
│   ├── main.py              # FastAPI 应用
│   ├── routes.py            # REST + WebSocket 路由
│   ├── templates/           # Jinja2 模板
│   └── static/              # CSS / JS
├── sandbox/
│   └── docker_sandbox.py    # 安全代码执行沙箱
├── nature_skills/           # Nature 期刊技能资源
│   ├── Rules/               # 学术写作规则、模型参考
│   ├── Viz_Templates/       # 9 个 Nature 风格 matplotlib 模板
│   └── Tools/               # PDF 提取工具
└── tests/
    ├── test_memory.py
    └── test_evolution.py
```

## 安装

```bash
# 1. 安装依赖
pip install -r agent_app/requirements.txt

# 2. 配置 API Key（agent_app 单独 env）
cp agent_app/.env.example agent_app/.env
# 编辑 agent_app/.env 填入 DEEPSEEK_API_KEY / MIMO_API_KEY，并用 LLM_PROVIDER 选择当前使用方

# 3. （可选）安装 LaTeX 编译支持
# macOS:  brew install --cask mactex
# Ubuntu: sudo apt install texlive-full
```

## 其他入口

### 图形界面

```bash
streamlit run agent_app/gui.py
# 或
python agent_app/gui.py
```

### 命令行

```bash
python -m agent_app.cli
```

进入后可使用 DeepAgent 论文工作流命令：

| 命令 | 说明 |
|------|------|
| `/attach <路径>` | 添加数据文件、参考文献或 PDF |
| `/paper <赛题>` | 生成 run 级竞赛论文提交包 |
| `/help` | 显示帮助 |
| `/exit` | 退出 |

兼容命令：

| 命令 | 说明 |
|------|------|
| `/solve <问题>` | 启动旧多智能体协作分析 |
| `/mode <模式>` | 切换策略：`agent_loop` / `plan` / `explore` / `sequential` / `review` / `parallel` |
| `/stream` | 流式输出模式 |
| `/chat` | 切换到单智能体对话 |

### 编程调用

```python
from agent_app import CompetitionPaperRunner, RunSpec, load_settings

settings = load_settings()
runner = CompetitionPaperRunner.from_settings(settings)
result = runner.run(RunSpec(question="建立交通流优化模型"))
print(result.run_id, result.status.value)
```

#### Legacy Orchestrator compatibility

`Orchestrator` is still available for the old `/solve` multi-strategy flow during migration, but new programmatic integrations should use `CompetitionPaperRunner` and `RunSpec`.

## 配置说明

`agent_app/.env` 文件支持的配置项。`load_settings()` 会优先读取 `agent_app/.env`，不存在时再回退到仓库根目录 `.env`：

```bash
LLM_PROVIDER=deepseek                      # deepseek 或 mimo

# DeepSeek
DEEPSEEK_API_KEY=sk-xxx                    # DeepSeek API Key
DEEPSEEK_API_BASE=https://api.deepseek.com # DeepSeek API 地址
DEEPSEEK_MODEL=deepseek-v4-flash           # DeepSeek 模型名称

# Mimo（OpenAI 兼容协议）
MIMO_API_KEY=sk-xxx                        # Mimo API Key
MIMO_API_BASE=https://api.xiaomimimo.com/v1
MIMO_MODEL=mimo-v2.5-pro
MIMO_VISION_MODEL=mimo-v2.5                # PDF 图片/表格视觉识别模型

DEEPSEEK_TEMPERATURE=0.3                   # 默认温度（0-1）
DEEPSEEK_MAX_RETRIES=1                     # SDK 失败重试次数，避免单次动作长期占用 worker
DEEPSEEK_RETRY_DELAY=1.0                   # 重试间隔秒数
DEEPSEEK_MAX_TOKENS=0                      # 0 表示使用模型默认值
LLM_REQUEST_TIMEOUT=120                    # 单次请求超时秒数
MODEL_STRATEGIST_TIMEOUT=600               # 数学规划角色单次模型请求的墙钟超时秒数
SUBAGENT_TASK_TIMEOUT=1800                 # 子智能体多轮读取、提交与修订的总任务超时秒数
TOOL_TIMEOUT=30                            # 工具超时秒数
SANDBOX_MEMORY_MB=512                      # 代码沙箱内存限制
EMBEDDING_API_KEY=sk-xxx                   # 可选；默认复用当前 provider API Key

# 按 Agent 自定义温度（可选）
DEEPSEEK_MODELER_TEMPERATURE=0.2
DEEPSEEK_REVIEWER_TEMPERATURE=0.1
DEEPSEEK_WRITER_TEMPERATURE=0.5

# 按 Agent 自定义输出 token（可选）
DEEPSEEK_MODELER_MAX_TOKENS=0
DEEPSEEK_REVIEWER_MAX_TOKENS=0
DEEPSEEK_WRITER_MAX_TOKENS=0
```

## 协作策略

| 策略 | 命令 | 流程 | 适用场景 |
|------|------|------|----------|
| **Agent Loop** | `agent_loop` | 协调者根据上下文动态选择探索、建模、编程、调试、写作、评审或总结 | 默认模式，适合开放式任务 |
| **规划先行** | `plan` | Plan→Execute→Synthesize | 需要显式计划审阅 |
| **先探索后求解** | `explore` | 多源探索→建模→编程→写作→总控 | 资料不足或需要调研 |
| **串行流水线** | `sequential` | 建模→编程→写作→总控 | legacy 稳定路径 |
| **深度反思** | `review` | 每阶段输出后评审专家审核修改 | 追求方案质量 |
| **快速并行** | `parallel` | 建模先行，编程+写作并行 | 时间紧迫，追求速度 |

## 六大智能体

| 智能体 | 角色 | 职责 |
|--------|------|------|
| **DataEngineerAgent** | 数据 | 数据清洗、特征工程、探索性分析、预处理规范 |
| **ModelerAgent** | 建模 | 问题抽象、变量定义、模型建立、求解思路 |
| **ProgrammerAgent** | 编程 | 算法设计、代码实现、数值实验、复杂度分析 |
| **WriterAgent** | 写作 | 论文结构、摘要撰写、图表设计、可读性优化 |
| **ReviewerAgent** | 评审 | 发现漏洞、评估合理性、提供改进建议 |
| **SynthesizerAgent** | 总控 | 整合方案、制定计划、风险识别、TODO 清单 |

## 工具清单（15 个）

### 基础工具
| 工具 | 说明 |
|------|------|
| `calculator` | 安全的算术表达式计算器 |
| `current_time` | 获取当前时间 |
| `save_note` | 保存 Markdown 笔记 |
| `read_note` | 读取笔记 |
| `list_notes` | 列出所有笔记 |

### Python / 数据工具
| 工具 | 说明 |
|------|------|
| `python_exec` | 在子进程中执行 Python 代码（30s 超时） |
| `read_csv_info` | 读取 CSV 文件的摘要和统计信息 |
| `pip_install` | 动态安装 Python 包 |

### LaTeX 工具
| 工具 | 说明 |
|------|------|
| `latex_template` | 生成数模竞赛论文 LaTeX 模板 |
| `latex_compile` | 编译 .tex 文档为 PDF |
| `latex_render_math` | 渲染单个数学公式为 PDF 预览 |

### 文献检索工具
| 工具 | 数据源 | 说明 |
|------|--------|------|
| `search_arxiv` | arXiv API | 检索英文论文，含 PDF 链接 |
| `search_semantic_scholar` | Semantic Scholar API | 中英文检索，含开放获取 PDF |
| `search_crossref` | Crossref API | 免费不限流，含 DOI 链接 |
| `fetch_paper_to_kb` | — | 下载论文 PDF 到知识库 |

## 竞赛论文知识库（RAG）

### Phase A 运维入口

CUMCM 开放知识库的人工许可、30-source 选择、分阶段 worker、事故处理和非生产 Milestone 30 验收流程见 [Phase A 运维手册](../docs/runbooks/cumcm-open-knowledge-pilot-phase-a.md)。离线平台测试通过只表示代码路径可验证，不表示真实 30-source 语料已经获批，也不表示 Milestone 30 已通过。

### 结构化竞赛知识库

新的竞赛知识库把原始来源与可检索知识卡分开，支持：

- CUMCM 与 MCM/ICM 双语语料；
- 来源哈希、版权/使用状态、用户与项目作用域；
- 页级 segment 和可解析 source locator；
- 方法卡、章节模式卡、论文画像和审查卡；
- SQLite/FTS5 原子版本索引；
- 按工作流阶段、任务类型、输入条件和用途过滤；
- 选中/拒绝原因和检索 trace；
- 历史索引版本固定，保证工作流可复现。

默认目录结构：

```text
knowledge_base/
  registry/sources.jsonl
  registry/cumcm_coverage.json
  registry/comap_coverage.json
  raw/<corpus>/<year>/<problem>/<source_id>/
  extracted/<source_id>/
  distilled/{paper_profiles,method_cards,section_cards,review_cards}/
  indexes/versions/<index_version>/
  indexes/current.json
  quarantine/
  traces/discovery/
  traces/evaluation/
```

### 来源与版权策略

来源按以下优先级治理，公开可访问不等于允许保存或索引全文：

1. CUMCM 组委会官网 `mcm.edu.cn`：竞赛身份、规则、赛题和获奖元数据的权威来源；
2. 组委会列出的合作站点中国大学生在线 `dxs.moe.gov.cn`：可发现论文展示元数据，但带有“未经书面许可，请勿转载”等声明的内容默认登记为 `approved_metadata_only`；
3. 作者或高校仓储：仅在来源清晰且有明确开放获取或本地处理依据时登记为 `approved_full_text`；
4. 第三方聚合站、网盘和镜像：只提供发现线索，不作为官方来源，也不会自动下载或批准全文；
5. 用户提供的论文：登记为 `private_user_supplied`，只能在对应 owner/project 作用域中检索。

MCM/ICM 使用同一版权原则：COMAP 官方 results 页面可以作为年份、题号、队号、学校和奖项的权威元数据；Mathmodels 会员区中的 student papers 受会员许可约束，不能因为浏览器可访问就进入共享全文库。COMAP 的 Permissions/Use 页面只授予特定会员在教学场景中以打印形式复制材料，并明确其他使用需要书面许可，因此默认登记为 `approved_metadata_only`。

只有 `approved_full_text` 和作用域匹配的 `private_user_supplied` 能进入全文提取、蒸馏与索引。元数据记录不能作为论文结论的证据。

### CUMCM 官方元数据发现

```bash
python -m agent_app.knowledge.cli discover-cumcm \
  --root agent_app/knowledge_base \
  --max-pages 20 \
  --max-records 200
```

该命令只请求中国大学生在线的官方合作站点 JSON 目录，不请求记录中的图片或 PDF URL。完整发现报告写入 `knowledge_base/traces/discovery/`，来源以幂等方式登记到 `registry/sources.jsonl`，年度、题号和版权状态覆盖率写入 `registry/cumcm_coverage.json`。资源 URL 的临时查询参数不会改变语义元数据哈希；官方标题或版权声明的真实变化会写入 `metadata_refreshed` 审计事件。无法从官方旧元数据确定题号的论文保留为 `UNKNOWN`，不会根据题名猜测。这些运行文件默认被 Git 忽略。

### COMAP MCM/ICM 官方元数据发现

```bash
python -m agent_app.knowledge.cli discover-comap \
  --root agent_app/knowledge_base \
  --start-year 2024 \
  --end-year 2026
```

该命令只读取 `contest.comap.com` 上固定路径的年度 results HTML，使用标准库 `HTMLParser` 提取 MCM A-C、ICM D-F 的队号、学校、地区、Outstanding/Finalist 和专项奖项。结果 PDF 与 Mathmodels 论文页面只登记 URL，不发起下载。发现报告写入 `traces/discovery/`，覆盖率写入 `registry/comap_coverage.json`。

2026-07-18 的 2024-2026 实测共登记 128 条元数据：MCM 84 条、ICM 44 条，覆盖 18 个题目结果 PDF 引用；119 条 Outstanding、9 条 Finalist，下载文档数为 0。该统计会随 COMAP 官方页面更新而变化。

### 双语检索评估

```bash
python -m agent_app.knowledge.cli evaluate-bilingual-fixture \
  --root agent_app/knowledge_base \
  --fixture-root agent_app/tests/fixtures/competition_knowledge
```

评估覆盖中文检索英文证据、英文检索中文证据、无匹配诚实返回、题号措辞不影响排序和竞赛写作过滤。报告只保存 case ID、卡片 ID、来源语料、告警和指标，不保存查询正文、prompt 或来源段落。当前 6/6、Top-1 为 1.0 的结果仅针对四篇可再分发合成夹具，用于防止检索契约回归，不代表真实语料上的生产泛化能力。

### PDF 视觉重建

原生 PDF 文本和表格提取优先。遇到空单元格、图片公式、图表或低文本覆盖页时，`PaperExtractionService` 才渲染对应页并调用 Mimo 视觉客户端。视觉响应必须是严格 JSON，包含 Markdown、表格、公式、图形、置信度和警告；表格结构或页级哈希校验失败会阻止发布，低置信度结果保留为 `visual_review_required`。

默认可将 `MIMO_VISION_MODEL` 配置为 `mimo-v2.5-pro`。如果服务端明确返回“当前端点不支持图像输入”的路由错误，客户端仅对该错误回退到 `mimo-v2.5`；其他鉴权、配额、格式或网络错误不会被回退掩盖。

### 证据约束蒸馏

推理模型只能读取已批准全文来源中的有界 segment。候选论文画像、方法卡、章节卡和审查卡先写入 `quarantine/`，随后验证来源 ID、segment locator、内容哈希、允许用途及“实验-结论”关系。任一项目存在过期定位、无证据结论、题目特定数值泛化或长篇原文摘录时，整包不发布；全部通过后才原子写入 `distilled/`。

离线夹具构建与查询示例：

```python
from pathlib import Path

from agent_app.knowledge import (
    Corpus,
    CoverageState,
    KnowledgeQuery,
    RetrievalPurpose,
)
from agent_app.services.rag_service import RagService

fixture_root = Path("agent_app/tests/fixtures/competition_knowledge")
service = RagService(
    index_root=Path("agent_app/data/legacy_rag"),
    knowledge_root=fixture_root,
    knowledge_index_root=Path("agent_app/data/competition_knowledge_fixture"),
    retrieval_trace_root=Path("agent_app/output/knowledge_traces"),
)
service.build_knowledge_index("kb_fixture_v1", CoverageState.FIXTURE)

bundle = service.query_bundle(
    KnowledgeQuery(
        query_id="rq_prediction_demo",
        index_version="kb_fixture_v1",
        workflow_family="cumcm",
        stage="plan_model",
        purpose=RetrievalPurpose.METHOD_PLANNING,
        primary_task_type="prediction",
        problem_signals=["time_ordered_data", "forecast"],
        available_inputs=["timestamped_observations", "forecast_horizon"],
        contest_filter=[Corpus.CUMCM, Corpus.MCM_ICM],
    )
)

for item in bundle.items:
    print(item.item_id, item.score, item.selection_reasons)
```

将 `KnowledgeQuery.index_version` 固定为某个版本即可复现历史检索；留空时读取 `current.json` 指向的当前版本。没有满足权限、用途、任务类型和输入条件的卡片时，系统返回 `no_valid_knowledge_match`，不会强制返回低质量相似项。

当前实现已具备离线双语合成夹具、受治理的 CUMCM 与 COMAP MCM/ICM 元数据发现、Mimo 页级视觉回退、证据约束蒸馏、双语检索评估和工作流接入。`analyze_problem`、`retrieve_evidence`、`plan_model`、`run_experiment`、章节写作、质量评审与提交打包都会消费阶段限定的结构化检索结果；每个运行固定第一次选中的索引版本，不会在中途漂移到新版本。

运行目录中的知识审计产物包括：

```text
knowledge/
  retrieval_manifest.json
  references/<stage>_<scope>.md
trace/retrieval/
  query_<query_id>.json
  selected_<query_id>.json
  prompt_context_<stage>_<scope>.json
package_audit.json
```

`ModelContract` 和 `ExperimentContract` 记录索引版本、卡片 ID、选择理由、备选方法、验证协议及实验与论文结论的关系。章节写作只收到当前章节允许的蒸馏字段；获奖论文原文和历史数值结果不会被当作当前运行证据。检索到但尚未由当前代码和结果证明已执行的验证协议标为 `not_verified`。无有效匹配时记录 `no_valid_knowledge_match`，工作流从当前题目合同继续推导。

Web/DeepAgent 只有在 `KNOWLEDGE_INDEX_ROOT/current.json` 存在且索引完整性校验通过时才自动启用结构化 RAG；否则保持原有无 RAG 流程。当前仓库的真实 `knowledge_base/` 仍只有受限来源元数据，没有生产全文蒸馏卡片和已发布索引，因此默认不会虚假声明知识库已可用于生产。系统仍不会批量下载受限制或会员专属获奖论文；生产级中英全文覆盖和 embedding 属于后续语料建设阶段。

### 旧 `PaperRAG` 兼容层

现有 `PaperRAG` 继续供旧调用方使用，支持 PDF/MD/TXT 的 TF-IDF 和可选 Embedding 检索。新工作流不应再依赖其纯文本返回值。

### 构建索引

```bash
python -c "
from agent_app.rag import PaperRAG
from pathlib import Path

rag = PaperRAG(
    knowledge_dir=Path('knowledge_base'),
    index_path=Path('agent_app/data/rag_index.pkl')
)
stats = rag.build_index()
print(f'已索引 {stats[\"files\"]} 个文件，{stats[\"chunks\"]} 个片段')
"
```

该命令构建的是旧兼容索引。GUI 中原有「重建 RAG 索引」在迁移完成前也仍指向旧路径。

### 检索测试

```python
# 中文检索使用 jieba 分词
hits = rag.query("层次分析法怎么使用", top_k=5)
for h in hits:
    print(f"[{h.source}] {h.content[:100]}...")
```

### 文献检索 + 知识库工作流

```
1. search_arxiv("traffic flow optimization")
2. fetch_paper_to_kb("https://arxiv.org/pdf/xxx.pdf", "traffic_flow")
3. 重建 RAG 索引
4. 在协作分析中启用 RAG，智能体将自动使用检索到的论文内容
```

## 高级用法

### 自定义 Agent

```python
from agent_app.base import BaseAgent

class CustomAgent(BaseAgent):
    role = "定制智能体"
    system_prompt = "你的自定义系统提示..."

agent = CustomAgent(llm, max_retries=3)
result = agent.invoke("你的问题")
result = agent.stream("你的问题", on_token=lambda t: print(t, end=""))
```

### 长短时记忆系统

```python
from agent_app.memory import MemoryManager, SharedMemory, CompressStrategy

# 完整记忆管理器（含上下文压缩）
mm = MemoryManager(
    llm=llm,
    stm_max_tokens=50000,           # STM token 上限
    recent_window_size=5,           # 保留最近 5 条完整消息
    compress_trigger=30000,         # 超过 30000 token 触发压缩
    compress_rounds=3,              # 每 3 轮触发压缩
    compress_strategy=CompressStrategy.hierarchical,  # 增量合并策略
)

# 记录消息（自动检测压缩）
mm.remember("modeling", "使用 NS 模型进行交通流建模...")

# 获取格式化上下文（含压缩摘要 + 最近消息）
context = mm.get_context(max_tokens=3000)

# 手动触发压缩
mm.force_compress()

# 查看统计
print(mm.stats())
# {'stm_messages': 12, 'stm_tokens': 28450, 'stm_has_compressed_prefix': True,
#  'compressions': 2, 'ltm_total': 45, 'ltm_by_type': {...}}

# 长期记忆召回（SQLite FTS5 全文搜索）
ltm_context = mm.recall("交通流优化", top_k=3)
```

### 上下文压缩机制

当长时间协作中 Agent 消息积累过多时，自动压缩旧消息防止 token 溢出。

**两段式 STM 架构**：
```
[compressed_prefix] ← LLM 增量摘要旧消息（每次压缩与已有摘要合并）
[recent_window]     ← 最近 N 条完整消息（保留完整细节）
```

**三种压缩策略**：

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `sliding_window` | 仅保留最近 N 条，丢弃旧消息 | 快速，无 LLM 成本 |
| `summarize` | LLM 一次性摘要所有旧消息 | 标准压缩 |
| `hierarchical` | 旧摘要 + 新消息 → LLM 合并为新摘要 | 长对话，推荐默认 |

**触发条件**（任一满足即触发）：
- Token 阈值：STM 总 token 超过 `compress_trigger`（默认 30000）
- 轮次阈值：距上次压缩超过 `compress_rounds` 轮（默认 3 轮）

**Orchestrator 集成**：所有协作策略的后阶段（Writer、Synthesizer、评审细化）自动注入压缩后的 STM 上下文，让后期 Agent 了解完整协作历史而不会超出 token 限制。

## 依赖

```
langchain
langchain-core
langchain-deepseek
python-dotenv
scikit-learn
pypdf
jieba
streamlit
fastapi
uvicorn
jinja2
redis[hiredis]  # 可选，Redis Stack 记忆后端需要
pytest
PyMuPDF
numpy
pandas
dashscope       # 可选，百练 Embedding / Qwen-VL 需要
```

## 更新日志

### 2026-05-17：跨项目架构优化（借鉴 AutoGen / CrewAI / MetaGPT）

**Token 追踪与终止条件（AutoGen）**
- `extract_token_usage()` 从 LLM 响应提取真实 prompt/completion tokens
- `AgentMessage` 新增 `prompt_tokens`、`completion_tokens`、`triggered_by` 字段
- 新建 `conditions.py`：6 种可组合终止条件（`MaxRound`、`TokenBudget`、`Timeout`、`QualityThreshold`、`External`、`Compound`）
- `solve_with_review` 每轮检查终止条件，任一触发即优雅退出
- `WorkflowResult.save_state()` / `load_state()` JSON 检查点，支持中断恢复

**LLM 驱动记忆索引（CrewAI）**
- `MemoryManager._analyze_for_archive()` 调用 LLM 自动提取 `scope`、`importance`、`model_types`
- LTM 新增 `importance`/`scope` 字段，层级 scope 组织 + `search_by_scope()` 前缀搜索
- 复合重排序：FTS5 rank + 时间衰减（180 天半衰期）+ 访问热度 + 重要性
- 过采样因子 2x + `adaptive_recall()` 置信度驱动加深搜索

**因果追溯与成本追踪（MetaGPT）**
- `AgentMessage.triggered_by` 记录上游 Agent，`format_for_context()` 展示 ← 追溯链
- `create_llm()` 支持 `max_tokens`，`.env` 支持 `DEEPSEEK_{ROLE}_MAX_TOKENS` 按 Agent 限制
- `WorkflowResult` 统计 `total_prompt_tokens`、`total_completion_tokens`、`estimated_cost_usd`、`elapsed_seconds`
- DeepSeek V4 定价费用估算（$0.27/1M prompt + $1.10/1M completion）

**测试 49 → 65**（新增 16 个：终止条件、Token 提取、AgentMessage 字段）

### 2026-05-17：工程质量全面升级

**Orchestrator 容错恢复**
- `_safe_invoke` / `_safe_stream` 包裹所有 Agent 调用，失败返回降级文本而非崩溃
- `WorkflowResult` 新增 `errors` 字段追踪错误，`format_overview()` 展示错误摘要
- 并行策略中 ThreadPoolExecutor 异常独立捕获，编程/写作不会互相影响

**Web 界面修复**
- 实现 5 个无效按钮：运行代码、导出 .py、编译 LaTeX PDF、导出 .tex、打包下载全部
- 新增 `GET /api/health` 和 `GET /api/status` 端点，含记忆统计
- `_active_tasks` 加 `asyncio.Lock` 解决并发竞态，任务 600s 超时保护

**代码去重**
- `normalize_llm_content()` 提取到 `base.py`，compressor / gepa / cli 统一复用
- `ConstraintCheck` 合并到 `constraints.py`（含 `summary()` 方法），移除 `evaluator.py` 重复定义

**死代码清理**
- 移除 `nature_skills/loader.py` 中未使用的 `load_tool()`、`get_summary_template()`
- 移除 `cli.py` 中未使用的 `build_rag_index()`

**配置增强**
- `Settings` 新增 `retry_delay`、`tool_timeout`、`sandbox_memory_mb`，支持 .env 覆盖
- `requirements.txt` 补全 `dashscope`、`numpy`、`pandas`

**测试**
- 新增 `test_core.py`（26 个测试）：`normalize_llm_content`、重试分类、分段 STM、压缩策略触发
- 全部 49 个测试通过

**CLI 增强**
- 新增 `/compress` 命令手动触发上下文压缩
- `/memory` 显示压缩前缀状态
- 帮助文本补充 `/stream` 命令

### 2026-05-17：上下文压缩机制

**两段式 STM 存储**
- STM 改为 `compressed_prefix` + `recent_window` 两段式结构
- `compress_older()`：将超出窗口的旧消息提取为文本，同时清理 token 计数
- `format_context()`：返回压缩前缀 + 最近消息的整合视图，自动控制 token 预算

**多策略压缩器**
- 三种策略：`sliding_window`（纯截断）、`summarize`（LLM 一次性摘要）、`hierarchical`（增量合并，默认）
- 增量压缩提示词：已有摘要 + 新消息 → 合并为新摘要，保留关键脉络
- 新增轮次触发：每 N 轮自动压缩一次（默认 3 轮），与 token 阈值组合判断
- `force_compress()`：支持手动触发压缩

**Orchestrator 集成**
- 新增 `_build_prompt()` 统一提示词构建方法，自动注入 STM 压缩上下文
- 新增 `_get_stm_context()` 获取带压缩摘要的格式化文本
- 所有四种策略（sequential/review/parallel/stream）的后期阶段均注入压缩上下文
- 前期阶段（Modeler/Programmer）仍获取完整直接依赖输出，不影响方案质量

**Redis 兼容**
- `RedisSharedMemory` 支持 `compressed_prefix` 序列化/反序列化
- `compress_older` / `set_compressed_prefix` 自动持久化到 Redis JSON

### 2026-05-12：工程质量升级

**RAG 检索优化**
- 注入 61 个数模领域专有术语到 jieba 分词词典（如"层次分析法""NSGA-II""Pareto前沿"），避免被错误切分
- 动态相似度阈值：取检索结果平均分的 30% 作为下限，自动过滤噪音
- MMR 去重：相邻 chunk 内容重合度 > 50% 时只保留得分更高的，节省上下文空间
- LaTeX 公式保护：索引时用占位符替换公式，分词后再恢复，避免 `$x_i^k$` 被切成碎片

**重试机制优化**
- 区分可重试错误（429/5xx/网络超时）和不可重试错误（401/403/context length exceeded）
- 不可重试错误立即抛出，不再浪费重试次数和等待时间
- 重试时打印等待时间，方便调试

**评审退出条件改进**
- 原先用脆弱的关键词匹配 `"无问题" in review` 判断是否继续评审
- 改为调用 LLM 做语义判断（`_review_needs_revision`），不依赖特定措辞

**`python_exec` 安全加固**
- 执行前注入安全前导代码：512MB 内存上限（`resource.setrlimit`）
- 拦截 `os.system`、`eval`、`exec`、`subprocess.Popen` 等危险调用
- 文件写操作限制在沙箱目录内

**新增 DataEngineerAgent**
- 第六个专业智能体，负责赛题数据的清洗、探索与特征工程
- 输出结构：数据概况 → 清洗方案 → 特征工程 → 可视化建议 → 格式规范 → 风险提示
- 所有策略方法新增 `enable_data_engineer` 参数，按需启用
- 配置支持 `DEEPSEEK_DATA_ENGINEER_TEMPERATURE` 单独调温

**安全沙箱 (`python_exec`)**
```python
# 自动注入的安全限制
- 内存上限 512MB (resource.RLIMIT_AS)
- 禁用 os.system / eval / exec / __import__
- 文件写入限制在 output/ 目录
```

## License

MIT
