# kb-agent

一个从零实现的 RAG / Agent 知识库助手，作为 Agent 开发岗的转型项目。

GitHub：https://github.com/wwwn1/kb-agent

**当前状态：Week 5 完成 — 30 条评估集 + 多样性重排优化 + EVAL.md + 演示脚本 + 简历素材**

## 它做什么

用户用自然语言提问，系统从本地 Markdown 文档中检索相关片段，交给 DeepSeek 生成带来源引用的回答。

刻意不用 LangChain / LlamaIndex，先把 RAG 的每一步手写一遍：

```
data/docs/*.md
   │  loader
   ▼
documents
   │  chunker（按标题 + 窗口切分）
   ▼
chunks（source + heading + text）
   │  embedder（BGE 中文模型；可切回 TF-IDF 基线）
   ▼
vectors（带磁盘缓存 data/index/）
   │  query → usearch HNSW 取 dense 候选
   │         + TF-IDF 取 sparse 候选
   │         → 加权融合（BGE 0.6 + TF-IDF 0.4）
   ▼
retrieved chunks
   │  prompt（编号 + 来源 + 约束）
   ▼
DeepSeek API → answer + [1][2] 引用
```

> **为什么不用 FAISS：** 当前环境是 Python 3.15，`faiss-cpu` 和 `chromadb` 还没有对应 wheel；因此用 `usearch` 的 HNSW 索引，失败时自动退回 NumPy 精确检索。Week 1 的 TF-IDF 保留为基线，可用 `--embedder tfidf` 复现对比。

> **为什么加混合检索：** 纯 BGE 在语义题上很强，但遇到 FAISS / Chroma / Milvus 这类专有名词会漏检；TF-IDF 正好补上词面匹配。两者按 0.6 / 0.4 融合后，评估集 Top-1 从 95% 提升到 100%。可用 `--retrieval dense` 切回纯向量对比。

## 系统架构

```mermaid
flowchart LR
    U["用户 / Streamlit UI"] --> API["FastAPI<br/>/chat /agent /health /stats"]
    API --> S["SessionStore<br/>最近 5 轮 + 查询改写"]
    API --> RAG["RagPipeline"]
    API --> AG["ReActAgent"]
    RAG --> RET["混合检索<br/>BGE 0.6 + TF-IDF 0.4<br/>usearch HNSW + 多样性重排"]
    RET --> DOC[("data/docs<br/>10 篇 / 63 chunks")]
    AG --> T1["search_knowledge_base"]
    AG --> T2["calculator（AST 白名单）"]
    AG --> T3["query_database（只读 SQLite）"]
    T1 --> RET
    T3 --> DB[("notes / sections")]
    RAG --> LLM["DeepSeek API"]
    AG --> LLM
```

## 快速开始

要求：Python 3.10+。

```bash
cd kb-agent

# 1. 创建虚拟环境（Windows）
python -m venv .venv
.venv\Scripts\activate

# 2. 安装依赖（国内网络可加清华源）
pip install -r requirements.txt
# pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 配置 API key
copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 4. 只检索，不调用 LLM（无需 API key）
python ask.py "RAG 的基本流程是什么？" --retrieve-only

# 5. 完整问答
python ask.py "RAG 的基本流程是什么？"

# 6. 用 Week 1 的 TF-IDF 基线对比
python ask.py "RAG 的基本流程是什么？" --retrieve-only --embedder tfidf
```

首次运行 BGE 会从 Hugging Face 下载模型（约 100MB），之后走本地缓存。国内网络默认走 `HF_ENDPOINT=https://hf-mirror.com`，可在 `.env` 中修改。

也可以直接运行模块：

```bash
python -m kb_agent.cli "ReAct 怎么防止死循环？" --retrieve-only
```

## 常用参数

```bash
python ask.py "问题" --retrieve-only   # 只看检索结果和分数
python ask.py "问题" --top-k 3         # 调整召回数量
python ask.py "问题" --docs data/docs  # 指定文档目录
python ask.py "问题" --embedder tfidf  # 切回 Week 1 基线
python ask.py "问题" --no-cache        # 不使用磁盘向量缓存
```

## Agent 模式（Week 3）

```bash
python agent.py "知识库一共有多少篇笔记？总字数是多少？平均每篇多少字？"
python agent.py "问题" --max-steps 6 --timeout 120
python agent.py "问题" --no-trace          # 不打印执行轨迹
python agent.py "问题" --no-save-trace     # 不保存 trace JSON
```

Agent 采用手写 ReAct 风格循环（DeepSeek OpenAI 兼容 function calling，不依赖 LangChain / LangGraph）：

- **循环**：模型决定调用工具 → 工程侧执行 → Observation 回填 → 多步直到给出最终回答
- **工具**：

| 工具 | 作用 |
|---|---|
| `search_knowledge_base` | 检索本地知识库，返回片段 + 来源 + 分数 |
| `calculator` | 安全计算数学表达式（AST 白名单，不执行代码） |
| `query_database` | 只读 SQL 查询 `notes` / `sections` 表（从 10 篇笔记自动生成 `data/agent.db`） |

- **控制**：最大步数（默认 6）、整体超时（默认 120s）、LLM 调用超时、重复动作检测、工具异常回填
- **Trace**：每步记录 thought / tool call / observation / 耗时 / tokens，保存到 `logs/agent_trace_*.json`

Agent 评估：

```bash
python eval/run_agent_eval.py
```

`eval/agent_questions.jsonl` 共 10 条多步问题，检查工具调用和最终回答关键词。当前结果：**10/10 通过**，平均 2.9 步、平均 3587 tokens、平均 3.05s。详见 `eval/week3_report.md`。

## 10 分钟快速验证

陌生人拿到仓库后，按下面顺序可在 10 分钟内看到完整效果：

```bash
cd kb-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt          # 国内可加 -i https://pypi.tuna.tsinghua.edu.cn/simple
copy .env.example .env                   # 填入 DEEPSEEK_API_KEY

# 1. 不调用 LLM，验证检索（首次会下载 BGE 模型）
python ask.py "RAG 的基本流程是什么？" --retrieve-only

# 2. RAG 完整问答
python ask.py "RAG 的基本流程是什么？"

# 3. Agent 多步任务
python agent.py "知识库一共有多少篇笔记？总字数是多少？"

# 4. 评估（前两个不调用 LLM，第三个调用 DeepSeek）
python eval/run_eval.py
python eval/run_agent_eval.py --limit 2
python eval/run_rag_eval.py --limit 3

# 5. 单元测试
python -m unittest discover -s tests -v
```

## Web 服务（Week 4）

### 本地启动

```bash
cd kb-agent
# 终端 1：启动 API
uvicorn kb_agent.api:app --host 0.0.0.0 --port 8000

# 终端 2：启动 Streamlit 界面
streamlit run ui/streamlit_app.py
```

- 界面：http://localhost:8501
- API 文档（Swagger）：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

### Docker 启动

```bash
cd kb-agent
copy .env.example .env        # 填入 DEEPSEEK_API_KEY
docker compose up --build
```

- API：http://localhost:8000
- UI：http://localhost:8501
- 首次启动会下载 BGE 模型（约 100MB，缓存在命名卷 `hf_cache`）
- 说明：当前开发机没有安装 Docker，`Dockerfile` / `docker-compose.yml` 已写好但未在本机实际构建；本地验证走的是 uvicorn + streamlit。

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 状态、文档数、chunk 数、embedder / retrieval / index |
| GET | `/stats` | 请求总数、错误率、P50 / P95 延迟、按模式统计 |
| POST | `/chat` | RAG 或 Agent 问答；参数 `question`、`session_id`、`mode`（rag/agent）、`top_k` |
| POST | `/agent` | Agent 模式快捷入口 |
| GET | `/sessions/{id}` | 查看会话轮次与来源 |
| DELETE | `/sessions/{id}` | 清空会话 |
| GET | `/docs` | Swagger 文档（FastAPI 自带） |

### 多轮会话记忆

- 服务端按 `session_id` 保存最近 **5 轮**对话，TTL 1 小时，内存存储（重启丢失）。
- RAG 模式：有历史时先用 LLM 把当前问题改写为独立检索 query（`llm.rewrite_question`），再检索；回答时带上历史。
- Agent 模式：历史消息直接传给 Agent 的 messages，模型可结合上文决定工具调用。
- 界面侧边栏可切换 RAG / Agent、查看健康状态与请求指标、清空会话。

### 请求指标

`GET /stats` 返回：

- `total_requests`、`errors`、`error_rate`
- `p50_ms`、`p95_ms`（最近 1000 次请求）
- `by_mode`（rag / agent 分开统计）

## 知识库文档

`data/docs/` 下共 10 篇 Markdown 笔记：

1. RAG 基础
2. Embedding 与向量库
3. 文本切分策略
4. Prompt 工程
5. DeepSeek API 速查
6. LangChain / LlamaIndex / LangGraph
7. ReAct 与工具调用
8. Agent 记忆管理
9. 幻觉与引用溯源
10. RAG 评估

**Word 备份**：`data/docs/知识库笔记合集.docx`（封面 + 目录 + 标题层级 + 列表 + 代码块 + 页码）。loader 只读取 `.md` / `.markdown` / `.txt`，不会把 Word 备份重复入库。

修改笔记后重新生成 Word 备份（需要 `python-docx`）：

```bash
python scripts/export_notes_docx.py
```

## 目录

```
kb-agent/
├── ask.py                  # RAG 命令行入口
├── agent.py                # Agent 命令行入口
├── kb_agent/
│   ├── config.py           # .env / 环境变量
│   ├── loader.py           # 读取 Markdown / TXT
│   ├── chunker.py          # 按标题 + 窗口切分
│   ├── embedder.py         # BGE embedding + TF-IDF 基线
│   ├── store.py            # usearch HNSW / NumPy 向量检索
│   ├── llm.py              # DeepSeek 调用 + 查询改写
│   ├── rag.py              # 检索 + 生成流水线（含向量缓存）
│   ├── db.py               # SQLite notes / sections 元数据
│   ├── tools.py            # 知识库检索 / 计算器 / 只读 SQL
│   ├── agent.py            # 手写 ReAct 循环 + trace
│   ├── agent_cli.py        # Agent 命令行
│   ├── sessions.py         # 多轮会话记忆
│   ├── metrics.py          # 请求指标（P95 / 错误率）
│   ├── api.py              # FastAPI 服务
│   └── cli.py              # RAG 命令行
├── ui/streamlit_app.py     # Streamlit 聊天界面
├── docs/demo_script.md     # 3 分钟演示视频脚本
├── EVAL.md                 # 完整评估报告（指标 + 优化前后对比）
├── Dockerfile              # API / UI 共用镜像
├── docker-compose.yml      # api + ui 两个服务
├── data/docs/              # 10 篇知识库笔记 + Word 备份
├── data/index/             # 向量缓存（自动生成，已 gitignore）
├── data/agent.db           # SQLite 元数据（自动生成，已 gitignore）
├── logs/                   # Agent trace（自动生成，已 gitignore）
├── eval/
│   ├── questions.jsonl     # 30 条检索/RAG 评估题
│   ├── agent_questions.jsonl
│   ├── run_eval.py         # 检索评估
│   ├── run_rag_eval.py     # RAG 端到端评估
│   ├── run_agent_eval.py   # Agent 评估
│   └── results/            # 评估结果 JSON（已 gitignore）
├── scripts/                # Word 导出 + demo.py 演示脚本
├── tests/                  # 检索 / 向量库 / 工具 / Agent / API 测试
├── .env.example
└── requirements.txt
```

## 运行测试

不需要 API key：

```bash
python -m unittest discover -s tests -v
```

## 检索评估

`eval/questions.jsonl` 包含 20 条可回答问题和 2 条无答案问题。评估只看检索，不调用 LLM：

```bash
# BGE（默认）
python eval/run_eval.py

# Week 1 TF-IDF 基线
python eval/run_eval.py --embedder tfidf

# 保存 JSON 结果
python eval/run_eval.py --output eval/results/bge.json
```

指标：Hit@5、Top-1、MRR；无答案题单独统计检索是否为空（拒答由 LLM 阶段判断）。

| 方案 | Hit@5 | Top-1 | MRR | 说明 |
|---|---|---|---|---|
| TF-IDF（Week 1 基线） | 100% (20/20) | 85% (17/20) | 0.925 | 词面匹配，稳定但语义弱 |
| BGE-small-zh-v1.5（纯向量） | 95% (19/20) | 95% (19/20) | 0.950 | 语义强，专有名词题漏检 |
| BGE + TF-IDF 混合（dense=0.6） | 100% (20/20) | 100% (20/20) | 1.000 | Week 2 默认 |

> 评估集：20 条可回答 + 2 条无答案；无答案题两条都召回了低分片段（拒答由 LLM 阶段处理，Week 5 再评）。
> 详细记录见 `eval/week2_report.md`。

## 最终评估结果（Week 5）

30 条评估集：10 单文档 + 10 跨文档多跳 + 10 无答案。完整方法、优化前后对比与评估标准修正记录见 [EVAL.md](EVAL.md)。

| 评估 | 指标 | 结果 |
|---|---|---|
| 检索（20 道可回答题） | Hit@5 / Top-1 / MRR | **100% / 100% / 0.708** |
| RAG 端到端（30 题） | 答案准确率 / 引用正确率 / 拒答率 | **100% / 100% / 100%** |
| RAG 延迟 | P50 / P95 | **895 ms / 2386 ms** |
| RAG 成本 | 平均 tokens / 估算成本 | **700 tokens/次 / ¥2.43 每千次** |
| Agent 多步（10 题） | 通过率 / 平均步数 / 平均耗时 | **10/10 / 3.00 步 / 2.30s** |
| 单元测试 | 通过数 | **31 / 31** |

**优化故事**：多跳题 top-5 被单篇文档占满 → 增加“每来源最多 2 块”的多样性重排 → 检索 Hit@5 95% → **100%**，端到端答案准确率 96.7% → **100%**。

## 演示

- 3 分钟演示视频脚本：[docs/demo_script.md](docs/demo_script.md)
- 一键 CLI 演示（需先启动 API）：`python scripts/demo.py --interactive`

## 六周路线

- [x] Week 1：手写最小 RAG，CLI 带来源回答
- [x] Week 2：BGE embedding + usearch HNSW + 混合检索 + 命中率@5 100%
- [x] Week 3：ReAct Agent 循环 + 3 个工具 + trace + Agent 评估 10/10
- [x] Week 4：FastAPI + Streamlit + 多轮会话记忆 + Docker 配置
- [x] Week 5：30 条评估集 + 多样性重排优化 + EVAL.md + 演示脚本 + 简历素材
- [ ] Week 6：简历 v3 + 投递

## 已知限制（Week 5）

- 评估集只有 30 条，由项目作者自写；100% 不代表真实业务场景一定完美。
- 答案准确率用关键词自动判定，不是人工或 LLM 裁判逐条打分；同义表达可能误判。
- 成本是按可配置单价的估算，不是实际账单。
- 会话记忆是内存版，服务重启后丢失；生产化需要 SQLite / Redis。
- 当前开发机没有 Docker，Docker 配置未本机实测；本地验证走 uvicorn + streamlit。
- 只支持 Markdown / TXT，PDF 解析还没做。
- 没有 rerank；混合检索 + 多样性重排之后直接拼接上下文。
- 没有鉴权；仅适合本地 / 内网演示。
- SQL 工具只覆盖 `notes` / `sections` 两张表。
- Agent 依赖 DeepSeek 的 function calling；换模型需要验证工具调用兼容性。
- 3 分钟演示视频脚本已准备，但视频本身需要本人录屏。
- Word 备份不参与检索（loader 只读 Markdown / TXT）。

## 安全

- `.env` 已在 `.gitignore` 中，不要提交 API key。
- 示例文档为自写内容；换成自己的资料时，注意不要放入公司或实验室未公开数据。
