# Week 4 报告：FastAPI + Streamlit + 多轮记忆 + Docker 配置

- **日期**：2026-12-15
- **环境**：Python 3.15.2 / FastAPI 0.168.1 / uvicorn 0.57.0 / Streamlit 1.68.0 / httpx 0.29.0
- **模型**：deepseek-chat；检索：BGE + TF-IDF 混合；索引：usearch
- **服务地址**：API `http://localhost:8000`，UI `http://localhost:8501`

## 实现了什么

### FastAPI 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 状态、文档数、chunk 数、embedder / retrieval / index / model、会话数 |
| GET | `/stats` | 总请求数、错误数、错误率、P50 / P95、按模式统计 |
| POST | `/chat` | RAG 或 Agent 问答；参数 `question`、`session_id`、`mode`（rag/agent）、`top_k` |
| POST | `/agent` | Agent 模式快捷入口 |
| GET | `/sessions/{id}` | 查看会话轮次与来源 |
| GET | `/sessions/{id}/history` | 查看给 LLM 的历史消息 |
| DELETE | `/sessions/{id}` | 清空会话 |

- 服务启动时预加载 BGE 模型，避免首个请求承担加载延迟。
- 请求指标在内存中统计最近 1000 次请求，按 rag / agent 分开记录。
- 错误处理：Pydantic 校验失败返回 422；业务异常返回 500；Agent 模型错误返回 502。

### 多轮会话记忆

- `SessionStore`：按 `session_id` 保存最近 **5 轮**对话，TTL 1 小时，最多 200 个会话，线程安全。
- RAG 模式：
  - 有历史时调用 `llm.rewrite_question` 把当前问题改写为独立检索 query；
  - 检索用改写后的 query，生成回答时带历史消息；
  - 响应中返回 `retrieval_question` 便于调试。
- Agent 模式：历史消息直接放进 Agent 的 messages，模型可以结合上下文决定工具调用。
- 会话重启后丢失（内存版），生产化需换 SQLite / Redis。

### Streamlit 界面

- 侧边栏：模式切换（RAG 问答 / Agent 多步）、健康状态、请求指标、清空会话。
- 聊天区：历史消息、来源折叠面板（文件 / 章节 / 分数 / 片段）、Agent 执行轨迹折叠面板（thought / tool call / observation）。
- 每条回答显示耗时和 token 用量。

### Docker

- `Dockerfile`：`python:3.12-slim`，安装 `requirements.txt`，默认启动 uvicorn。
- `docker-compose.yml`：`api`（8000）+ `ui`（8501）两个服务；`api` 带 healthcheck，`ui` 等 `api` 健康后启动；BGE 模型缓存放在命名卷 `hf_cache`；`.env` 通过 `env_file` 注入。
- `.dockerignore`：排除 `.env`、`.venv`、缓存、日志、数据库、测试结果。

## 本地端到端验证

### 单元测试

`python -m unittest discover -s tests`：**31 个测试全部通过**。

新增覆盖：

- 会话记忆：追加 / 历史 / 最多 5 轮裁剪 / 清空 / TTL 过期
- 指标：空数据、P50 / P95、错误率、按模式统计
- API（TestClient + stub pipeline/agent）：
  - `/health` 字段
  - RAG 两轮对话：第二轮拿到第一轮历史，`/sessions`、`/history`、`DELETE` 正常
  - `/agent` 返回步骤并提取知识库来源
  - 空问题 422；后端异常 500 且错误率计入 `/stats`

### 真实 HTTP 验证

启动 `uvicorn kb_agent.api:app` 后调用：

| 请求 | 模式 | 耗时 | tokens (prompt+completion) | 说明 |
|---|---|---|---|---|
| RAG #1：RAG 的基本流程是什么？ | rag | 1.96s | 550+222 | 首请求，预加载后不再慢 |
| RAG #2：它有哪些步骤？ | rag | 1.33s | 764+180 | 改写为独立 query 后检索 |
| Agent：笔记总数 / 总字数 / 平均字数 | agent | 1.31s | 1753+114 | 2 步：query_database → calculator |
| RAG #3：怎么减少幻觉？ | rag | 2.05s | 921+274 | 带来源 |

`/stats`（4 次请求）：`total_requests=4`、`errors=0`、`error_rate=0`、`P50=1327ms`、`P95=2046ms`。

### 多轮改写验证

第一轮：`RAG 的基本流程是什么？`

第二轮：`它有哪些步骤？`

- 历史消息数：4（2 轮 × 2）
- 改写结果：`RAG（检索增强生成）的基本流程包括哪些步骤？`
- 回答正确给出 7 个步骤并引用来源

### 首请求延迟优化

- 优化前：首个 RAG 请求 **18.7s**（包含 BGE 模型加载）
- 优化后：服务启动时预加载 BGE，首个 RAG 请求 **1.96s**

### Streamlit 验证

用 `streamlit.testing.v1.AppTest` 跑真实脚本（API 服务运行中）：

- 初始渲染无异常，标题、模式单选、聊天输入框正常
- RAG 模式提问：正常返回回答，出现「参考来源（5）」折叠面板
- 切换到 Agent 模式提问：正常返回「10 篇 / 7716 字」，出现「执行轨迹（2 步）」折叠面板
- 两次交互均无异常

另外直接启动 `streamlit run ui/streamlit_app.py`，根路径返回 200，`/_stcore/health` 返回 `ok`。

## Docker 说明

当前开发机没有安装 Docker，因此：

- `docker-compose.yml` 已用 YAML 解析校验，包含 `api` + `ui` 两个服务；
- `Dockerfile`、`.dockerignore` 已写好；
- **未在本机执行 `docker compose up --build`**。

安装 Docker Desktop 后验证：

```bash
cd kb-agent
copy .env.example .env    # 填 DEEPSEEK_API_KEY
docker compose up --build
```

预期：API http://localhost:8000/health 返回 ok，UI http://localhost:8501 可对话。首次启动容器会下载 BGE 模型（约 100MB，缓存到 `hf_cache` 卷）。

## 已知限制

- 会话记忆是内存版，重启丢失。
- 没有鉴权，仅适合本地 / 内网演示。
- Docker 未本机实测。
- 指标是进程内存统计，多 worker 时不聚合。
- RAG 查询改写会增加一次 LLM 调用；只有存在历史时才触发。

## 下一步（Week 5）

- 评估集扩到 30 条（加入多跳题）
- 记录最终指标：检索 Hit@5 / Top-1 / MRR、Agent 通过率、P95 延迟、平均 tokens
- 完善 README（架构图、快速开始、评估结果、部署）
- 录 3 分钟演示视频
- 准备简历 v3 的项目 bullet（用真实数字）
