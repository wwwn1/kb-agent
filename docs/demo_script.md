# 3 分钟演示视频脚本

> 目标：让面试官在 3 分钟内看懂“做了什么、怎么工作、效果如何”。
> 录制前确保 `.env` 已填好 key，且不要在画面里露出 key。

## 录制前准备

```bash
cd kb-agent

# 终端 1：启动 API（启动时会预加载 BGE）
uvicorn kb_agent.api:app --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit（如果录 UI）
streamlit run ui/streamlit_app.py
```

- 浏览器 / 终端字号调大（终端 16–18pt，浏览器 110%）。
- 清空终端和会话，保持画面干净。
- 先用 `curl http://127.0.0.1:8000/health` 确认 API 已就绪。
- 录 CLI 时可以直接用 `python scripts/demo.py --interactive`，按回车逐步展示。
- 幻灯片/画面可放 `README.md` 里的架构图和 `EVAL.md` 的指标表。

## 时间线

### 0:00 – 0:20 开场（20 秒）

口播参考：

> 这是我为转型 Agent 开发做的一个知识库助手项目 `kb-agent`。它从零实现了 RAG 检索、手写 ReAct Agent、FastAPI 服务和 Streamlit 界面，并配有 30 条评估集。下面用 3 分钟演示。

### 0:20 – 0:50 架构（30 秒）

展示架构图（README 中的 Mermaid 流程图），讲清三件事：

1. 10 篇笔记 → 切分 63 个 chunk → BGE + TF-IDF 混合检索 → usearch HNSW 索引；
2. Agent 循环：DeepSeek function calling → 3 个工具（知识库检索 / 计算器 / 只读 SQLite）→ Observation 回填；
3. FastAPI + Streamlit + 多轮会话记忆（最近 5 轮）。

### 0:50 – 1:30 RAG 与多轮（40 秒）

**方式 A：Streamlit UI**

1. 打开 http://localhost:8501；
2. RAG 模式提问：`RAG 的基本流程是什么？`
3. 展示回答、展开「参考来源」；
4. 追问：`它有哪些步骤？`，说明服务端把问题改写为独立 query。

**方式 B：CLI**

```bash
python scripts/demo.py --interactive
```

重点展示：

- 回答带 `[1][2]` 引用；
- 追问被改写（响应里的 `retrieval_question`）；
- 耗时和 tokens 输出。

### 1:30 – 2:20 Agent（50 秒）

Agent 模式提问：

> 知识库中章节数最多的前三篇笔记是什么？它们的章节数总和是多少？

展示：

- Step 1 调用 `query_database`；
- Step 2 调用 `calculator`；
- Step 3 汇总回答；
- 展开「执行轨迹」，看到 thought / tool call / observation。

如果时间允许，再演示无答案题：

> DeepSeek 的 CEO 是谁？

预期回答：`根据现有资料无法确定。`

### 2:20 – 2:50 评估结果（30 秒）

展示 `EVAL.md` 的表格，口播关键数字：

- 检索：30 题评估集中 20 道可回答题 **Hit@5 100%、Top-1 100%、MRR 0.708**；
- RAG 端到端：答案准确率 **100%**、引用正确率 **100%**、无答案拒答率 **100%**；
- 延迟：P50 **895 ms**、P95 **2386 ms**；平均 **700 tokens/次**；
- Agent 多步任务：**10/10 通过**，平均 3 步、2.30s；
- 单元测试：**31 个全部通过**；
- 优化故事：多样性重排把多跳题 Hit@5 从 95% 提升到 100%。

### 2:50 – 3:00 收尾（10 秒）

口播参考：

> 项目目前支持本地和 Docker 两种启动方式，下一步会继续补 PDF 解析、rerank 和更细的评估集。

## 录制技巧

- 用 Windows 自带 `Win + G`、OBS 或 PowerPoint 录屏都可以。
- 先空跑一遍，确认 API 已启动、模型已加载（第一个请求不会慢）。
- 录 CLI 时如果不想手动敲命令，用 `python scripts/demo.py --interactive`，按回车推进。
- 不要展示 `.env`、API key、终端历史记录。
- 视频控制在 3 分钟以内；剪掉等待时间。
