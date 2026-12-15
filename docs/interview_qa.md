# kb-agent 项目深挖问答（面试准备）

> 原则：只讲真实做过的；数字来自 `EVAL.md` 和代码；不会的明确说不会，别硬编。
> 面试前至少练三遍：30 秒介绍、3 分钟架构、每题 1 分钟回答。

---

## 0. 三段式介绍

### 30 秒

> 我做了一个 RAG / Agent 知识库助手 `kb-agent`，从零实现了 BGE + TF-IDF 混合检索、手写 ReAct Agent 循环、3 个工具（知识库检索、计算器、只读 SQLite）、FastAPI + Streamlit 服务，以及 30 条评估集。在 30 题评估集上检索 Hit@5 100%、答案/引用/拒答 100%，Agent 多步任务 10/10。

### 2 分钟

1. **背景**：为了转型 Agent 开发，需要一个能展示全链路的项目；不希望只是调 LangChain，所以每一步自己写。
2. **检索**：10 篇笔记 → 63 个 chunk；BGE 中文 embedding + TF-IDF 混合检索；usearch HNSW 索引；加“每来源最多 2 块”的多样性重排。
3. **Agent**：手写 ReAct 风格循环，用 DeepSeek function calling；工具 JSON schema；工具结果回填；最大步数、超时、重复动作检测、trace。
4. **服务化**：FastAPI 提供 `/chat` `/agent` `/health` `/stats`；Streamlit 聊天界面；会话记忆 5 轮 + 查询改写；请求指标 P50/P95。
5. **评估**：30 题分层评估集；检索指标 + 端到端答案/引用/拒答/延迟/tokens/成本；通过多样性重排把多跳 Hit@5 从 95% 提到 100%。

### 5 分钟（画架构图讲）

按 `README.md` 的 Mermaid 图顺序讲：

```
用户 → Streamlit → FastAPI → SessionStore（最近 5 轮）
                         ├→ RagPipeline → 混合检索 → 10 篇笔记 / 63 chunks
                         └→ ReActAgent → 3 个工具 → DeepSeek
```

每讲一层说清楚：**输入、输出、为什么这么设计、指标是多少、局限是什么**。

---

## 1. 为什么做这个项目？为什么不用现成框架？

- 目标岗位是 Agent 开发 / 大模型应用开发，需要能证明“能落地”的项目，而不是课程作业。
- 手写一遍 RAG 和 ReAct，能讲清楚每一步的输入输出、失败模式和指标；直接用 LangChain 容易停在“会调 API”。
- 项目规模小，手写循环约 300 行，可控、可调试、trace 清晰；以后需要多分支、持久化、多 Agent 时再考虑 LangGraph。

## 2. 为什么用 RAG，不微调？

- 知识库只有 10 篇笔记、频繁更新，RAG 改文档就能更新，不需要重训。
- 需要引用溯源，RAG 能把 `[1][2]` 对应到具体文件和章节；微调很难给出可靠出处。
- 微调成本高、容易过拟合小数据、更新慢；这个场景没有风格/领域适配的强需求。
- 什么时候考虑微调：固定领域术语/风格、大量标注数据、推理时不想带长上下文、有 GPU 预算。

## 3. 整体架构是什么？

- **数据层**：Markdown 文档 → loader → chunker（按 H2 + 窗口）→ 63 个 chunk。
- **检索层**：BGE embedding + TF-IDF 混合；usearch HNSW 索引；多样性重排；向量缓存到 `data/index/`。
- **生成层**：DeepSeek `deepseek-chat`，prompt 里给资料编号、要求只根据资料回答、给拒答话术。
- **Agent 层**：ReAct 循环 + 3 个工具（知识库检索、计算器、只读 SQLite）。
- **服务层**：FastAPI + Streamlit + 会话记忆 + 请求指标。
- **评估层**：30 条评估集 + 3 个评估脚本（检索 / RAG 端到端 / Agent）。

## 4. 切分策略怎么定的？

- 先按 Markdown 二级标题 `##` 切段，再按 500 字窗口切，overlap 80 字。
- 向量化时把**文档标题 + 章节标题 + 正文**拼在一起；metadata 保留 source / heading / title。
- 原因：
  - 标题含主题词（比如“基本流程”），不参与 embedding 会检索不到；
  - 500 字左右能保证一个 chunk 语义相对集中；
  - overlap 避免关键句被切断。
- 结果：10 篇笔记 → 63 个 chunk / 63 个章节。
- 可以改进：语义切分、父子块 small-to-big、PDF/表格/代码特殊处理。目前只支持 Markdown / TXT。

## 5. 为什么混合检索？BGE 和 TF-IDF 权重怎么来的？

- 纯 BGE 语义强，但小模型对专有名词（FAISS / Chroma / Milvus）和精确术语不敏感。
- 纯 TF-IDF 对 prompt、记忆这类需要语义区分的题会错 top-1。
- 融合公式：`score = 0.6 * normalize(BGE cosine) + 0.4 * TF-IDF cosine`。
- 权重是扫出来的：0.4–0.7 都是稳定区间，取 0.6 略偏语义。
- 30 题评估集：TF-IDF Hit@5 80%，纯 BGE 95%，混合 95%，加多样性重排后 100%。

## 6. 为什么用 usearch，不用 FAISS / Chroma？

- 当前环境是 Python 3.15，`faiss-cpu` 和 `chromadb` 还没有对应 wheel，pip 装不上。
- `usearch` 提供 HNSW 索引，wheel 可用；失败时自动退回 NumPy 精确检索。
- 检索层接口独立，换库只改 `store.py`；数据量只有 63 个 chunk，HNSW 和精确检索差异很小。
- 如果数据到百万级或需要服务化，会换 Milvus / Qdrant / pgvector。

## 7. BGE 模型细节？查询和文档怎么编码？

- 模型：`BAAI/bge-small-zh-v1.5`，512 维，中文，CPU 可跑，模型约 100MB。
- 文档侧直接编码 `embedding_text`；查询侧加 BGE 推荐的中文检索指令：「为这个句子生成表示以用于检索相关文章：」。
- 向量 L2 归一化，用余弦相似度（等价于归一化后的点积）。
- 向量缓存：缓存键包含模型名、切分参数、每篇文档内容哈希；文档或参数变化自动失效。

## 8. 多样性重排是什么？为什么有效？

- 问题：多跳题 Q16「LangChain、LlamaIndex、LangGraph 怎么选？选择时可以参考哪些评估指标？」需要同时命中 `langchain-llamaindex.md` 和 `evaluation.md`；优化前 top-5 被前者 7 个片段占满，后者排第 9–10 位。
- 做法：在 `RagPipeline.retrieve` 排序后，限制每个来源最多保留 `max_per_source=2` 个片段，剩余名额让给其他来源。
- 结果：Hit@5 95% → **100%**，MRR 0.674 → **0.708**，端到端答案准确率 96.7% → **100%**。
- 取舍：`max_per_source=1` 的 MRR 更高（0.750），但同一文档只留 1 段，可能丢同文档内多段信息；所以默认 2，`--max-per-source 0` 可关闭。

## 9. 为什么手写 ReAct 循环？和 LangChain / LangGraph 什么关系？

- 手写循环能完全控制：最大步数、超时、重复动作检测、工具异常回填、trace 结构。
- 不依赖框架，面试时每一步都能讲清楚；项目也保留了“以后接 LangGraph”的接口。
- 什么时候上框架：多分支/条件图、状态持久化、人工介入、多 Agent 协作、团队已有技术栈；不是“不用框架就更高级”，而是当前规模手写更透明。

## 10. ReAct 循环具体怎么跑的？

1. 把 system prompt、历史消息、用户问题、工具 schema 发给 DeepSeek；
2. 模型返回 `tool_calls`（可多个）；
3. 工程侧解析参数、执行工具，把结果作为 `role=tool` 消息回填（带 `tool_call_id`）；
4. 继续下一轮，直到模型不再调用工具并给出最终回答；
5. 每一步记录 thought / tool_calls / observations / 耗时 / tokens，保存 trace JSON。

- 用的是 OpenAI 兼容的 **function calling**，不是解析模型输出的 “Thought:” 文本；后者容易被格式变化弄坏。
- 最大步数 6；达到上限会再发一次“不带工具”的收尾请求，让模型基于已有信息回答。

## 11. 怎么防止死循环、超时、工具出错？

- 最大步数 6；整体超时 120s；OpenAI SDK 单次调用超时 60s。
- 重复动作：相同 `(工具名, 参数)` 不重复执行；连续拦截 2 次后停止并收尾。
- 工具异常、非法 JSON、未知工具、SQL 被拒绝：都转成可读的 Observation 返回给模型，让模型自己恢复。
- 工具内部限制：SQL 5s 查询超时 + 只读 + 最多 50 行；计算器 AST 白名单、表达式 ≤200 字符、指数 ≤1000。
- 测试：FakeClient 脚本化测试覆盖“重复动作、最大步数收尾、超时、非法参数恢复”等场景。

## 12. 三个工具怎么设计的？SQL 怎么保证安全？

| 工具 | 输入 | 安全 / 边界 |
|---|---|---|
| `search_knowledge_base` | query、top_k(1-5) | 复用混合检索，返回片段 + 来源 + 分数 |
| `calculator` | expression | AST 白名单，不执行代码；限制长度/指数/除零 |
| `query_database` | sql | 只允许 SELECT / WITH；禁止写操作和多语句；read-only URI；进度处理器 5s 超时；最多 50 行 |

- SQLite 表：`notes(id, filename, title, char_count, section_count)`、`sections(id, note_id, seq, heading, char_count)`。
- 数据库从 `data/docs` 自动生成，用文档指纹判断是否重建；10 篇 / 7716 字 / 63 章节。
- 例子：Agent 回答“10 篇笔记 / 7716 字 / 平均 771.6 字”走的是 `query_database` → `calculator`。

## 13. 多轮会话记忆怎么做的？

- `SessionStore`：内存版，按 `session_id` 保存最近 5 轮，TTL 1 小时，最多 200 个会话，线程安全。
- RAG 模式：有历史时先用 LLM 把当前问题改写为独立检索 query（例：「它有哪些步骤？」→「RAG（检索增强生成）的基本流程包括哪些步骤？」），再检索；回答时带历史消息。
- Agent 模式：历史消息直接放进 Agent 的 messages。
- 局限：内存存储，重启丢失；生产化应换 SQLite / Redis；改写会增加一次 LLM 调用。

## 14. 评估体系怎么设计的？指标怎么算？

- 30 条评估集：10 单文档 + 10 跨文档多跳 + 10 无答案。
- 检索：`run_eval.py` 算 Hit@5 / Top-1 / MRR；多来源题要求所有期望来源都在 top-5。
- RAG 端到端：`run_rag_eval.py` 算答案关键词全覆盖、引用编号有效、引用命中/覆盖期望来源、无答案拒答、P50/P95 延迟、tokens、成本估算。
- 最终结果：检索 100% / 100% / 0.708；RAG 答案/引用/拒答 100%；P50 895ms、P95 2386ms；平均 700 tokens/次；Agent 10/10、平均 3 步、2.30s。
- 诚实说明：第一次严格关键词是 27/30；人工复核发现 2 题是同义词误判、1 题问题超出语料；原始结果保留，修正后重跑 30/30。样本只有 30 条、自写题，100% 不代表真实业务。

## 15. 最难的 bug 或优化是什么？（STAR）

可以讲三个，选一个展开：

1. **标题没参与向量化**：现象是问「RAG 的基本流程」时命中别的文档；定位到切分时 heading 单独存了、没进 embedding；把文档标题 + 章节标题拼进 embedding_text，IDF 改按文档统计；检索恢复。
2. **首请求 18.7s**：现象是服务启动后第一个 RAG 请求特别慢；定位到 BGE 懒加载；在 FastAPI 启动阶段预加载模型；首请求降到 1.96s。
3. **多跳题 top-5 被单文档占满**：现象是 Q16 漏掉 `evaluation.md`；加多样性重排（每来源最多 2 块）；Hit@5 95→100、答案准确率 96.7→100。

## 16. 延迟和成本怎么优化？

- 已做：模型预加载、向量缓存、限制候选数、`max_tokens`、SQL 行数/超时限制。
- 可继续做：流式输出改善感知延迟、rerank 小模型、上下文压缩、query 缓存、embedding 批处理、按问题难度路由模型、并发/异步。
- 当前成本：平均 700 tokens/次（prompt 529 / completion 171）；按假设单价（输入 ¥2/M、输出 ¥8/M）约 ¥2.43 / 千次查询。实际以官网价格为准。

## 17. 如果流量涨 100 倍怎么改？

- FastAPI 多 worker + 反向代理；会话存 Redis；向量库换 Milvus / pgvector / Qdrant；embedding 服务化或 GPU 批处理；
- LLM 网关做限流、重试、缓存、多模型路由；异步队列；Prometheus / OpenTelemetry 监控；鉴权、审计、日志脱敏。
- 当前是单机内存版，明确边界，不假装已经做过。

## 18. 安全方面怎么考虑？

- 工具层：计算器 AST 白名单、SQL 只读 + 禁写 + 超时、不执行资料里的代码。
- Prompt 层：声明资料是数据不是指令；但 prompt injection 不能只靠 prompt，生产要加输入过滤、工具权限、输出校验。
- 服务层：当前无鉴权，仅适合本地 / 内网演示；生产要加 auth、rate limit、日志脱敏。
- 密钥：`.env` 在 `.gitignore`，曾误把 key 写进 `.env.example`，已移出并恢复占位符；对外分享前检查。

## 19. 项目有什么不足？下一步做什么？

- 只支持 Markdown / TXT，PDF 还没做。
- 没有 rerank；没有人工评估/LLM 裁判；评估集只有 30 条。
- 会话是内存版；没有鉴权；Docker 未本机实测。
- 下一步：PDF 解析、rerank、多跳 query 分解、LangGraph、持久化会话、更多模型对比、CI、可观测性。

## 20. 为什么选你？和算法同学比有什么不同？

- 软件工程背景，能端到端交付：数据、检索、Agent、API、前端、评估、排障。
- 有真实指标和失败复盘，不是只跑通 demo；能讲清取舍和局限。
- 英语可读论文（CET-6 495 / IELTS 6.5）；PyTorch 有项目使用经验，正在补基础。
- 不把“精通大模型”挂嘴边，强调工程落地和学习速度。

---

## 英文 1 分钟自我介绍

> Hi, I'm Siyuan Cheng, a Software Engineering undergraduate at UESTC, graduating in 2027. I built kb-agent, a RAG/Agent knowledge-base assistant from scratch: hybrid retrieval with BGE and TF-IDF, a hand-written ReAct agent loop with three tools, a FastAPI and Streamlit service, and a 30-question evaluation set. On the eval set it achieved 100% retrieval Hit@5, 100% answer, citation, and refusal accuracy, and passed 10 out of 10 multi-step agent tasks. I'm looking for Agent or LLM application engineering roles in Guangzhou or Shenzhen.

---

## 面试前不要说的话

- ❌ “100% 准确率，效果完美” → ✅ “在自建的 30 题评估集上是 100%，样本还小，真实场景需要更大评估集。”
- ❌ “精通 PyTorch / 大模型” → ✅ “PyTorch 在 AU 项目里用过，能讲清 ResNet-18、Focal Loss、GCN 部分；正在系统补基础。”
- ❌ “我一个人做了生产级系统” → ✅ “这是个人项目，单机内存版，明确知道生产化要补什么。”
- ❌ “项目很水” → ✅ “项目规模不大，但我把检索、Agent、服务化、评估全链路走通了，也做了优化和复盘。”
- ❌ 展示 `.env` / API key / 终端历史。

## 可以反问面试官

1. 团队目前 Agent / LLM 应用落地的场景是什么？更偏平台还是业务？
2. 线上如何做评估和回归？有没有人工评测或线上指标？
3. 工具调用怎么管权限和沙箱？模型选型与成本怎么权衡？
4. 新人入职后前三个月主要做什么？
5. 团队现在最缺的能力是什么？
