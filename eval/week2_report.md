# Week 2 报告：BGE embedding + 混合检索 + 检索评估

- **日期**：2026-12-15
- **环境**：Python 3.15.2 / torch 2.15.0+cpu / sentence-transformers 6.3.0 / transformers 5.27.1 / usearch 2.26.6 / numpy 2.5.5
- **Embedding**：`BAAI/bge-small-zh-v1.5`（本地 CPU，512 维，L2 归一化）
- **知识库**：10 篇笔记，63 个 chunk，top-k = 5
- **评估集**：`eval/questions.jsonl`，20 条可回答问题 + 2 条无答案问题

## 为什么用 usearch 而不是 FAISS / Chroma

当前 Python 3.15 环境没有 `faiss-cpu` 和 `chromadb` 的 wheel，`pip install` 找不到匹配版本。改用：

- **usearch 2.26.6**：HNSW 向量索引，接口与 FAISS 类似，提供近似最近邻检索；
- **NumPy 精确检索**：作为兜底，usearch 不可用时自动退回，同时用于重算余弦相似度。

> 经验：向量库只是检索层的一个组件，接口一致时可以替换；真正的效果取决于 embedding、切分和融合策略。

## 检索结果

| 方案 | Hit@5 | Top-1 | MRR | 说明 |
|---|---|---|---|---|
| TF-IDF（Week 1 基线） | 100% (20/20) | 85% (17/20) | 0.925 | 词面匹配，对专有名词稳 |
| BGE-small-zh-v1.5（纯向量） | 95% (19/20) | 95% (19/20) | 0.950 | 语义题强，专有名词题漏检 |
| **BGE + TF-IDF 混合（dense=0.6）** | **100% (20/20)** | **100% (20/20)** | **1.000** | Week 2 默认 |

### 融合权重扫描

`score = alpha * bge + (1 - alpha) * tfidf`

| alpha（BGE 权重） | Hit@5 | Top-1 | MRR |
|---|---|---|---|
| 0.0（纯 TF-IDF） | 20/20 | 17/20 | 0.925 |
| 0.3 | 20/20 | 19/20 | 0.975 |
| 0.4 | 20/20 | 20/20 | 1.000 |
| 0.5 | 20/20 | 20/20 | 1.000 |
| 0.6 | 20/20 | 20/20 | 1.000 |
| 0.7 | 20/20 | 20/20 | 1.000 |
| 0.8 | 20/20 | 19/20 | 0.975 |
| 0.9 | 20/20 | 19/20 | 0.963 |
| 1.0（纯 BGE） | 19/20 | 19/20 | 0.950 |

0.4–0.7 是稳定区间，默认取 **0.6**，略微偏向语义检索。

## 错误分析

### TF-IDF 的 3 个 Top-1 失误

- “RAG prompt 的要点有哪些？” → top-1 是 langchain-llamaindex，正确来源 prompt-engineering 排第 2。
- “如何防止 prompt 注入？” → top-1 是 agent-react，正确来源排第 2。
- “上下文超长时，Agent 记忆怎么处理？” → top-1 是 agent-react，正确来源排第 2。

原因：TF-IDF 只看词面，“prompt”“记忆”这些词在多篇笔记里都出现，无法区分主题。

### 纯 BGE 的 1 个漏检

- “FAISS、Chroma、Milvus 分别适合什么场景？” → top-5 里没有 embedding-vector-db.md（正确片段排第 9）。

原因：小模型对英文专有名词不敏感，而“分别适合什么场景”这种泛化表述与多篇笔记都相似；正确片段较长，语义被稀释。

### 混合检索如何解决

- 同一道题，TF-IDF 把正确的「向量库与索引」排到第 1；
- BGE 把另外三道语义题排到第 1；
- 加权融合后 20 道可回答题 **Top-1 全部命中**。

> 注意：样本只有 20 条，且题目由我们自己编写，100% 不代表真实场景一定完美；后续 Week 5 会扩到 30 条并加入多跳题。

## 端到端验证

问题：**FAISS、Chroma、Milvus 分别适合什么场景？**

- 检索 top-1：`embedding-vector-db.md > 向量库与索引`（hybrid score 0.325）
- 回答：正确区分 FAISS / Chroma / Milvus / Qdrant，引用 [1]
- token：prompt 611 / completion 165
- LLM 调用耗时：3.07s（不含模型加载与检索）
- 模型加载：约 3–5s；第二次运行向量缓存命中

Week 1 基准（不同问题：RAG 的基本流程）：prompt 598 / completion 209 / 8.86s。不同问题不能直接比延迟，但单次问答的 token 规模都在 600–800 左右。

## 产物

- `kb_agent/embedder.py`：`BgeEmbedder` + `TfidfEmbedder`（统一 `embed_documents` / `embed_query` 接口）
- `kb_agent/store.py`：usearch HNSW + NumPy 兜底
- `kb_agent/rag.py`：向量缓存（`data/index/`）+ 混合检索
- `eval/questions.jsonl`：22 条评估集
- `eval/run_eval.py`：Hit@k / Top-1 / MRR 评估脚本
- `eval/results/`：`tfidf.json`、`bge_dense.json`、`bge_hybrid.json`

## 下一步（Week 3）

- 手写 ReAct Agent 循环：Thought → Action → Observation
- 工具：知识库检索、计算器、SQLite 查询
- 记录 trace、最大步数、超时
- 评估：多步问题、工具调用正确率、步数合理性
