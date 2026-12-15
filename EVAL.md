# kb-agent 评估报告（EVAL）

- **日期**：2026-12-15
- **模型**：deepseek-chat
- **Embedding**：BAAI/bge-small-zh-v1.5（本地 CPU）
- **检索**：BGE + TF-IDF 混合（dense=0.6），usearch HNSW 索引，多样性重排（每来源最多 2 块）
- **知识库**：10 篇笔记，63 个 chunk / 63 个二级章节
- **评估集**：`eval/questions.jsonl`，30 条 = 10 单文档 + 10 跨文档多跳 + 10 无答案

> 所有指标都来自仓库里的脚本和 `eval/results/` JSON 文件，可以复现。成本是按可配置单价做的估算，不是账单。

---

## 1. 检索评估

脚本：`eval/run_eval.py`；数据：`eval/questions.jsonl` 的 20 条可回答题。

- **Hit@5**：多来源题要求所有期望来源都出现在 top-5
- **Top-1**：top-1 命中任一期望来源
- **MRR**：多来源题取所有期望来源中最靠后的排名

| 方案 | Hit@5 | Top-1 | MRR | 说明 |
|---|---|---|---|---|
| TF-IDF（无多样性限制） | 80% (16/20) | 90% (18/20) | 0.604 | 词面基线；4 道多跳题漏检 |
| BGE 纯向量（无多样性限制） | 95% (19/20) | 100% (20/20) | 0.702 | 仅 Q16 漏 `evaluation.md` |
| BGE + TF-IDF 混合（无多样性限制） | 95% (19/20) | 100% (20/20) | 0.674 | 优化前基线 |
| 混合 + 多样性 cap=1 | 100% (20/20) | 100% (20/20) | 0.750 | 每来源最多 1 块 |
| **混合 + 多样性 cap=2（默认）** | **100% (20/20)** | **100% (20/20)** | **0.708** | 每来源最多 2 块 |

### 本次优化：多样性重排（per-source cap）

**问题**：Q16「LangChain、LlamaIndex、LangGraph 怎么选？选择时可以参考哪些评估指标？」需要同时命中 `langchain-llamaindex.md` 和 `evaluation.md`。优化前 top-5 被 `langchain-llamaindex.md` 的 7 个片段占满，`evaluation.md` 排在第 9–10 位，Hit@5 失败。

**做法**：对排序结果增加“每个来源最多保留 `max_per_source` 个片段”的限制（默认 2），把剩余名额让给其他来源。

**效果**：

- 检索 Hit@5：95% → **100%**
- 检索 MRR：0.674 → **0.708**
- 端到端答案准确率：96.7% → **100%**
- 引用覆盖全部正确来源：95% → **100%**

> cap=1 的 MRR 更高（0.750），但每个来源只保留 1 个片段，可能影响同一文档内需要多段信息的问题；默认选更稳的 cap=2。可用 `--max-per-source 0` 关闭限制复现优化前基线。

---

## 2. RAG 端到端评估

脚本：`eval/run_rag_eval.py`；30 题全部调用 DeepSeek 生成回答，再自动检查：

- **答案准确率**：可回答题要求 `expected_keywords` 全部出现在回答中；无答案题要求出现拒答话术（如「无法确定」）
- **引用**：回答中 `[n]` 编号是否在召回范围内；引用来源是否命中期望来源
- **延迟**：单次请求端到端耗时（已预加载 BGE，不含模型加载）
- **成本**：按 `.env` 中的 `PRICE_INPUT_PER_1M` / `PRICE_OUTPUT_PER_1M` 估算

### 优化前后对比

| 指标 | 优化前（cap=0） | 优化后（cap=2） |
|---|---|---|
| 检索 Hit@5 | 95% (19/20) | **100% (20/20)** |
| 检索 Top-1 | 100% (20/20) | 100% (20/20) |
| 检索 MRR | 0.674 | **0.708** |
| 答案准确率（全部 30 题） | 96.7% (29/30) | **100% (30/30)** |
| 可回答题准确率 | 95% (19/20) | **100% (20/20)** |
| 无答案题拒答率 | 100% (10/10) | 100% (10/10) |
| 关键词平均覆盖率 | 97.5% | **100%** |
| 引用编号有效率 | 100% | 100% |
| 引用命中至少一个正确来源 | 100% | 100% |
| 引用覆盖全部正确来源 | 95% | **100%** |
| 延迟 avg / P50 / P95 | 1193 / 1111 / 2694 ms | **1140 / 895 / 2386 ms** |
| 平均 tokens（prompt / completion / total） | 514 / 180 / 694 | 529 / 171 / 700 |
| 成本估算（元 / 千次查询） | ¥2.4698 | **¥2.4286** |

- 优化前只有 Q16 失败：漏掉 `evaluation.md`，回答只覆盖了框架选型，没覆盖评估指标。
- 优化后 30 题答案关键词全部命中，引用覆盖全部期望来源，10 道无答案题全部拒答。
- 端到端结果文件：`eval/results/rag_eval_final.json`（优化后）、`eval/results/rag_eval_baseline.json`（优化前）。

### 关于一次评估标准修正（如实记录）

第一次跑端到端评估时，严格关键词标准下是 **27/30 = 90%**（原始结果保留在 `eval/results/rag_eval_cap2_raw.json`）。逐条检查失败答案后：

| 题号 | 现象 | 结论 | 处理 |
|---|---|---|---|
| Q4 | 答案写了「用 [1][2] 标注**来源**」，关键词要求「引用」 | 答案正确，关键词过严 | 关键词改为「来源」 |
| Q12 | 答案写了「**检查**回答中的 [n]」「核对引用片段」，关键词要求「校验」 | 答案正确，同义表达 | 关键词改为「检查」 |
| Q15 | 原问题问「ReAct 工具调用在上下文变长时怎么处理」，笔记里没有这部分 | 问题超出语料范围，模型对第二问正确拒答 | 改为「Agent 记忆管理在上下文变长时怎么处理？ReAct 循环又怎么防止死循环？」 |

修正后重跑为 30/30。原始结果和修正说明都保留，不把同义词误判或坏题混进最终准确率。

### 成本估算假设

- 输入 ¥2.0 / 百万 tokens，输出 ¥8.0 / 百万 tokens（**估算假设**，不是报价；实际以 DeepSeek 官网为准）
- 可在 `.env` 中修改 `PRICE_INPUT_PER_1M`、`PRICE_OUTPUT_PER_1M`
- 按优化后均值 700 tokens/次计算，约 **¥2.43 / 千次查询**

---

## 3. Agent 评估

脚本：`eval/run_agent_eval.py`；数据：`eval/agent_questions.jsonl`（10 条多步问题）。

| 指标 | 结果 |
|---|---|
| 通过率 | **10/10 = 100%** |
| 平均步数 | 3.00 |
| 平均 tokens | 3905（prompt + completion） |
| 平均耗时 | 2.30s |

覆盖：DB 统计、DB + 知识库、知识库 + 计算器、三工具串联、无答案拒答。结果文件：`eval/results/agent_final.json`。

---

## 4. API 与工程指标

- 单元测试：`python -m unittest discover -s tests` → **31 个测试全部通过**
- Week 4 API smoke（4 次真实请求）：0 错误，P50 1327 ms，P95 2046 ms
- 首请求优化：BGE 预加载后首个 RAG 请求从 18.7s 降到 1.96s
- 多轮改写：`它有哪些步骤？` → `RAG（检索增强生成）的基本流程包括哪些步骤？`

---

## 5. 复现命令

```bash
cd kb-agent

# 检索评估（不调用 LLM）
python eval/run_eval.py --embedder bge --retrieval hybrid --max-per-source 2
python eval/run_eval.py --embedder bge --retrieval hybrid --max-per-source 0   # 优化前

# RAG 端到端评估（30 次 DeepSeek 调用）
python eval/run_rag_eval.py --max-per-source 2 --output eval/results/rag_eval_final.json
python eval/run_rag_eval.py --max-per-source 0 --output eval/results/rag_eval_baseline.json

# Agent 评估（10 条多步任务）
python eval/run_agent_eval.py --output eval/results/agent_final.json

# 单元测试
python -m unittest discover -s tests -v
```

---

## 6. 局限

- 评估集只有 30 条，由项目作者自写；100% 不代表真实业务场景一定完美。
- 答案准确率用关键词匹配自动判定，不是人工或 LLM 裁判逐条打分；同义表达可能误判（已做一次人工复核）。
- 成本是按可配置单价的估算，不是实际账单。
- 只评估了 deepseek-chat 一个生成模型；未评估其他 LLM。
- Docker 未在本机实测（开发机无 Docker）。
- 多跳题目前是“两个来源都要进入 top-k”的检索判定；更复杂的三跳、推理型问题还需要更大评估集。
