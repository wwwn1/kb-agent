# Week 1 基线记录

- **日期**：2026-12-15
- **模型**：deepseek-chat
- **知识库**：10 篇笔记，63 个 chunk
- **top-k**：5
- **问题**：RAG 的基本流程是什么？

## 本次结果

- **回答**：7 个步骤（文档接入 → 切分 → 向量化 → 检索 → 重排 → 生成 → 引用与评估）+ 补充说明；引用 [1][4]，与资料一致。
- **prompt tokens**：598
- **completion tokens**：209
- **端到端延迟**：8.86s
- **检索 top-1**：`rag-basics.md > 基本流程`（score=0.210），命中正确。

## 观察

- **回答质量**：好。步骤完整，引用了正确来源，没有编造。
- **检索噪声**：top-5 中 [2] prompt-engineering、[3] langchain-llamaindex、[5] evaluation 未被引用，分数 0.070–0.090，属于低分噪声。
- **延迟**：8.86s。Week 4 可以加流式输出改善体验；Week 2 减少无关上下文也能降低 prompt tokens。
- **成本基线**：单次问答约 807 tokens（prompt 598 + completion 209）。
- **安全**：DeepSeek key 已从 `.env.example` 移到 `.env`，`.env` 已在 `.gitignore` 中。

## Week 2 对比目标

换成 BGE embedding + FAISS / Chroma 后，用同一问题对比：

| 指标 | Week 1 基线 | Week 2 |
|---|---|---|
| top-1 是否命中 | 是 | 待测 |
| 命中率@5（评估集） | 待建 | 待测 |
| prompt tokens | 598 | 目标下降或持平 |
| 端到端延迟 | 8.86s | 记录变化 |

> 建议把本题加入正式评估集，作为回归用例之一。
