# Embedding 与向量库

## 什么是 embedding

Embedding 是把文本映射成高维稠密向量的过程。语义相近的文本，在向量空间中的距离更近。RAG 里的检索，本质上就是比较“问题向量”和“文档块向量”的相似度。

## 相似度度量

- 余弦相似度：看向量方向，最常用；对向量长度不敏感。
- 点积：计算快；如果向量已归一化，点积等价于余弦相似度。
- 欧氏距离：看绝对距离；对长度敏感，通常不如余弦常用。

## 常见 embedding 模型

- BGE 系列：中文场景常用 bge-small-zh-v1.5、bge-base-zh、bge-m3；bge-m3 支持多语言和较长文本。
- OpenAI：text-embedding-3-small、text-embedding-3-large。
- 国内其他厂商：通义、智谱等也提供 embedding 接口，按官方文档接入。
- 选型原则：中文短文本优先 BGE 中文模型；多语言或长文档考虑 bge-m3；不想本地部署就用 API。

注意：部分模型要求查询侧加检索指令，具体以模型卡说明为准；文档侧和查询侧必须用同一个模型、同一维度、同一种归一化方式。

## 向量库与索引

- FAISS：Facebook 开源的向量检索库，适合本地和小规模数据；Flat 精确但慢，IVF 先分桶，HNSW 用图结构加速。
- Chroma：轻量级向量数据库，自带持久化和 metadata 过滤，适合快速做原型。
- Milvus / Qdrant：更完整的向量数据库，适合数据量较大或需要服务化的场景。
- pgvector：PostgreSQL 扩展，适合已经在用 Postgres 的项目。

小规模知识库（几千到几万 chunk）用 FAISS Flat 或 HNSW 就够；需要按来源过滤时，选支持 metadata 的 Chroma 或 pgvector。

## 在 RAG 中的位置

1. 索引阶段：文档块 → embedding → 写入向量库，同时保存 source、heading、页码等 metadata。
2. 查询阶段：问题 → 同一个 embedding 模型 → 向量 → top-k 相似块 → 交给 LLM。
3. 可选重排：先召回较多候选，再用 rerank 模型精排。

## 常见坑

- 查询和文档用了不同的 embedding 模型，分数没有意义。
- 忘记归一化，导致点积和余弦结果不一致。
- 更换 embedding 模型后没有重建索引。
- 没有缓存，重复计算同一段文本的向量。
- 只看 top-k，不设相似度阈值，导致无关片段也进入上下文。

## 评估

- 命中率@k：正确来源是否出现在前 k 条。
- MRR：正确来源排名的倒数均值。
- 检索延迟：向量化 + 搜索的耗时。
