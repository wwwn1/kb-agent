# Week 3 报告：ReAct Agent 循环 + 3 个工具

- **日期**：2026-12-15
- **模型**：deepseek-chat（OpenAI 兼容 function calling）
- **知识库**：10 篇笔记，63 chunks；BGE + TF-IDF 混合检索
- **Agent 配置**：max_steps=6，整体超时 120s，temperature=0.1
- **评估集**：`eval/agent_questions.jsonl`，10 条多步问题

## 实现了什么

### Agent 循环

不依赖 LangChain / LangGraph，手写循环：

1. 把问题 + 工具 schema 发给 DeepSeek；
2. 模型返回 `tool_calls`（可并行多个）；
3. 工程侧执行工具，把结果作为 `tool` 消息回填；
4. 继续下一轮，直到模型不再调用工具并给出最终回答。

### 工具

| 工具 | 说明 | 安全边界 |
|---|---|---|
| `search_knowledge_base` | 复用 Week 2 混合检索，返回片段 + 来源 + 分数 | top_k 限制 1–5 |
| `calculator` | AST 白名单计算数学表达式 | 不执行代码；限制表达式长度、指数大小；拒绝除零 |
| `query_database` | 只读查询 `notes` / `sections` 表 | 只允许 SELECT / WITH；禁止写操作和多语句；5s 查询超时；最多返回 50 行 |

`data/agent.db` 在 Agent 初始化时从 `data/docs` 自动生成（10 篇笔记、63 个章节），文档变化时按指纹自动重建。

### 控制与可观测

- **最大步数**：默认 6；达到上限后追加一次「不带工具的收尾调用」，避免直接失败
- **超时**：整体 120s + OpenAI SDK 单次调用 60s；SQL 查询 5s
- **重复动作检测**：相同 `(工具, 参数)` 不重复执行；连续拦截 2 次后停止并收尾
- **错误回填**：未知工具、非法 JSON、SQL 拒绝、计算错误都作为 Observation 返回给模型
- **Trace**：每步记录 thought / tool_calls / observations / 耗时 / tokens，保存到 `logs/agent_trace_*.json`

## Agent 评估结果

**10/10 通过**（检查：`stop_reason=final`、期望工具均被调用、最终回答包含期望关键词）

| # | 问题摘要 | 步数 | 实际工具 | tokens (prompt+completion) | 耗时 | 结果 |
|---|---|---|---|---|---|---|
| 01 | 笔记数 / 总字数 / 平均字数 | 3 | query_database → calculator | 2793+174 | 2.5s | PASS |
| 02 | 字数最多的笔记及内容 | 3 | query_database → search_knowledge_base | 3657+725 | 11.7s | PASS |
| 03 | DeepSeek temperature 上限计算 | 3 | search_knowledge_base → calculator | 3288+322 | 2.1s | PASS |
| 04 | RAG 流程 + ReAct 步骤合计 | 3 | search_knowledge_base → calculator | 3862+472 | 2.2s | PASS |
| 05 | 字数最多与最少相差 / 占比 | 3 | query_database → calculator | 3117+341 | 1.8s | PASS |
| 06 | 评估集条数 / 无答案题 / 差值 | 3 | search_knowledge_base → query_database → calculator | 3967+624 | 2.7s | PASS |
| 07 | chunk 中间值 / overlap 10% | 3 | search_knowledge_base → calculator | 3396+454 | 2.3s | PASS |
| 08 | 章节数前三篇及总和 | 3 | query_database → calculator | 2926+329 | 2.0s | PASS |
| 09 | 假设章节数 vs sections 行数 | 3 | query_database → calculator | 2995+386 | 2.1s | PASS |
| 10 | DeepSeek CEO（无答案） | 2 | search_knowledge_base | 1925+119 | 1.2s | PASS |

**汇总**：平均 2.90 步、平均 3587 tokens、平均 3.05s。

### 观察

- **工具选择稳定**：10 题都选对了工具；DB 统计走 `query_database`，概念题走 `search_knowledge_base`，算术走 `calculator`。
- **无答案题能拒答**：第 10 题回答“根据现有资料无法确定”，并说明知识库只有 API 文档、没有管理层信息。
- **Q2 偏慢**：11.7s、completion 725 tokens，因为回答很长；后续可以在 prompt 里要求“回答控制在 X 字以内”或降低 `max_tokens`。
- **平均 3 步**：第一步调用工具，第二步计算/补查，第三步总结；符合多步任务预期。
- 每题 prompt tokens 约 1900–4000，主要来自工具说明和上下文；仍可接受。

## Trace 示例

```json
{
  "question": "知识库中章节数最多的前三篇笔记是什么？它们的章节数总和是多少？",
  "stop_reason": "final",
  "steps": [
    {
      "step": 1,
      "thought": "我会查询数据库，找出章节数最多的前三篇笔记。",
      "tool_calls": [{"name": "query_database", "arguments": {"sql": "SELECT title, filename, section_count FROM notes ORDER BY section_count DESC LIMIT 3;"}}],
      "observations": [{"name": "query_database", "is_error": false, "content": "{\"columns\":[\"title\",\"filename\",\"section_count\"],\"rows\":[[\"Agent 记忆管理\",\"agent-memory.md\",8],[\"LangChain / LlamaIndex / LangGraph\",\"langchain-llamaindex.md\",8],[\"Prompt 工程\",\"prompt-engineering.md\",8]]}"}]
    },
    {
      "step": 2,
      "tool_calls": [{"name": "calculator", "arguments": {"expression": "8 + 8 + 8"}}],
      "observations": [{"name": "calculator", "is_error": false, "content": "8 + 8 + 8 = 24"}]
    }
  ],
  "usage": {"prompt_tokens": 2884, "completion_tokens": 271, "total_tokens": 3155, "llm_calls": 3}
}
```

（示例有删减，完整 trace 见 `logs/agent_trace_*.json`）

## 测试

`python -m unittest discover -s tests -v`：**21 个测试全部通过**。

新增覆盖：

- 计算器：四则运算、sqrt、代码注入、除零、超大指数
- SQL：SELECT 正常返回、DELETE/INSERT/PRAGMA/多语句被拒绝
- Tool：未知工具、非法 JSON 参数
- Agent（FakeClient 脚本化，不调用真实 API）：
  - 工具调用 → 最终回答
  - 重复动作拦截 → 收尾
  - 达到最大步数 → 不带工具收尾
  - 超时立即停止
  - 非法工具参数 → 错误 Observation → 模型恢复

## 已知限制与下一步

- 单轮问答，没有多轮记忆；Week 4 在 Web 会话里做 session 记忆。
- SQL 只覆盖 `notes` / `sections`；如果加新表，需要更新工具描述。
- 没有 rerank；检索质量已够用，后续可加。
- Agent 依赖 DeepSeek function calling；换模型需要回归测试。
- Week 4：FastAPI + Streamlit + Docker，把 RAG 和 Agent 都做成可访问的服务。
