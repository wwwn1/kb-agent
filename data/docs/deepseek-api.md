# DeepSeek API 速查

## 模型

DeepSeek 提供 OpenAI 兼容的聊天接口，常用模型包括 deepseek-chat（通用对话）和 deepseek-reasoner（推理）。具体可用模型与上下文长度以官方文档为准。

## 调用方式

使用 OpenAI SDK 时，把 base_url 设为 https://api.deepseek.com，api_key 使用 DeepSeek 控制台创建的密钥。模型名通过 model 参数传入。

## 在 RAG 中的建议

- temperature 设为 0.1–0.3，减少发散。
- 在 system prompt 中要求“只根据资料回答，资料不足时明确说不知道”。
- 给资料编号，要求回答用 [1][2] 标注来源。
- 控制上下文长度，优先放最相关的 3–5 个片段。
- 记录 prompt_tokens 和 completion_tokens，用于成本评估。

## 注意事项

- 不要把 API key 提交到 GitHub，使用 .env 并加入 .gitignore。
- 网络不稳定时加重试和超时。
- 流式输出可以改善体验，但评估时用完整回答。
