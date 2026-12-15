"""Week 3：手写 ReAct 风格 Agent 循环（不依赖 LangChain / LangGraph）。

流程：问题 → LLM 决定调用工具 → 执行工具 → Observation 回填 → 多步循环 → 最终回答。
内置：最大步数、整体超时、LLM 调用超时、重复动作检测、完整 trace。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .config import Settings
from .rag import RagPipeline
from .tools import Toolkit

SYSTEM_PROMPT = """你是一个可以使用工具的 AI 助手，知识库是一组关于 RAG / Agent 开发的本地笔记。

可用工具：
- search_knowledge_base：检索知识库，获取概念、步骤、方法、注意事项等文本资料。
- calculator：计算数学表达式。
- query_database：对 notes / sections 表执行只读 SQL 查询，获取笔记字数、章节数等结构化统计。

工作规则：
1. 先判断问题需要哪些信息：需要概念或说明就检索知识库，需要统计就查询数据库，需要数值计算就调用计算器。
2. 可以分多步：先拿到工具结果，再决定下一步。不要凭空猜测工具结果。
3. 工具结果不足以回答时，明确说「根据现有资料无法确定」，不要编造。
4. 最终回答要说明依据：知识库内容注明来源文件或章节，数据库结果说明来自 notes / sections 表。
5. 不要重复调用完全相同的工具和参数。
6. 最终回答使用中文，简洁、结构清晰。"""


@dataclass
class AgentStep:
    step: int
    thought: str
    tool_calls: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    elapsed_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    stop_reason: str = "final"
    elapsed_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)


class ReActAgent:
    def __init__(
        self,
        pipeline: RagPipeline,
        settings: Settings,
        db_path=None,
        max_steps: int = 6,
        timeout_seconds: float = 120.0,
        max_tokens: int = 800,
        temperature: float = 0.1,
        llm_timeout: float = 60.0,
        client: Any | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps 必须 >= 1")
        self.pipeline = pipeline
        self.settings = settings
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.llm_timeout = llm_timeout
        self.toolkit = Toolkit(pipeline, db_path=db_path)
        self.client = client or self._build_client()

    def _build_client(self):
        if not self.settings.api_key:
            raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在 .env 中填写")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "缺少 openai 依赖，请运行 pip install -r requirements.txt"
            ) from exc
        return OpenAI(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            timeout=self.llm_timeout,
            max_retries=1,
        )

    @staticmethod
    def _accumulate_usage(
        totals: dict[str, int], response: Any
    ) -> tuple[int, int]:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = (
            int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        )
        totals["prompt_tokens"] += prompt_tokens
        totals["completion_tokens"] += completion_tokens
        totals["total_tokens"] += prompt_tokens + completion_tokens
        totals["llm_calls"] += 1
        return prompt_tokens, completion_tokens

    def run(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResult:
        started = time.monotonic()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *(history or []),
            {"role": "user", "content": question},
        ]

        usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "llm_calls": 0,
        }
        steps: list[AgentStep] = []
        seen_actions: set[tuple[str, str]] = set()
        duplicate_count = 0
        stop_reason = "max_steps"
        answer = ""
        finalized = False

        for step_index in range(1, self.max_steps + 1):
            if time.monotonic() - started > self.timeout_seconds:
                stop_reason = "timeout"
                break

            llm_started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    tools=self.toolkit.schemas(),
                    tool_choice="auto",
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 - 网络/API 错误转成可读结果
                stop_reason = "llm_error"
                answer = f"模型调用失败：{exc}"
                break
            llm_elapsed_ms = (time.perf_counter() - llm_started) * 1000

            prompt_tokens, completion_tokens = self._accumulate_usage(
                usage_totals, response
            )
            message = response.choices[0].message
            thought = (message.content or "").strip()
            tool_calls = list(message.tool_calls or [])

            if not tool_calls:
                answer = thought or "（模型没有返回内容）"
                stop_reason = "final"
                steps.append(
                    AgentStep(
                        step=step_index,
                        thought=thought,
                        tool_calls=[],
                        observations=[],
                        elapsed_ms=round(llm_elapsed_ms, 2),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )
                messages.append({"role": "assistant", "content": answer})
                break

            assistant_tool_calls: list[dict[str, Any]] = []
            for call_index, call in enumerate(tool_calls, 1):
                call_id = getattr(call, "id", None) or f"call_{step_index}_{call_index}"
                function = call.function
                assistant_tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": function.name or "",
                            "arguments": function.arguments or "{}",
                        },
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": assistant_tool_calls,
                }
            )

            step_tool_calls: list[dict[str, Any]] = []
            observations: list[dict[str, Any]] = []
            duplicate_detected = False

            for call_info in assistant_tool_calls:
                call_id = call_info["id"]
                name = call_info["function"]["name"]
                raw_arguments = call_info["function"]["arguments"]

                parsed: dict[str, Any] | None = None
                parse_error = ""
                try:
                    candidate = json.loads(raw_arguments) if raw_arguments.strip() else {}
                    if not isinstance(candidate, dict):
                        raise ValueError("参数必须是 JSON 对象")
                    parsed = candidate
                except Exception as exc:  # noqa: BLE001
                    parse_error = str(exc)

                step_tool_calls.append(
                    {
                        "id": call_id,
                        "name": name,
                        "arguments": parsed if parsed is not None else {"_raw": raw_arguments},
                    }
                )

                action_key = (
                    name,
                    json.dumps(parsed, sort_keys=True, ensure_ascii=False)
                    if parsed is not None
                    else raw_arguments,
                )

                if action_key in seen_actions:
                    duplicate_detected = True
                    duplicate_count += 1
                    observation = (
                        "检测到重复调用：相同工具和参数已经执行过，请勿重复调用。"
                        "请基于已有信息回答；如果信息不足，请说明缺少什么。"
                    )
                    is_error = True
                    tool_elapsed_ms = 0.0
                else:
                    seen_actions.add(action_key)
                    if parsed is None:
                        observation = f"错误：工具参数不是合法 JSON 对象（{parse_error}）"
                        is_error = True
                        tool_elapsed_ms = 0.0
                    else:
                        tool_started = time.perf_counter()
                        observation, is_error = self.toolkit.execute(name, parsed)
                        tool_elapsed_ms = (time.perf_counter() - tool_started) * 1000

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": observation,
                    }
                )
                observations.append(
                    {
                        "tool_call_id": call_id,
                        "name": name,
                        "content": observation,
                        "is_error": is_error,
                        "elapsed_ms": round(tool_elapsed_ms, 2),
                    }
                )

            steps.append(
                AgentStep(
                    step=step_index,
                    thought=thought,
                    tool_calls=step_tool_calls,
                    observations=observations,
                    elapsed_ms=round(llm_elapsed_ms, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            )

            if duplicate_detected and duplicate_count >= 2:
                stop_reason = "duplicate"
                break

        if not answer:
            if stop_reason in {"max_steps", "duplicate"}:
                # 达到上限后，再给模型一次不带工具的机会，基于已有信息收尾
                try:
                    final_response = self.client.chat.completions.create(
                        model=self.settings.model,
                        messages=[
                            *messages,
                            {
                                "role": "user",
                                "content": (
                                    "请不要再调用工具。基于以上已经获得的信息给出最终回答；"
                                    "如果信息不足，请明确说明无法确定。"
                                ),
                            },
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                    self._accumulate_usage(usage_totals, final_response)
                    answer = (
                        final_response.choices[0].message.content or ""
                    ).strip() or "未能生成最终回答。"
                    finalized = True
                except Exception as exc:  # noqa: BLE001
                    answer = f"未能生成最终回答：{exc}"
            elif stop_reason == "timeout":
                answer = "已达到超时限制，未能生成最终回答。"
            else:
                answer = "未能生成最终回答。"

        elapsed_ms = round((time.monotonic() - started) * 1000, 2)
        trace = {
            "trace_id": uuid.uuid4().hex[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "model": self.settings.model,
            "max_steps": self.max_steps,
            "timeout_seconds": self.timeout_seconds,
            "embedder": getattr(self.pipeline, "embedder_name", ""),
            "retrieval": getattr(self.pipeline, "retrieval_label", ""),
            "stop_reason": stop_reason,
            "finalized": finalized,
            "answer": answer,
            "steps": [asdict(step) for step in steps],
            "usage": usage_totals,
            "elapsed_ms": elapsed_ms,
        }
        return AgentResult(
            answer=answer,
            steps=steps,
            stop_reason=stop_reason,
            elapsed_ms=elapsed_ms,
            usage=usage_totals,
            trace=trace,
        )


def save_trace(result: AgentResult, path) -> None:
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result.trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )
