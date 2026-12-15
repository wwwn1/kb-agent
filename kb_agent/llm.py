"""DeepSeek 调用：OpenAI 兼容接口。"""

from __future__ import annotations

from typing import Any

from .config import Settings
from .store import SearchResult

SYSTEM_PROMPT = (
    "你是一个严谨的企业知识库助手。"
    "只根据用户提供的资料回答问题；资料不足时，明确回答「根据现有资料无法确定」。"
    "回答中使用 [1][2] 这样的编号标注引用来源，不要编造资料中没有的信息。"
)

REWRITE_PROMPT = (
    "你是一个检索查询改写器。根据对话历史，把用户的最新问题改写成一个不依赖上下文、"
    "适合检索的独立问题。只输出改写后的问题，不要解释。"
    "如果最新问题本身已经完整，原样输出。"
)


def _client(settings: Settings, timeout: float = 60.0):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("缺少 openai 依赖，请运行 pip install -r requirements.txt") from exc
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=timeout)


def build_context(results: list[SearchResult]) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, 1):
        chunk = result.chunk
        blocks.append(f"[{index}] 来源：{chunk.source} > {chunk.heading}\n{chunk.text}")
    return "\n\n".join(blocks)


def answer(
    question: str,
    results: list[SearchResult],
    settings: Settings,
    history: list[dict[str, str]] | None = None,
) -> tuple[str, Any | None]:
    if not settings.api_key:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，请在 .env 中填写")

    client = _client(settings)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": f"资料：\n{build_context(results)}\n\n问题：{question}",
        }
    )
    response = client.chat.completions.create(
        model=settings.model,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )
    content = response.choices[0].message.content or ""
    return content.strip(), getattr(response, "usage", None)


def rewrite_question(
    question: str,
    history: list[dict[str, str]],
    settings: Settings,
) -> str:
    """多轮对话时，把带指代的问题改写为独立检索 query；失败时回退原问题。"""
    if not history or not settings.api_key:
        return question
    try:
        client = _client(settings, timeout=30.0)
        recent = history[-6:]
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}" for item in recent
        )
        response = client.chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"对话历史：\n{history_text}\n\n"
                        f"最新问题：{question}\n\n改写后的独立问题："
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=120,
        )
        rewritten = (response.choices[0].message.content or "").strip()
        return rewritten or question
    except Exception:  # noqa: BLE001 - 改写失败不应阻塞回答
        return question
