"""Week 4：Streamlit 聊天界面，支持 RAG / Agent 模式、来源展示和多轮会话。"""

from __future__ import annotations

import json
import os
import uuid

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="kb-agent", page_icon="🤖", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mode" not in st.session_state:
    st.session_state.mode = "rag"


def render_metadata(message: dict) -> None:
    sources = message.get("sources") or []
    if sources:
        with st.expander(f"参考来源（{len(sources)}）"):
            for source in sources:
                score = float(source.get("score", 0.0))
                st.markdown(
                    f"**[{source.get('index', '-')}] {source.get('source', '')} "
                    f"> {source.get('heading', '')}** · score `{score:.3f}`"
                )
                if source.get("text"):
                    st.caption(str(source["text"])[:300])

    steps = message.get("steps") or []
    if steps:
        with st.expander(f"执行轨迹（{len(steps)} 步）"):
            for step in steps:
                st.markdown(
                    f"**Step {step.get('step')}** · LLM "
                    f"{float(step.get('elapsed_ms', 0)):.0f} ms · tokens "
                    f"{step.get('prompt_tokens', 0)}+{step.get('completion_tokens', 0)}"
                )
                if step.get("thought"):
                    st.write("Thought:", step["thought"])
                tool_calls = step.get("tool_calls") or []
                observations = step.get("observations") or []
                for index, call in enumerate(tool_calls):
                    arguments = json.dumps(
                        call.get("arguments", {}), ensure_ascii=False
                    )
                    st.code(f"{call.get('name')}({arguments})", language="text")
                    if index < len(observations):
                        observation = observations[index]
                        flag = "错误" if observation.get("is_error") else "OK"
                        st.caption(
                            f"Observation [{flag}, "
                            f"{float(observation.get('elapsed_ms', 0)):.0f} ms]: "
                            f"{str(observation.get('content', ''))[:300]}"
                        )


st.title("kb-agent · RAG / Agent 知识库助手")
st.caption("本地 10 篇笔记 · BGE + TF-IDF 混合检索 · DeepSeek 生成 · 手写 ReAct Agent")

# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("设置")

    mode_label = st.radio(
        "模式",
        ["RAG 问答", "Agent 多步"],
        index=0 if st.session_state.mode == "rag" else 1,
        help="RAG：单轮检索问答；Agent：可多步调用知识库 / 计算器 / SQL 工具",
    )
    st.session_state.mode = "rag" if mode_label == "RAG 问答" else "agent"

    st.caption(f"session: `{st.session_state.session_id}`")

    try:
        health = httpx.get(f"{API_BASE_URL}/health", timeout=5.0).json()
        st.success(
            f"API 正常 · {health.get('docs')} 篇 / {health.get('chunks')} 块"
        )
        st.caption(
            f"{health.get('embedder')} · {health.get('retrieval')} · "
            f"{health.get('index')} · {health.get('model')}"
        )
    except Exception as exc:  # noqa: BLE001
        health = None
        st.error(f"API 未连接：{exc}")

    try:
        stats = httpx.get(f"{API_BASE_URL}/stats", timeout=5.0).json()
        st.caption(
            f"请求 {stats.get('total_requests', 0)} · 错误率 "
            f"{float(stats.get('error_rate', 0.0)):.1%} · P95 "
            f"{float(stats.get('p95_ms', 0.0)):.0f} ms"
        )
    except Exception:  # noqa: BLE001
        pass

    st.divider()

    if st.button("清空会话"):
        try:
            httpx.delete(
                f"{API_BASE_URL}/sessions/{st.session_state.session_id}", timeout=5.0
            )
        except Exception:  # noqa: BLE001
            pass
        st.session_state.messages = []
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.rerun()

    st.caption("会话记忆：服务端保留最近 5 轮，用于多轮指代与改写。")

# ---------------------------------------------------------------------------
# 历史消息
# ---------------------------------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_metadata(message)

# ---------------------------------------------------------------------------
# 输入
# ---------------------------------------------------------------------------

prompt = st.chat_input("输入问题，例如：知识库一共有多少篇笔记？")

if prompt and prompt.strip():
    question = prompt.strip()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("思考中……Agent 模式可能多步调用工具"):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/chat",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                        "mode": st.session_state.mode,
                    },
                    timeout=180.0,
                )
                response.raise_for_status()
                data = response.json()
                answer = data.get("answer", "")
                st.markdown(answer)

                message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": data.get("sources", []),
                    "steps": data.get("steps", []),
                }
                render_metadata(message)

                usage = data.get("usage") or {}
                st.caption(
                    f"耗时 {float(data.get('elapsed_ms', 0)):.0f} ms · tokens "
                    f"{usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
                    f" · mode={data.get('mode', st.session_state.mode)}"
                )
                st.session_state.messages.append(message)
            except Exception as exc:  # noqa: BLE001
                st.error(f"请求失败：{exc}")
