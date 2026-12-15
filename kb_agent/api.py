"""Week 4：FastAPI 服务，把 RAG 和 Agent 暴露成 HTTP 接口。

启动：
    uvicorn kb_agent.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .agent import ReActAgent
from .config import get_settings
from .metrics import Metrics
from .rag import RagPipeline
from .sessions import SessionStore

SOURCE_LINE_RE = re.compile(
    r"^\[(\d+)\]\s+(.+?)\s+>\s+(.+?)\s+\(score=([0-9.]+)\)\s*$", re.M
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None
    mode: Literal["rag", "agent"] = "rag"
    top_k: int | None = Field(default=None, ge=1, le=10)


def _usage_to_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _rag_sources(results: list[Any]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for index, result in enumerate(results, 1):
        chunk = result.chunk
        sources.append(
            {
                "index": index,
                "source": chunk.source,
                "heading": chunk.heading,
                "score": round(float(result.score), 4),
                "text": chunk.text,
            }
        )
    return sources


def _extract_agent_sources(steps: list[Any]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for step in steps:
        for observation in step.observations:
            if observation.get("name") != "search_knowledge_base":
                continue
            if observation.get("is_error"):
                continue
            for match in SOURCE_LINE_RE.finditer(observation.get("content", "")):
                key = (match.group(2), match.group(3))
                if key in seen:
                    continue
                seen.add(key)
                sources.append(
                    {
                        "index": len(sources) + 1,
                        "source": match.group(2),
                        "heading": match.group(3),
                        "score": float(match.group(4)),
                        "text": "",
                    }
                )
    return sources


def create_app(
    pipeline: Any | None = None,
    agent: Any | None = None,
    settings: Any | None = None,
    sessions: SessionStore | None = None,
    metrics: Metrics | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "pipeline"):
            settings_obj = get_settings()
            pipeline_obj = RagPipeline(
                settings_obj.docs_dir,
                top_k=settings_obj.top_k,
                embedder_name=settings_obj.embedder,
                embedding_model=settings_obj.embedding_model,
                device=settings_obj.embedding_device,
                retrieval_mode=settings_obj.retrieval,
                dense_weight=settings_obj.dense_weight,
                max_per_source=settings_obj.max_per_source,
            )
            # 启动时预加载 BGE，首个请求不再承担模型加载延迟
            pipeline_obj.preload()
            agent_obj = ReActAgent(pipeline_obj, settings_obj)
            app.state.settings = settings_obj
            app.state.pipeline = pipeline_obj
            app.state.agent = agent_obj
            app.state.sessions = SessionStore()
            app.state.metrics = Metrics()
        yield

    app = FastAPI(title="kb-agent API", version="0.4.0", lifespan=lifespan)
    register_routes(app)

    if pipeline is not None:
        app.state.settings = settings or get_settings()
        app.state.pipeline = pipeline
        app.state.agent = agent
        app.state.sessions = sessions or SessionStore()
        app.state.metrics = metrics or Metrics()
    return app


def register_routes(app: FastAPI) -> None:
    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "name": "kb-agent",
            "version": "0.4.0",
            "endpoints": ["/health", "/stats", "/chat", "/agent", "/sessions/{id}", "/docs"],
        }

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        state = request.app.state
        pipeline = state.pipeline
        embedder = getattr(pipeline, "embedder", None)
        return {
            "status": "ok",
            "docs": len(pipeline.documents),
            "chunks": len(pipeline.chunks),
            "embedder": getattr(pipeline, "embedder_name", ""),
            "embedding_model": getattr(embedder, "model_name", ""),
            "retrieval": getattr(pipeline, "retrieval_label", ""),
            "index": getattr(getattr(pipeline, "store", None), "backend", ""),
            "model": getattr(state.settings, "model", ""),
            "sessions": state.sessions.count(),
        }

    @app.get("/stats")
    def stats(request: Request) -> dict[str, Any]:
        return request.app.state.metrics.summary()

    @app.post("/chat")
    def chat(request: Request, payload: ChatRequest) -> dict[str, Any]:
        state = request.app.state
        settings = state.settings
        sessions: SessionStore = state.sessions
        metrics: Metrics = state.metrics

        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question 不能为空")

        session_id = payload.session_id or uuid.uuid4().hex[:12]
        history = sessions.history(session_id)
        started = time.perf_counter()
        mode = payload.mode

        try:
            if mode == "agent":
                result = state.agent.run(question, history=history)
                if result.stop_reason == "llm_error":
                    raise HTTPException(status_code=502, detail=result.answer)
                answer = result.answer
                steps = [asdict(step) for step in result.steps]
                sources = _extract_agent_sources(result.steps)
                usage = result.usage
                response: dict[str, Any] = {
                    "answer": answer,
                    "session_id": session_id,
                    "mode": "agent",
                    "sources": sources,
                    "steps": steps,
                    "usage": usage,
                    "stop_reason": result.stop_reason,
                }
            else:
                answer, results, usage, _ = state.pipeline.ask(
                    question,
                    settings,
                    top_k=payload.top_k,
                    history=history,
                )
                response = {
                    "answer": answer,
                    "session_id": session_id,
                    "mode": "rag",
                    "sources": _rag_sources(results),
                    "steps": [],
                    "usage": _usage_to_dict(usage),
                    "stop_reason": "final",
                    "retrieval_question": getattr(
                        state.pipeline, "last_retrieval_question", None
                    )
                    or question,
                }

            total_ms = round((time.perf_counter() - started) * 1000, 2)
            response["elapsed_ms"] = total_ms
            metrics.record(total_ms, mode, error=False)
            sessions.append(
                session_id,
                question,
                response["answer"],
                mode=mode,
                sources=response["sources"],
            )
            return response
        except HTTPException:
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics.record(total_ms, mode, error=True)
            raise
        except Exception as exc:  # noqa: BLE001
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics.record(total_ms, mode, error=True)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/agent")
    def agent_chat(request: Request, payload: ChatRequest) -> dict[str, Any]:
        payload.mode = "agent"
        return chat(request, payload)

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str, request: Request) -> dict[str, Any]:
        turns = request.app.state.sessions.get_turns(session_id)
        return {"session_id": session_id, "count": len(turns), "turns": turns}

    @app.delete("/sessions/{session_id}")
    def clear_session(session_id: str, request: Request) -> dict[str, Any]:
        cleared = request.app.state.sessions.clear(session_id)
        return {"session_id": session_id, "cleared": cleared}

    @app.get("/sessions/{session_id}/history")
    def session_history(session_id: str, request: Request) -> dict[str, Any]:
        messages = request.app.state.sessions.history(session_id)
        return {"session_id": session_id, "messages": messages}


app = create_app()
