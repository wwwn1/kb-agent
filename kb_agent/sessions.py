"""会话记忆：按 session_id 保存最近 N 轮对话，支持 TTL 过期。"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Turn:
    user: str
    assistant: str
    mode: str = "rag"
    sources: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class SessionStore:
    def __init__(
        self,
        max_turns: int = 5,
        ttl_seconds: float = 3600.0,
        max_sessions: int = 200,
    ) -> None:
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max(1, max_sessions)
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _prune_locked(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        expired = [
            session_id
            for session_id, data in self._sessions.items()
            if now - data["updated_at"] > self.ttl_seconds
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)

        if len(self._sessions) > self.max_sessions:
            overflow = len(self._sessions) - self.max_sessions
            ordered = sorted(
                self._sessions.items(), key=lambda item: item[1]["updated_at"]
            )
            for session_id, _ in ordered[:overflow]:
                self._sessions.pop(session_id, None)

    def append(
        self,
        session_id: str,
        user: str,
        assistant: str,
        mode: str = "rag",
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._lock:
            self._prune_locked()
            data = self._sessions.setdefault(
                session_id,
                {
                    "turns": deque(maxlen=self.max_turns),
                    "updated_at": time.time(),
                },
            )
            data["turns"].append(
                Turn(
                    user=user,
                    assistant=assistant,
                    mode=mode,
                    sources=list(sources or []),
                )
            )
            data["updated_at"] = time.time()

    def history(
        self, session_id: str, max_turns: int | None = None
    ) -> list[dict[str, str]]:
        with self._lock:
            self._prune_locked()
            data = self._sessions.get(session_id)
            if not data:
                return []
            turns = list(data["turns"])
            if max_turns is not None:
                turns = turns[-max_turns:]
            messages: list[dict[str, str]] = []
            for turn in turns:
                messages.append({"role": "user", "content": turn.user})
                messages.append({"role": "assistant", "content": turn.assistant})
            return messages

    def get_turns(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_locked()
            data = self._sessions.get(session_id)
            if not data:
                return []
            return [asdict(turn) for turn in data["turns"]]

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def count(self) -> int:
        with self._lock:
            self._prune_locked()
            return len(self._sessions)
