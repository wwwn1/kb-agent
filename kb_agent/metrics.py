"""请求指标：总请求数、错误率、P50 / P95 延迟（内存版）。"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any


class Metrics:
    def __init__(self, max_samples: int = 1000) -> None:
        self.max_samples = max_samples
        self._latencies: deque[float] = deque(maxlen=max_samples)
        self._total = 0
        self._errors = 0
        self._by_mode: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._started_at = time.time()

    def record(self, latency_ms: float, mode: str, error: bool = False) -> None:
        with self._lock:
            self._total += 1
            if error:
                self._errors += 1
            self._latencies.append(float(latency_ms))
            entry = self._by_mode.setdefault(
                mode,
                {
                    "total": 0,
                    "errors": 0,
                    "latencies": deque(maxlen=self.max_samples),
                },
            )
            entry["total"] += 1
            if error:
                entry["errors"] += 1
            entry["latencies"].append(float(latency_ms))

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = max(
            0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1)
        )
        return ordered[index]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            latencies = list(self._latencies)
            total = self._total
            errors = self._errors
            by_mode: dict[str, Any] = {}
            for mode, entry in self._by_mode.items():
                values = list(entry["latencies"])
                by_mode[mode] = {
                    "total": entry["total"],
                    "errors": entry["errors"],
                    "error_rate": (
                        entry["errors"] / entry["total"] if entry["total"] else 0.0
                    ),
                    "p50_ms": round(self._percentile(values, 0.50), 2),
                    "p95_ms": round(self._percentile(values, 0.95), 2),
                }
            return {
                "total_requests": total,
                "errors": errors,
                "error_rate": errors / total if total else 0.0,
                "p50_ms": round(self._percentile(latencies, 0.50), 2),
                "p95_ms": round(self._percentile(latencies, 0.95), 2),
                "by_mode": by_mode,
                "uptime_seconds": round(time.time() - self._started_at, 1),
            }
