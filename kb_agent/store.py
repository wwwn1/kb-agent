"""向量检索：usearch HNSW 索引，失败时退回 NumPy 精确检索。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunker import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        use_index: bool = True,
    ) -> None:
        self.chunks = list(chunks)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError("vectors 必须是二维数组")
        if len(self.chunks) != self.vectors.shape[0]:
            raise ValueError(
                f"chunk 数量与向量数量不一致：{len(self.chunks)} vs {self.vectors.shape[0]}"
            )

        self._index = None
        self._backend = "numpy"
        if use_index and len(self.chunks) > 0:
            try:
                from usearch.index import Index

                index = Index(
                    ndim=int(self.vectors.shape[1]),
                    metric="cos",
                    connectivity=16,
                    expansion_add=128,
                    expansion_search=64,
                )
                keys = np.arange(len(self.chunks), dtype=np.int64)
                index.add(keys, self.vectors)
                self._index = index
                self._backend = "usearch"
            except Exception:
                # 没装 usearch 或当前平台不支持时，退回 NumPy 精确检索
                self._index = None
                self._backend = "numpy"

    @property
    def backend(self) -> str:
        return self._backend

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self.vectors.size == 0 or self.vectors.shape[1] != query.shape[0]:
            raise ValueError(
                f"查询向量维度不匹配：{query.shape[0]} vs "
                f"{self.vectors.shape[1] if self.vectors.ndim == 2 else '?'}"
            )

        keys: list[int]
        if self._index is not None:
            try:
                matches = self._index.search(query, min(top_k, len(self.chunks)))
                keys = [int(key) for key in matches.keys]
            except Exception:
                self._index = None
                self._backend = "numpy"
                scores = self.vectors @ query
                keys = np.argsort(-scores)[:top_k].tolist()
        else:
            scores = self.vectors @ query
            keys = np.argsort(-scores)[:top_k].tolist()

        results: list[SearchResult] = []
        for key in keys:
            if 0 <= key < len(self.chunks):
                score = float(np.dot(self.vectors[key], query))
                if score > 0:
                    results.append(SearchResult(self.chunks[key], score))

        # 以重新计算的余弦相似度为准，避免不同后端的距离定义差异
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]
