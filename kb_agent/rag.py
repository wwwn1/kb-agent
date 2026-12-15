"""RAG 流水线：加载 → 切分 → 向量化（带磁盘缓存）→ 检索 → 生成。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import llm
from .chunker import Chunk, chunk_document, embedding_text
from .config import ROOT, Settings
from .embedder import TfidfEmbedder, create_embedder
from .loader import Document, load_documents
from .store import SearchResult, VectorStore

DEFAULT_INDEX_DIR = ROOT / "data" / "index"
CACHE_VERSION = 2


class RagPipeline:
    def __init__(
        self,
        docs_dir: Path,
        top_k: int = 5,
        max_chars: int = 500,
        overlap: int = 80,
        embedder_name: str = "bge",
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
        use_cache: bool = True,
        index_dir: Path | None = None,
        use_index: bool = True,
        retrieval_mode: str = "hybrid",
        dense_weight: float = 0.6,
        max_per_source: int = 2,
    ) -> None:
        if retrieval_mode not in {"hybrid", "dense"}:
            raise ValueError(f"未知 retrieval_mode：{retrieval_mode}（可选 hybrid / dense）")
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError(f"dense_weight 必须在 0~1 之间：{dense_weight}")
        if max_per_source < 0:
            raise ValueError("max_per_source 不能为负数")

        self.retrieval_mode = retrieval_mode
        self.dense_weight = dense_weight
        self.max_per_source = max_per_source
        self.docs_dir = Path(docs_dir)
        self.documents: list[Document] = load_documents(self.docs_dir)
        if not self.documents:
            raise RuntimeError(f"文档目录为空：{self.docs_dir}")

        self.chunks: list[Chunk] = [
            chunk
            for document in self.documents
            for chunk in chunk_document(
                document, max_chars=max_chars, overlap=overlap
            )
        ]
        if not self.chunks:
            raise RuntimeError("文档切分后为空")

        self.top_k = top_k
        self.last_retrieval_question: str | None = None
        self.embedder_name = embedder_name
        self.embedding_model = embedding_model
        self.device = device
        self.use_cache = use_cache
        self.index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        self.cache_hit = False

        self.embedder = create_embedder(
            embedder_name, model_name=embedding_model, device=device
        )
        # TF-IDF 需要拟合文档集；BGE 是预训练模型，fit 为空操作
        self.embedder.fit([document.text for document in self.documents])

        cache_key = self._cache_key(max_chars, overlap)
        cached = self._load_cache(cache_key) if use_cache else None
        if cached is not None:
            self.chunks, vectors = cached
            self.cache_hit = True
        else:
            inputs = [embedding_text(chunk) for chunk in self.chunks]
            vectors = self.embedder.embed_documents(inputs)
            if use_cache:
                self._save_cache(cache_key, vectors)

        self.store = VectorStore(self.chunks, vectors, use_index=use_index)

        # 混合检索：BGE 语义分 + TF-IDF 词面分；TF-IDF embedder 本身不再混一次
        self._id_to_index = {chunk.id: index for index, chunk in enumerate(self.chunks)}
        self.lexical_embedder: TfidfEmbedder | None = None
        self.lexical_vectors: np.ndarray | None = None
        if retrieval_mode == "hybrid" and self.embedder_name != "tfidf":
            self.lexical_embedder = TfidfEmbedder().fit(
                [document.text for document in self.documents]
            )
            self.lexical_vectors = self.lexical_embedder.embed_documents(
                [embedding_text(chunk) for chunk in self.chunks]
            )

    @property
    def retrieval_label(self) -> str:
        if self.lexical_embedder is None:
            return "dense"
        return f"hybrid(dense={self.dense_weight:.1f})"

    # ------------------------------------------------------------------
    # 向量缓存
    # ------------------------------------------------------------------

    def _cache_key(self, max_chars: int, overlap: int) -> str:
        payload = {
            "cache_version": CACHE_VERSION,
            "embedder": self.embedder_name,
            "model": getattr(self.embedder, "model_name", ""),
            "max_chars": max_chars,
            "overlap": overlap,
            "docs": [
                [
                    document.source,
                    hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
                ]
                for document in self.documents
            ],
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _cache_dir(self, cache_key: str) -> Path:
        return self.index_dir / f"{self.embedder_name}-{cache_key[:12]}"

    def _load_cache(self, cache_key: str):
        cache_dir = self._cache_dir(cache_key)
        meta_path = cache_dir / "meta.json"
        chunks_path = cache_dir / "chunks.json"
        vectors_path = cache_dir / "vectors.npy"
        if not (meta_path.exists() and chunks_path.exists() and vectors_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("cache_key") != cache_key:
                return None
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = [Chunk(**item) for item in raw_chunks]
            vectors = np.load(vectors_path)
            if len(chunks) != len(vectors):
                return None
            return chunks, vectors
        except Exception:
            return None

    def _save_cache(self, cache_key: str, vectors: np.ndarray) -> None:
        cache_dir = self._cache_dir(cache_key)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_dir / "vectors.npy", np.asarray(vectors, dtype=np.float32))
            (cache_dir / "chunks.json").write_text(
                json.dumps(
                    [asdict(chunk) for chunk in self.chunks],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            meta = {
                "cache_key": cache_key,
                "embedder": self.embedder_name,
                "model": getattr(self.embedder, "model_name", ""),
                "chunk_count": len(self.chunks),
                "dimension": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            (cache_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            # 缓存写入失败不影响主流程
            pass

    def preload(self) -> None:
        """把 embedding 模型加载到内存，避免首个请求承担模型加载延迟。"""
        if self.embedder_name == "bge":
            _ = self.embedder.model

    # ------------------------------------------------------------------
    # 检索与问答
    # ------------------------------------------------------------------

    def _select_diverse(
        self, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]:
        """同一来源最多保留 max_per_source 个片段，避免 top-k 被单篇文档占满。"""
        if self.max_per_source <= 0:
            return results[:top_k]
        selected: list[SearchResult] = []
        counts: dict[str, int] = {}
        for result in results:
            source = result.chunk.source
            if counts.get(source, 0) >= self.max_per_source:
                continue
            selected.append(result)
            counts[source] = counts.get(source, 0) + 1
            if len(selected) >= top_k:
                break
        return selected

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        k = top_k or self.top_k

        if self.lexical_embedder is None or self.lexical_vectors is None:
            query_vector = self.embedder.embed_query(question)
            candidate_k = min(max(k * 4, 20), len(self.chunks))
            results = self.store.search(query_vector, candidate_k)
            return self._select_diverse(results, k)

        # 混合检索：分别取 dense / sparse 候选，按加权分数融合
        dense_query = self.embedder.embed_query(question)
        sparse_query = self.lexical_embedder.embed_query(question)
        candidate_k = min(max(k * 4, 20), len(self.chunks))

        dense_results = self.store.search(dense_query, candidate_k)
        dense_ids = [self._id_to_index[result.chunk.id] for result in dense_results]

        sparse_scores = self.lexical_vectors @ sparse_query
        sparse_ids = [
            int(index)
            for index in np.argsort(-sparse_scores)[:candidate_k]
            if sparse_scores[index] > 0
        ]
        candidate_ids = list(dict.fromkeys(dense_ids + sparse_ids))
        if not candidate_ids:
            return []

        dense_scores = self.store.vectors @ dense_query
        results: list[SearchResult] = []
        for index in candidate_ids:
            dense_score = float(max(dense_scores[index], 0.0))
            sparse_score = float(max(sparse_scores[index], 0.0))
            score = (
                self.dense_weight * dense_score
                + (1.0 - self.dense_weight) * sparse_score
            )
            if score > 0:
                results.append(SearchResult(self.chunks[index], score))

        results.sort(key=lambda item: item.score, reverse=True)
        return self._select_diverse(results, k)

    def ask(
        self,
        question: str,
        settings: Settings,
        top_k: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[SearchResult], object | None, float]:
        retrieval_question = question
        if history:
            retrieval_question = llm.rewrite_question(question, history, settings)
        self.last_retrieval_question = retrieval_question

        results = self.retrieve(retrieval_question, top_k)
        if not results:
            return "根据现有资料无法确定。", [], None, 0.0

        started = time.perf_counter()
        answer, usage = llm.answer(question, results, settings, history=history)
        elapsed = time.perf_counter() - started
        return answer, results, usage, elapsed
