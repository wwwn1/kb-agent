"""Embedding 实现：TF-IDF（Week 1 基线）与 BGE（Week 2 默认）。"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .config import load_dotenv

ENGLISH_TOKEN_RE = re.compile(r"[a-z0-9_]+")
CJK_CHAR_RE = re.compile(r"[一-鿿]")

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with",
}

CJK_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "为", "对", "从",
    "到", "中", "上", "下", "什", "么", "怎", "样", "如", "何", "哪", "些",
    "吗", "呢", "吧", "啊", "这", "那", "个", "我", "你", "他", "她", "它",
    "们", "请", "问", "会", "能", "要", "就", "都", "而", "被", "把",
}


def tokenize(text: str) -> list[str]:
    """英文按词，中文按单字 + 相邻双字；过滤高频停用词，降低噪声。"""
    lowered = text.lower()
    tokens = [
        token
        for token in ENGLISH_TOKEN_RE.findall(lowered)
        if token not in ENGLISH_STOPWORDS
    ]
    cjk = [char for char in CJK_CHAR_RE.findall(lowered) if char not in CJK_STOPWORDS]
    tokens.extend(cjk)
    tokens.extend(a + b for a, b in zip(cjk, cjk[1:]))
    return tokens


class TfidfEmbedder:
    """Week 1 的轻量基线：词面匹配，不依赖第三方模型。"""

    name = "tfidf"
    model_name = "tfidf"

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.vocabulary: dict[str, int] = {}
        self.dimension = 0

    def fit(self, documents: list[str]) -> "TfidfEmbedder":
        document_count = len(documents)
        document_frequency: Counter[str] = Counter()
        for text in documents:
            for token in set(tokenize(text)):
                document_frequency[token] += 1

        self.idf = {
            token: math.log((1 + document_count) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }
        self.vocabulary = {
            token: index for index, token in enumerate(sorted(self.idf))
        }
        self.dimension = len(self.vocabulary)
        return self

    def _encode(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        counts = Counter(tokenize(text))
        for token, count in counts.items():
            index = self.vocabulary.get(token)
            if index is None:
                continue
            vector[index] = (1 + math.log(count)) * self.idf[token]

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)


class BgeEmbedder:
    """Week 2 默认：BGE 中文 embedding，本地推理，免费。"""

    name = "bge"
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
    ) -> None:
        # 确保 HF_ENDPOINT 等配置在导入 huggingface_hub 之前生效
        load_dotenv()
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "缺少 sentence-transformers，请运行 pip install -r requirements.txt"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def fit(self, documents: list[str]) -> "BgeEmbedder":
        # 预训练模型不需要拟合；保留接口与 TF-IDF 一致
        return self

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            [self.QUERY_INSTRUCTION + text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return np.asarray(vector, dtype=np.float32)


def create_embedder(name: str, model_name: str, device: str = "cpu"):
    normalized = (name or "bge").strip().lower()
    if normalized == "tfidf":
        return TfidfEmbedder()
    if normalized in {"bge", "sentence-transformers", "st"}:
        return BgeEmbedder(model_name=model_name, device=device)
    raise ValueError(f"未知 embedder：{name}（可选 bge / tfidf）")
