"""配置：读取 .env 和环境变量。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """极简 .env 读取，避免额外依赖；已存在的环境变量优先。"""
    env_path = path or (ROOT / ".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    docs_dir: Path
    top_k: int
    embedder: str
    embedding_model: str
    embedding_device: str
    retrieval: str
    dense_weight: float
    max_per_source: int


def get_settings() -> Settings:
    load_dotenv()

    raw_docs = os.environ.get("DOCS_DIR", "data/docs")
    docs_dir = Path(raw_docs)
    if not docs_dir.is_absolute():
        docs_dir = ROOT / docs_dir

    try:
        top_k = int(os.environ.get("TOP_K", "5"))
    except ValueError:
        top_k = 5

    try:
        dense_weight = float(os.environ.get("DENSE_WEIGHT", "0.6"))
    except ValueError:
        dense_weight = 0.6

    try:
        max_per_source = int(os.environ.get("MAX_PER_SOURCE", "2"))
    except ValueError:
        max_per_source = 2

    return Settings(
        api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        docs_dir=docs_dir,
        top_k=top_k,
        embedder=os.environ.get("EMBEDDER", "bge").strip().lower(),
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        ).strip(),
        embedding_device=os.environ.get("EMBEDDING_DEVICE", "cpu").strip(),
        retrieval=os.environ.get("RETRIEVAL", "hybrid").strip().lower(),
        dense_weight=dense_weight,
        max_per_source=max_per_source,
    )
