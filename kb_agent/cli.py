"""命令行入口。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .config import get_settings
from .rag import RagPipeline
from .store import SearchResult


def print_results(results: list[SearchResult]) -> None:
    for index, result in enumerate(results, 1):
        chunk = result.chunk
        preview = re.sub(r"\s+", " ", chunk.text)[:220]
        print(f"[{index}] score={result.score:.3f}  {chunk.source} > {chunk.heading}")
        print(f"    {preview}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent：RAG 知识库命令行")
    parser.add_argument("question", help="你的问题")
    parser.add_argument(
        "--retrieve-only", action="store_true", help="只检索，不调用 LLM"
    )
    parser.add_argument("--top-k", type=int, default=None, help="召回数量，默认读 TOP_K")
    parser.add_argument("--docs", type=Path, default=None, help="文档目录，默认读 DOCS_DIR")
    parser.add_argument("--max-chars", type=int, default=500, help="单块最大字符数")
    parser.add_argument("--overlap", type=int, default=80, help="切分重叠字符数")
    parser.add_argument(
        "--embedder",
        choices=["bge", "tfidf"],
        default=None,
        help="向量化方式：bge（默认）或 tfidf（Week 1 基线）",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="BGE 模型名，默认读 EMBEDDING_MODEL",
    )
    parser.add_argument("--device", default=None, help="推理设备：cpu 或 cuda")
    parser.add_argument("--no-cache", action="store_true", help="不使用磁盘向量缓存")
    parser.add_argument(
        "--retrieval",
        choices=["hybrid", "dense"],
        default=None,
        help="检索方式：hybrid（BGE+TF-IDF，默认）或 dense（仅向量）",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=None,
        help="混合检索中 BGE 的权重，默认 0.6",
    )
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=None,
        help="同一来源最多保留几个片段；默认读 MAX_PER_SOURCE（2），0 表示关闭多样性限制",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    docs_dir = args.docs or settings.docs_dir
    top_k = args.top_k or settings.top_k
    embedder_name = args.embedder or settings.embedder
    embedding_model = args.embedding_model or settings.embedding_model
    device = args.device or settings.embedding_device
    retrieval_mode = args.retrieval or settings.retrieval
    dense_weight = (
        args.dense_weight if args.dense_weight is not None else settings.dense_weight
    )
    max_per_source = (
        args.max_per_source
        if args.max_per_source is not None
        else settings.max_per_source
    )

    try:
        pipeline = RagPipeline(
            docs_dir,
            top_k=top_k,
            max_chars=args.max_chars,
            overlap=args.overlap,
            embedder_name=embedder_name,
            embedding_model=embedding_model,
            device=device,
            use_cache=not args.no_cache,
            retrieval_mode=retrieval_mode,
            dense_weight=dense_weight,
            max_per_source=max_per_source,
        )
    except Exception as exc:  # noqa: BLE001 - CLI 需要给出可读错误
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    model_info = getattr(pipeline.embedder, "model_name", "")
    model_suffix = f" ({model_info})" if model_info and embedder_name != "tfidf" else ""
    cache_state = "hit" if pipeline.cache_hit else "miss"
    print(
        f"[文档] {len(pipeline.documents)} 篇 | [切分] {len(pipeline.chunks)} 块 | "
        f"[embedder] {embedder_name}{model_suffix} | [retrieval] {pipeline.retrieval_label} | "
        f"[index] {pipeline.store.backend} | [cache] {cache_state} | [top-k] {top_k}",
        file=sys.stderr,
    )

    if args.retrieve_only:
        results = pipeline.retrieve(args.question, top_k)
        if not results:
            print("没有检索到相关内容。")
            return 0
        print_results(results)
        return 0

    try:
        answer, results, usage, elapsed = pipeline.ask(args.question, settings, top_k)
    except RuntimeError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    print("\n" + answer)
    if results:
        print("\n--- 参考来源 ---")
        for index, result in enumerate(results, 1):
            chunk = result.chunk
            print(f"[{index}] {chunk.source} > {chunk.heading}  (score={result.score:.3f})")

    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", "?")
        completion_tokens = getattr(usage, "completion_tokens", "?")
        print(
            f"\n[tokens] prompt={prompt_tokens} completion={completion_tokens} | "
            f"{elapsed:.2f}s",
            file=sys.stderr,
        )
    return 0
