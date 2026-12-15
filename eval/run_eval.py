#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检索评估：计算命中率@k、Top-1 和 MRR。

用法：
    python eval/run_eval.py                      # 默认 bge，读 eval/questions.jsonl
    python eval/run_eval.py --embedder tfidf     # Week 1 基线对比
    python eval/run_eval.py --top-k 3 --output eval/results/bge.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb_agent.config import get_settings  # noqa: E402
from kb_agent.rag import RagPipeline  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "eval" / "questions.jsonl"


def load_questions(path: Path) -> list[dict]:
    questions: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        questions.append(json.loads(line))
    return questions


def evaluate(
    pipeline: RagPipeline, questions: list[dict], top_k: int
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    answerable = 0
    hits = 0
    top1_hits = 0
    mrr_sum = 0.0
    unanswerable = 0
    unanswerable_empty = 0

    for item in questions:
        question = item["question"]
        expected = item.get("expected_sources", [])
        results = pipeline.retrieve(question, top_k)
        sources = [result.chunk.source for result in results]

        if not expected:
            unanswerable += 1
            empty = len(results) == 0
            unanswerable_empty += int(empty)
            rows.append(
                {
                    "question": question,
                    "type": "unanswerable",
                    "expected_sources": [],
                    "retrieved_sources": sources,
                    "hit": None,
                    "rank": None,
                    "top1": None,
                    "empty": empty,
                }
            )
            continue

        answerable += 1
        if len(expected) == 1:
            ranks = [
                index + 1
                for index, source in enumerate(sources)
                if source == expected[0]
            ]
            hit = bool(ranks)
            rank = ranks[0] if ranks else None
        else:
            # 多来源问题：所有期望来源都要出现在 top-k 里
            found = {
                source: next(
                    (
                        index + 1
                        for index, retrieved in enumerate(sources)
                        if retrieved == source
                    ),
                    None,
                )
                for source in expected
            }
            hit = all(value is not None for value in found.values())
            rank = max(value for value in found.values() if value is not None) if hit else None

        top1_hit = bool(sources and sources[0] in expected)
        hits += int(hit)
        top1_hits += int(top1_hit)
        if rank:
            mrr_sum += 1.0 / rank

        rows.append(
            {
                "question": question,
                "type": item.get("type", "single"),
                "expected_sources": expected,
                "retrieved_sources": sources,
                "hit": hit,
                "rank": rank,
                "top1": top1_hit,
                "empty": False,
            }
        )

    metrics = {
        "answerable": answerable,
        "hits": hits,
        "hit_rate": hits / answerable if answerable else 0.0,
        "top1_hits": top1_hits,
        "top1_rate": top1_hits / answerable if answerable else 0.0,
        "mrr": mrr_sum / answerable if answerable else 0.0,
        "unanswerable": unanswerable,
        "unanswerable_empty": unanswerable_empty,
        "top_k": top_k,
    }
    return rows, metrics


def print_report(
    rows: list[dict],
    metrics: dict,
    embedder_name: str,
    model_name: str,
    backend: str,
    retrieval_label: str,
) -> None:
    print(
        f"\n== 检索评估 | embedder={embedder_name}"
        f"{f' ({model_name})' if model_name and model_name != 'tfidf' else ''} "
        f"| retrieval={retrieval_label} | index={backend} | top_k={metrics['top_k']} =="
    )
    for index, row in enumerate(rows, 1):
        if row["type"] == "unanswerable":
            status = "EMPTY" if row["empty"] else "RETRIEVED"
            print(f"{index:02d}. [N/A {status}] {row['question']}")
            continue
        flag = "HIT " if row["hit"] else "MISS"
        top1 = "top1" if row["top1"] else "    "
        rank = row["rank"] if row["rank"] is not None else "-"
        top_source = row["retrieved_sources"][0] if row["retrieved_sources"] else "-"
        print(
            f"{index:02d}. [{flag} {top1} rank={rank}] {row['question']} "
            f"-> {top_source}"
        )

    print("\n--- 汇总 ---")
    print(
        f"Hit@{metrics['top_k']}: {metrics['hits']}/{metrics['answerable']} = "
        f"{metrics['hit_rate']:.1%}"
    )
    print(
        f"Top-1:   {metrics['top1_hits']}/{metrics['answerable']} = "
        f"{metrics['top1_rate']:.1%}"
    )
    print(f"MRR:     {metrics['mrr']:.3f}")
    print(
        f"无答案题: {metrics['unanswerable']} 条，其中检索为空 "
        f"{metrics['unanswerable_empty']} 条（拒答由 LLM 阶段处理）"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent 检索评估")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--docs", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--embedder", choices=["bge", "tfidf"], default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--retrieval",
        choices=["hybrid", "dense"],
        default=None,
        help="hybrid（默认）或 dense（仅向量）",
    )
    parser.add_argument("--dense-weight", type=float, default=None)
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None, help="可选：结果 JSON 输出路径")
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

    if not args.questions.exists():
        print(f"[错误] 问题文件不存在：{args.questions}", file=sys.stderr)
        return 1
    questions = load_questions(args.questions)
    if not questions:
        print(f"[错误] 问题文件为空：{args.questions}", file=sys.stderr)
        return 1

    try:
        pipeline = RagPipeline(
            docs_dir,
            top_k=top_k,
            embedder_name=embedder_name,
            embedding_model=embedding_model,
            device=device,
            use_cache=not args.no_cache,
            retrieval_mode=retrieval_mode,
            dense_weight=dense_weight,
            max_per_source=max_per_source,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    pipeline.preload()

    rows, metrics = evaluate(pipeline, questions, top_k)
    print_report(
        rows,
        metrics,
        embedder_name=embedder_name,
        model_name=getattr(pipeline.embedder, "model_name", ""),
        backend=pipeline.store.backend,
        retrieval_label=pipeline.retrieval_label,
    )
    print(
        f"cache={'hit' if pipeline.cache_hit else 'miss'} | "
        f"docs={len(pipeline.documents)} | chunks={len(pipeline.chunks)}"
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder": embedder_name,
            "model": getattr(pipeline.embedder, "model_name", ""),
            "retrieval": pipeline.retrieval_label,
            "backend": pipeline.store.backend,
            "metrics": metrics,
            "rows": rows,
        }
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已写入：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
