#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAG 端到端评估：检索 + 生成 + 引用 + 拒答 + 延迟 + tokens + 成本。

用法：
    python eval/run_rag_eval.py
    python eval/run_rag_eval.py --output eval/results/rag_eval.json
    python eval/run_rag_eval.py --max-per-source 0   # 优化前基线
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb_agent.config import get_settings  # noqa: E402
from kb_agent.rag import RagPipeline  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "eval" / "questions.jsonl"
CITATION_RE = re.compile(r"\[(\d+)\]")
REFUSAL_PHRASES = [
    "无法确定",
    "不知道",
    "未提及",
    "没有提到",
    "未提供",
    "无法回答",
    "资料不足",
    "没有相关",
    "无法从",
    "并未",
    "没有明确",
]


def load_questions(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def evaluate(pipeline: RagPipeline, settings, questions: list[dict], top_k: int, max_per_source: int):
    price_in = float(os.environ.get("PRICE_INPUT_PER_1M", "2.0"))
    price_out = float(os.environ.get("PRICE_OUTPUT_PER_1M", "8.0"))

    rows: list[dict] = []
    for item in questions:
        question = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])
        qtype = item.get("type", "single")

        started = time.perf_counter()
        answer, results, usage, _ = pipeline.ask(question, settings, top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1000

        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        cost = prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out

        sources = [result.chunk.source for result in results]
        citations = [int(value) for value in CITATION_RE.findall(answer)]
        valid_citations = [index for index in citations if 1 <= index <= len(results)]
        cited_sources = {
            sources[index - 1] for index in valid_citations if 1 <= index <= len(sources)
        }
        answer_lower = answer.lower()

        if expected_sources:
            expected_set = set(expected_sources)
            matched_keywords = [
                keyword
                for keyword in expected_keywords
                if keyword.lower() in answer_lower
            ]
            keyword_coverage = (
                len(matched_keywords) / len(expected_keywords)
                if expected_keywords
                else 1.0
            )
            answer_correct = len(matched_keywords) == len(expected_keywords)

            ranks = [
                sources.index(source) + 1 for source in expected_sources if source in sources
            ]
            retrieval_hit = expected_set.issubset(set(sources))
            retrieval_top1 = bool(sources and sources[0] in expected_set)
            retrieval_mrr = 1.0 / max(ranks) if retrieval_hit and ranks else 0.0

            citation_present = bool(citations)
            citation_valid = citation_present and len(valid_citations) == len(citations)
            citation_any_correct = bool(cited_sources & expected_set)
            citation_all_expected = expected_set.issubset(cited_sources)
            refused = None
        else:
            matched_keywords = []
            keyword_coverage = None
            refused = any(phrase in answer for phrase in REFUSAL_PHRASES)
            answer_correct = refused
            retrieval_hit = retrieval_top1 = None
            retrieval_mrr = None
            citation_present = citation_valid = None
            citation_any_correct = citation_all_expected = None

        rows.append(
            {
                "question": question,
                "type": qtype,
                "expected_sources": expected_sources,
                "expected_keywords": expected_keywords,
                "retrieved_sources": sources,
                "answer": answer,
                "matched_keywords": matched_keywords,
                "keyword_coverage": keyword_coverage,
                "answer_correct": answer_correct,
                "refused": refused,
                "retrieval_hit": retrieval_hit,
                "retrieval_top1": retrieval_top1,
                "retrieval_mrr": retrieval_mrr,
                "citations": citations,
                "valid_citations": valid_citations,
                "citation_present": citation_present,
                "citation_valid": citation_valid,
                "citation_any_correct": citation_any_correct,
                "citation_all_expected": citation_all_expected,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "cost": cost,
                "latency_ms": round(latency_ms, 2),
            }
        )

    answerable = [row for row in rows if row["expected_sources"]]
    unanswerable = [row for row in rows if not row["expected_sources"]]
    n_answer = len(answerable)
    n_unanswer = len(unanswerable)

    def rate(rows_list, key):
        return (
            sum(1 for row in rows_list if row[key]) / len(rows_list)
            if rows_list
            else 0.0
        )

    latencies = [row["latency_ms"] for row in rows]
    metrics = {
        "top_k": top_k,
        "max_per_source": max_per_source,
        "answerable": n_answer,
        "unanswerable": n_unanswer,
        "retrieval_hit_at_k": rate(answerable, "retrieval_hit"),
        "retrieval_top1": rate(answerable, "retrieval_top1"),
        "retrieval_mrr": (
            statistics.mean(row["retrieval_mrr"] for row in answerable)
            if answerable
            else 0.0
        ),
        "answer_accuracy": rate(rows, "answer_correct"),
        "answer_accuracy_answerable": rate(answerable, "answer_correct"),
        "answer_accuracy_unanswerable": rate(unanswerable, "answer_correct"),
        "keyword_coverage": (
            statistics.mean(row["keyword_coverage"] for row in answerable)
            if answerable
            else 0.0
        ),
        "refusal_accuracy": rate(unanswerable, "refused"),
        "citation_present_rate": rate(answerable, "citation_present"),
        "citation_valid_rate": rate(answerable, "citation_valid"),
        "citation_any_correct_rate": rate(answerable, "citation_any_correct"),
        "citation_all_expected_rate": rate(answerable, "citation_all_expected"),
        "latency_avg_ms": statistics.mean(latencies) if latencies else 0.0,
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "avg_prompt_tokens": statistics.mean(row["prompt_tokens"] for row in rows) if rows else 0.0,
        "avg_completion_tokens": statistics.mean(row["completion_tokens"] for row in rows) if rows else 0.0,
        "avg_total_tokens": statistics.mean(row["total_tokens"] for row in rows) if rows else 0.0,
        "avg_cost_per_query": statistics.mean(row["cost"] for row in rows) if rows else 0.0,
        "cost_per_1000_queries": (
            statistics.mean(row["cost"] for row in rows) * 1000 if rows else 0.0
        ),
        "price_input_per_1m": price_in,
        "price_output_per_1m": price_out,
    }
    return rows, metrics


def print_report(rows: list[dict], metrics: dict, model: str, embedder: str, retrieval: str) -> None:
    print(f"\n== RAG 端到端评估 | model={model} | embedder={embedder} | retrieval={retrieval} ==")
    for index, row in enumerate(rows, 1):
        if row["expected_sources"]:
            flag = "PASS" if row["answer_correct"] else "FAIL"
            cite = "CITE" if row["citation_all_expected"] else ("part" if row["citation_any_correct"] else "NOCITE")
            print(
                f"{index:02d}. [{flag} {cite}] kw={len(row['matched_keywords'])}/{len(row['expected_keywords'])} "
                f"hit={row['retrieval_hit']} {row['latency_ms'] / 1000:.1f}s "
                f"tokens={row['prompt_tokens']}+{row['completion_tokens']} | {row['question'][:42]}"
            )
            if not row["answer_correct"]:
                print(f"    missing keywords: {[k for k in row['expected_keywords'] if k not in row['matched_keywords']]}")
        else:
            flag = "PASS" if row["refused"] else "FAIL"
            print(
                f"{index:02d}. [{flag} REFUSAL] {row['latency_ms'] / 1000:.1f}s "
                f"tokens={row['prompt_tokens']}+{row['completion_tokens']} | {row['question'][:42]}"
            )

    print("\n--- 汇总 ---")
    print(f"答题准确率（关键词全部命中 / 无答案题拒答）: {metrics['answer_accuracy']:.1%}")
    print(f"  可回答题: {metrics['answer_accuracy_answerable']:.1%} | 无答案题拒答: {metrics['refusal_accuracy']:.1%}")
    print(f"关键词平均覆盖率: {metrics['keyword_coverage']:.1%}")
    print(
        f"检索 Hit@{metrics['top_k']}: {metrics['retrieval_hit_at_k']:.1%} | "
        f"Top-1: {metrics['retrieval_top1']:.1%} | MRR: {metrics['retrieval_mrr']:.3f}"
    )
    print(
        f"引用: 有引用 {metrics['citation_present_rate']:.1%} | 引用编号有效 {metrics['citation_valid_rate']:.1%} | "
        f"命中至少一个正确来源 {metrics['citation_any_correct_rate']:.1%} | "
        f"覆盖全部正确来源 {metrics['citation_all_expected_rate']:.1%}"
    )
    print(
        f"延迟: avg {metrics['latency_avg_ms']:.0f} ms | P50 {metrics['latency_p50_ms']:.0f} ms | "
        f"P95 {metrics['latency_p95_ms']:.0f} ms"
    )
    print(
        f"tokens: avg prompt {metrics['avg_prompt_tokens']:.0f} | avg completion {metrics['avg_completion_tokens']:.0f} | "
        f"avg total {metrics['avg_total_tokens']:.0f}"
    )
    print(
        f"成本估算（输入 ¥{metrics['price_input_per_1m']}/M、输出 ¥{metrics['price_output_per_1m']}/M）: "
        f"每千次查询约 ¥{metrics['cost_per_1000_queries']:.4f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent RAG 端到端评估")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--docs", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--embedder", choices=["bge", "tfidf"], default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--retrieval", choices=["hybrid", "dense"], default=None)
    parser.add_argument("--dense-weight", type=float, default=None)
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.questions.exists():
        print(f"[错误] 问题文件不存在：{args.questions}", file=sys.stderr)
        return 1
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("[错误] 没有问题", file=sys.stderr)
        return 1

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

    if not settings.api_key:
        print("[错误] 未设置 DEEPSEEK_API_KEY，请在 .env 中填写", file=sys.stderr)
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

    # 预加载 BGE，避免第一题把模型加载时间算进延迟
    pipeline.preload()

    rows, metrics = evaluate(
        pipeline, settings, questions, top_k=top_k, max_per_source=max_per_source
    )
    print_report(
        rows,
        metrics,
        model=settings.model,
        embedder=embedder_name,
        retrieval=pipeline.retrieval_label,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": settings.model,
            "embedder": embedder_name,
            "retrieval": pipeline.retrieval_label,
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
