#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent 评估：多步问题、工具调用、最终回答关键词。

用法：
    python eval/run_agent_eval.py
    python eval/run_agent_eval.py --limit 3
    python eval/run_agent_eval.py --output eval/results/agent.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb_agent.agent import ReActAgent  # noqa: E402
from kb_agent.config import get_settings  # noqa: E402
from kb_agent.rag import RagPipeline  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "eval" / "agent_questions.jsonl"


def load_questions(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate_one(agent: ReActAgent, item: dict) -> dict:
    result = agent.run(item["question"])
    tools_used: list[str] = []
    for step in result.steps:
        for call in step.tool_calls:
            if call["name"] not in tools_used:
                tools_used.append(call["name"])

    expected_tools = item.get("expected_tools", [])
    expected_keywords = item.get("expected_keywords", [])
    answer_lower = result.answer.lower()

    missing_tools = [name for name in expected_tools if name not in tools_used]
    missing_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in answer_lower
    ]
    passed = (
        result.stop_reason == "final"
        and not missing_tools
        and not missing_keywords
    )
    return {
        "question": item["question"],
        "type": item.get("type", "multi_step"),
        "passed": passed,
        "stop_reason": result.stop_reason,
        "steps": len(result.steps),
        "tools_used": tools_used,
        "expected_tools": expected_tools,
        "missing_tools": missing_tools,
        "missing_keywords": missing_keywords,
        "prompt_tokens": result.usage.get("prompt_tokens", 0),
        "completion_tokens": result.usage.get("completion_tokens", 0),
        "llm_calls": result.usage.get("llm_calls", 0),
        "elapsed_ms": result.elapsed_ms,
        "answer": result.answer,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent Agent 评估")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--docs", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--embedder", choices=["bge", "tfidf"], default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--retrieval", choices=["hybrid", "dense"], default=None)
    parser.add_argument("--dense-weight", type=float, default=None)
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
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
            embedder_name=embedder_name,
            embedding_model=embedding_model,
            device=device,
            use_cache=not args.no_cache,
            retrieval_mode=retrieval_mode,
            dense_weight=dense_weight,
            max_per_source=max_per_source,
        )
        agent = ReActAgent(
            pipeline,
            settings,
            max_steps=args.max_steps,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    pipeline.preload()

    rows: list[dict] = []
    for index, item in enumerate(questions, 1):
        try:
            row = evaluate_one(agent, item)
        except Exception as exc:  # noqa: BLE001
            row = {
                "question": item["question"],
                "type": item.get("type", "multi_step"),
                "passed": False,
                "stop_reason": "exception",
                "steps": 0,
                "tools_used": [],
                "expected_tools": item.get("expected_tools", []),
                "missing_tools": item.get("expected_tools", []),
                "missing_keywords": item.get("expected_keywords", []),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "llm_calls": 0,
                "elapsed_ms": 0,
                "answer": f"异常：{exc}",
            }
        rows.append(row)

        flag = "PASS" if row["passed"] else "FAIL"
        print(
            f"{index:02d}. [{flag}] steps={row['steps']} "
            f"tools={row['tools_used']} "
            f"tokens={row['prompt_tokens']}+{row['completion_tokens']} "
            f"{row['elapsed_ms'] / 1000:.1f}s"
        )
        print(f"    Q: {row['question']}")
        if not row["passed"]:
            if row["missing_tools"]:
                print(f"    缺少工具: {row['missing_tools']}")
            if row["missing_keywords"]:
                print(f"    缺少关键词: {row['missing_keywords']}")
            if row["stop_reason"] != "final":
                print(f"    stop_reason: {row['stop_reason']}")
        print(f"    A: {row['answer'][:160].replace(chr(10), ' ')}")

    passed = sum(1 for row in rows if row["passed"])
    total = len(rows)
    avg_steps = statistics.mean(row["steps"] for row in rows) if rows else 0
    avg_tokens = statistics.mean(
        row["prompt_tokens"] + row["completion_tokens"] for row in rows
    ) if rows else 0
    avg_elapsed = statistics.mean(row["elapsed_ms"] for row in rows) if rows else 0

    print("\n--- 汇总 ---")
    print(f"通过: {passed}/{total} = {passed / total:.1%}" if total else "通过: 0/0")
    print(f"平均步数: {avg_steps:.2f} | 平均 tokens: {avg_tokens:.0f} | 平均耗时: {avg_elapsed / 1000:.2f}s")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": settings.model,
            "embedder": embedder_name,
            "retrieval": pipeline.retrieval_label,
            "passed": passed,
            "total": total,
            "avg_steps": avg_steps,
            "avg_tokens": avg_tokens,
            "avg_elapsed_ms": avg_elapsed,
            "rows": rows,
        }
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已写入：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
