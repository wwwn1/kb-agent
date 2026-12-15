"""Agent 命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .agent import AgentResult, ReActAgent, save_trace
from .config import ROOT, get_settings
from .rag import RagPipeline

DEFAULT_TRACE_DIR = ROOT / "logs"


def preview(text: str, limit: int = 240) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def print_trace(result: AgentResult) -> None:
    print("\n== 执行轨迹 ==")
    for step in result.steps:
        print(
            f"Step {step.step}  (LLM {step.elapsed_ms:.0f} ms, "
            f"tokens {step.prompt_tokens}+{step.completion_tokens})"
        )
        if step.thought:
            print(f"  Thought: {preview(step.thought, 300)}")
        for index, call in enumerate(step.tool_calls):
            observation = (
                step.observations[index] if index < len(step.observations) else None
            )
            arguments = json.dumps(call["arguments"], ensure_ascii=False)
            print(f"  Action: {call['name']}({arguments})")
            if observation is not None:
                flag = "错误" if observation["is_error"] else "OK"
                print(
                    f"  Observation [{flag}, {observation['elapsed_ms']:.0f} ms]: "
                    f"{preview(observation['content'], 300)}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent Week 3：ReAct Agent")
    parser.add_argument("question", help="你的问题")
    parser.add_argument("--max-steps", type=int, default=6, help="最大工具调用轮数")
    parser.add_argument("--timeout", type=float, default=120.0, help="整体超时（秒）")
    parser.add_argument("--top-k", type=int, default=None, help="知识库检索召回数量")
    parser.add_argument("--docs", type=Path, default=None, help="文档目录")
    parser.add_argument("--max-chars", type=int, default=500, help="单块最大字符数")
    parser.add_argument("--overlap", type=int, default=80, help="切分重叠字符数")
    parser.add_argument(
        "--embedder", choices=["bge", "tfidf"], default=None, help="向量化方式"
    )
    parser.add_argument("--embedding-model", default=None, help="BGE 模型名")
    parser.add_argument("--device", default=None, help="推理设备：cpu 或 cuda")
    parser.add_argument("--no-cache", action="store_true", help="不使用向量缓存")
    parser.add_argument(
        "--retrieval",
        choices=["hybrid", "dense"],
        default=None,
        help="检索方式：hybrid（默认）或 dense",
    )
    parser.add_argument("--dense-weight", type=float, default=None, help="混合检索 BGE 权重")
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=None,
        help="同一来源最多保留几个片段；默认读 MAX_PER_SOURCE（2）",
    )
    parser.add_argument("--no-trace", action="store_true", help="不在终端打印执行轨迹")
    parser.add_argument(
        "--no-save-trace", action="store_true", help="不保存 trace JSON 文件"
    )
    parser.add_argument("--trace-out", type=Path, default=None, help="trace JSON 输出路径")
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
        agent = ReActAgent(
            pipeline,
            settings,
            max_steps=args.max_steps,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001 - CLI 给出可读错误
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    model_info = getattr(pipeline.embedder, "model_name", "")
    model_suffix = f" ({model_info})" if model_info and embedder_name != "tfidf" else ""
    print(
        f"[文档] {len(pipeline.documents)} 篇 | [切分] {len(pipeline.chunks)} 块 | "
        f"[embedder] {embedder_name}{model_suffix} | [retrieval] {pipeline.retrieval_label} | "
        f"[index] {pipeline.store.backend} | [cache] {'hit' if pipeline.cache_hit else 'miss'}",
        file=sys.stderr,
    )

    result = agent.run(args.question)

    if not args.no_trace:
        print_trace(result)

    print("\n== 最终回答 ==")
    print(result.answer)

    tool_names = []
    for step in result.steps:
        for call in step.tool_calls:
            tool_names.append(call["name"])
    print(
        f"\n[agent] stop={result.stop_reason} | steps={len(result.steps)} | "
        f"tools={tool_names} | tokens={result.usage.get('prompt_tokens', 0)}+"
        f"{result.usage.get('completion_tokens', 0)} | "
        f"llm_calls={result.usage.get('llm_calls', 0)} | {result.elapsed_ms / 1000:.2f}s",
        file=sys.stderr,
    )

    if not args.no_save_trace:
        if args.trace_out:
            trace_path = args.trace_out
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            trace_path = (
                DEFAULT_TRACE_DIR
                / f"agent_trace_{stamp}_{result.trace.get('trace_id', 'trace')}.json"
            )
        save_trace(result, trace_path)
        print(f"[trace] {trace_path}", file=sys.stderr)

    return 0 if result.stop_reason != "llm_error" else 1
