#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3 分钟演示脚本：调用正在运行的 API，按顺序展示 RAG / 多轮 / Agent / 拒答 / 指标。

用法：
    # 先启动 API
    uvicorn kb_agent.api:app --host 127.0.0.1 --port 8000

    # 再运行演示（--interactive 会每步等待回车，适合录屏）
    python scripts/demo.py --interactive
"""

from __future__ import annotations

import argparse
import json

import httpx


def pause(enabled: bool, message: str = "按回车继续...") -> None:
    if enabled:
        input(f"\n{message}")


def show_sources(sources: list[dict], limit: int = 3) -> None:
    if not sources:
        print("  (无来源)")
        return
    for source in sources[:limit]:
        print(
            f"  [{source.get('index')}] {source.get('source')} > {source.get('heading')} "
            f"(score={float(source.get('score', 0)):.3f})"
        )


def show_steps(steps: list[dict]) -> None:
    for step in steps:
        tools = [call.get("name") for call in step.get("tool_calls", [])]
        print(
            f"  Step {step.get('step')}: tools={tools} "
            f"tokens={step.get('prompt_tokens', 0)}+{step.get('completion_tokens', 0)}"
        )
        for observation in step.get("observations", []):
            flag = "错误" if observation.get("is_error") else "OK"
            content = str(observation.get("content", "")).replace("\n", " ")[:120]
            print(f"    Observation [{flag}]: {content}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kb-agent 演示脚本")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--interactive", action="store_true", help="每一步等待回车")
    args = parser.parse_args(argv)

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=180.0)

    try:
        health = client.get("/health").json()
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 无法连接 API：{exc}")
        print("请先运行：uvicorn kb_agent.api:app --host 127.0.0.1 --port 8000")
        return 1

    print("=== 1. 健康检查 ===")
    print(json.dumps(health, ensure_ascii=False, indent=2))
    pause(args.interactive)

    print("\n=== 2. RAG：RAG 的基本流程是什么？ ===")
    response = client.post(
        "/chat",
        json={"question": "RAG 的基本流程是什么？", "session_id": "demo-rag", "mode": "rag"},
    )
    data = response.json()
    print(data.get("answer", ""))
    print("\n参考来源：")
    show_sources(data.get("sources", []))
    print(
        f"耗时 {data.get('elapsed_ms')} ms | tokens "
        f"{data.get('usage', {}).get('prompt_tokens')}+{data.get('usage', {}).get('completion_tokens')}"
    )
    pause(args.interactive)

    print("\n=== 3. 多轮追问：它有哪些步骤？ ===")
    response = client.post(
        "/chat",
        json={"question": "它有哪些步骤？", "session_id": "demo-rag", "mode": "rag"},
    )
    data = response.json()
    print(f"检索改写为：{data.get('retrieval_question')}")
    print(data.get("answer", "")[:500])
    print(f"耗时 {data.get('elapsed_ms')} ms")
    pause(args.interactive)

    print("\n=== 4. Agent：章节数最多的前三篇笔记及总和 ===")
    response = client.post(
        "/agent",
        json={
            "question": "知识库中章节数最多的前三篇笔记是什么？它们的章节数总和是多少？",
            "session_id": "demo-agent",
        },
    )
    data = response.json()
    print(data.get("answer", ""))
    print("\n执行轨迹：")
    show_steps(data.get("steps", []))
    print(
        f"耗时 {data.get('elapsed_ms')} ms | tokens "
        f"{data.get('usage', {}).get('prompt_tokens')}+{data.get('usage', {}).get('completion_tokens')}"
    )
    pause(args.interactive)

    print("\n=== 5. 无答案题：DeepSeek 的 CEO 是谁？ ===")
    response = client.post(
        "/chat",
        json={"question": "DeepSeek 的 CEO 是谁？", "session_id": "demo-refusal", "mode": "rag"},
    )
    data = response.json()
    print(data.get("answer", ""))
    pause(args.interactive)

    print("\n=== 6. 请求指标 ===")
    stats = client.get("/stats").json()
    print(
        f"total={stats.get('total_requests')} errors={stats.get('errors')} "
        f"error_rate={float(stats.get('error_rate', 0)):.1%} "
        f"P50={stats.get('p50_ms')} ms P95={stats.get('p95_ms')} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
