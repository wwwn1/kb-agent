"""Agent 循环测试：用 FakeClient 脚本化 LLM 响应，不调用真实 API。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kb_agent.agent import ReActAgent
from kb_agent.config import ROOT, Settings


def make_response(content: str = "", tool_calls=None, prompt_tokens=10, completion_tokens=5):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def make_tool_call(call_id: str, name: str, arguments) -> SimpleNamespace:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=raw),
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise RuntimeError("FakeCompletions: no scripted response left")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class StubPipeline:
    def __init__(self, docs_dir: Path):
        self.docs_dir = docs_dir
        self.embedder_name = "stub"
        self.retrieval_label = "stub"

    def retrieve(self, query, top_k=3):
        return []


class AgentLoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "agent.db"
        self.settings = Settings(
            api_key="test-key",
            base_url="http://localhost",
            model="fake-model",
            docs_dir=ROOT / "data" / "docs",
            top_k=5,
            embedder="tfidf",
            embedding_model="tfidf",
            embedding_device="cpu",
            retrieval="hybrid",
            dense_weight=0.6,
            max_per_source=2,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make_agent(self, responses, **kwargs) -> ReActAgent:
        client = FakeClient(responses)
        agent = ReActAgent(
            StubPipeline(ROOT / "data" / "docs"),
            self.settings,
            db_path=self.db_path,
            client=client,
            **kwargs,
        )
        self.client = client
        return agent

    def test_tool_then_final_answer(self) -> None:
        agent = self.make_agent(
            [
                make_response(
                    "先计算",
                    [make_tool_call("c1", "calculator", {"expression": "2+2"})],
                ),
                make_response("结果是 4"),
            ]
        )
        result = agent.run("2+2 等于多少？")
        self.assertEqual(result.stop_reason, "final")
        self.assertEqual(result.answer, "结果是 4")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].tool_calls[0]["name"], "calculator")
        self.assertIn("2+2 = 4", result.steps[0].observations[0]["content"])
        self.assertFalse(result.steps[0].observations[0]["is_error"])
        self.assertEqual(result.usage["llm_calls"], 2)
        self.assertEqual(result.trace["stop_reason"], "final")

    def test_duplicate_action_is_blocked(self) -> None:
        duplicate_call = [make_tool_call("c1", "calculator", {"expression": "1+1"})]
        agent = self.make_agent(
            [
                make_response("第一次", duplicate_call),
                make_response("第二次", [make_tool_call("c2", "calculator", {"expression": "1+1"})]),
                make_response("第三次", [make_tool_call("c3", "calculator", {"expression": "1+1"})]),
                make_response("基于已有信息回答：2"),
            ],
            max_steps=5,
        )
        result = agent.run("1+1 等于多少？")
        self.assertEqual(result.stop_reason, "duplicate")
        self.assertEqual(result.answer, "基于已有信息回答：2")
        self.assertTrue(result.trace["finalized"])
        self.assertEqual(len(result.steps), 3)
        self.assertIn("重复调用", result.steps[1].observations[0]["content"])
        self.assertTrue(result.steps[1].observations[0]["is_error"])

    def test_max_steps_finalizes_without_tools(self) -> None:
        agent = self.make_agent(
            [
                make_response("步骤1", [make_tool_call("c1", "calculator", {"expression": "1+1"})]),
                make_response("步骤2", [make_tool_call("c2", "calculator", {"expression": "2+2"})]),
                make_response("最终回答"),
            ],
            max_steps=2,
        )
        result = agent.run("问题")
        self.assertEqual(result.stop_reason, "max_steps")
        self.assertEqual(result.answer, "最终回答")
        self.assertTrue(result.trace["finalized"])
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(len(self.client.completions.calls), 3)
        # 最后一次收尾调用不带 tools
        self.assertNotIn("tools", self.client.completions.calls[-1])

    def test_timeout_stops_immediately(self) -> None:
        agent = self.make_agent([], timeout_seconds=0.0)
        result = agent.run("问题")
        self.assertEqual(result.stop_reason, "timeout")
        self.assertEqual(result.steps, [])
        self.assertIn("超时", result.answer)
        self.assertEqual(len(self.client.completions.calls), 0)

    def test_invalid_tool_arguments_become_error_observation(self) -> None:
        agent = self.make_agent(
            [
                make_response(
                    "调用", [make_tool_call("c1", "calculator", "{not json")]
                ),
                make_response("参数错误，无法计算"),
            ]
        )
        result = agent.run("问题")
        self.assertEqual(result.stop_reason, "final")
        self.assertEqual(len(result.steps), 2)
        self.assertTrue(result.steps[0].observations[0]["is_error"])
        self.assertIn("JSON", result.steps[0].observations[0]["content"])


if __name__ == "__main__":
    unittest.main()
