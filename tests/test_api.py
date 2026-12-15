"""FastAPI 接口测试：使用 stub pipeline / agent，不调用真实模型。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from fastapi.testclient import TestClient

from kb_agent.agent import AgentResult, AgentStep
from kb_agent.api import create_app


class StubPipeline:
    def __init__(self) -> None:
        self.documents = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.chunks = [1] * 63
        self.embedder_name = "stub"
        self.embedder = SimpleNamespace(model_name="stub-model")
        self.retrieval_label = "hybrid(dense=0.6)"
        self.store = SimpleNamespace(backend="numpy")
        self.last_retrieval_question = None
        self.calls = []
        self.fail = False

    def ask(self, question, settings, top_k=None, history=None):
        self.calls.append(
            {"question": question, "top_k": top_k, "history": list(history or [])}
        )
        if self.fail:
            raise RuntimeError("boom")
        self.last_retrieval_question = question
        chunk = SimpleNamespace(
            source="rag-basics.md", heading="基本流程", text="示例片段"
        )
        result = SimpleNamespace(chunk=chunk, score=0.21)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return "stub answer", [result], usage, 0.01


class StubAgent:
    def __init__(self) -> None:
        self.calls = []

    def run(self, question, history=None):
        self.calls.append({"question": question, "history": list(history or [])})
        step = AgentStep(
            step=1,
            thought="先查知识库",
            tool_calls=[
                {
                    "id": "c1",
                    "name": "search_knowledge_base",
                    "arguments": {"query": "test"},
                }
            ],
            observations=[
                {
                    "tool_call_id": "c1",
                    "name": "search_knowledge_base",
                    "content": "[1] rag-basics.md > 基本流程 (score=0.210)\n正文",
                    "is_error": False,
                    "elapsed_ms": 1.0,
                }
            ],
            elapsed_ms=10.0,
            prompt_tokens=100,
            completion_tokens=20,
        )
        return AgentResult(
            answer="agent answer",
            steps=[step],
            stop_reason="final",
            elapsed_ms=50.0,
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "llm_calls": 1,
            },
            trace={"stop_reason": "final"},
        )


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = StubPipeline()
        self.agent = StubAgent()
        settings = SimpleNamespace(model="stub-model")
        self.app = create_app(
            pipeline=self.pipeline, agent=self.agent, settings=settings
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["docs"], 10)
        self.assertEqual(data["chunks"], 63)
        self.assertEqual(data["embedder"], "stub")

    def test_rag_chat_with_session_memory(self) -> None:
        first = self.client.post(
            "/chat", json={"question": "RAG 流程是什么？", "session_id": "s1"}
        )
        self.assertEqual(first.status_code, 200)
        data = first.json()
        self.assertEqual(data["answer"], "stub answer")
        self.assertEqual(data["mode"], "rag")
        self.assertEqual(data["session_id"], "s1")
        self.assertEqual(data["sources"][0]["source"], "rag-basics.md")
        self.assertEqual(self.pipeline.calls[0]["history"], [])

        second = self.client.post(
            "/chat", json={"question": "它有哪些步骤？", "session_id": "s1"}
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(len(self.pipeline.calls[1]["history"]), 2)
        self.assertEqual(
            self.pipeline.calls[1]["history"][0],
            {"role": "user", "content": "RAG 流程是什么？"},
        )

        session = self.client.get("/sessions/s1").json()
        self.assertEqual(session["count"], 2)
        history = self.client.get("/sessions/s1/history").json()
        self.assertEqual(len(history["messages"]), 4)

        cleared = self.client.delete("/sessions/s1").json()
        self.assertTrue(cleared["cleared"])
        self.assertEqual(self.client.get("/sessions/s1").json()["count"], 0)

        stats = self.client.get("/stats").json()
        self.assertEqual(stats["total_requests"], 2)
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(stats["by_mode"]["rag"]["total"], 2)

    def test_agent_chat_extracts_sources(self) -> None:
        response = self.client.post(
            "/agent",
            json={"question": "知识库讲了什么？", "session_id": "s2"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["mode"], "agent")
        self.assertEqual(data["answer"], "agent answer")
        self.assertEqual(len(data["steps"]), 1)
        self.assertEqual(len(data["sources"]), 1)
        self.assertEqual(data["sources"][0]["source"], "rag-basics.md")
        self.assertEqual(self.agent.calls[0]["history"], [])

    def test_validation_and_error_metrics(self) -> None:
        invalid = self.client.post("/chat", json={"question": ""})
        self.assertEqual(invalid.status_code, 422)

        self.pipeline.fail = True
        failed = self.client.post("/chat", json={"question": "会失败"})
        self.assertEqual(failed.status_code, 500)
        self.assertIn("boom", failed.json()["detail"])

        stats = self.client.get("/stats").json()
        self.assertEqual(stats["total_requests"], 1)
        self.assertEqual(stats["errors"], 1)
        self.assertAlmostEqual(stats["error_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
