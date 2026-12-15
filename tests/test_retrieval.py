"""Week 1 检索冒烟测试：不调用 LLM，不需要 API key。"""

from __future__ import annotations

import unittest
from pathlib import Path

from kb_agent.rag import RagPipeline

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"


class RetrievalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = RagPipeline(
            DOCS, top_k=5, embedder_name="tfidf", use_cache=False
        )

    def test_documents_and_chunks_loaded(self) -> None:
        self.assertGreaterEqual(len(self.pipeline.documents), 10)
        self.assertGreater(len(self.pipeline.chunks), 0)

    def test_rag_question_hits_rag_document(self) -> None:
        results = self.pipeline.retrieve("RAG 的基本流程是什么？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "rag-basics.md")

    def test_react_question_hits_agent_document(self) -> None:
        results = self.pipeline.retrieve("ReAct 循环有哪些步骤？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "agent-react.md")

    def test_evaluation_question_hits_evaluation_document(self) -> None:
        results = self.pipeline.retrieve("RAG 评估集怎么设计？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "evaluation.md")

    def test_chunking_question_hits_chunking_document(self) -> None:
        results = self.pipeline.retrieve("文本切分 chunk 大小怎么定？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "chunking-strategies.md")

    def test_memory_question_hits_memory_document(self) -> None:
        results = self.pipeline.retrieve("Agent 记忆分哪几类？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "agent-memory.md")

    def test_hallucination_question_hits_hallucination_document(self) -> None:
        results = self.pipeline.retrieve("怎么减少幻觉？")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "hallucination-citations.md")


if __name__ == "__main__":
    unittest.main()
