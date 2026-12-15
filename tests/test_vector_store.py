"""向量存储与 TF-IDF dense 编码测试：不依赖 BGE 模型。"""

from __future__ import annotations

import unittest

import numpy as np

from kb_agent.chunker import Chunk
from kb_agent.embedder import TfidfEmbedder
from kb_agent.store import VectorStore


class VectorStoreTest(unittest.TestCase):
    def test_numpy_fallback_search(self) -> None:
        chunks = [
            Chunk(id="a", source="a.md", heading="A", text="a", title="A"),
            Chunk(id="b", source="b.md", heading="B", text="b", title="B"),
            Chunk(id="c", source="c.md", heading="C", text="c", title="C"),
        ]
        vectors = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        store = VectorStore(chunks, vectors, use_index=False)
        self.assertEqual(store.backend, "numpy")

        results = store.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.id, "a")
        self.assertAlmostEqual(results[0].score, 0.9, places=5)
        self.assertEqual(results[1].chunk.id, "b")

    def test_default_store_search_works_with_or_without_usearch(self) -> None:
        chunks = [
            Chunk(id="a", source="a.md", heading="A", text="a", title="A"),
            Chunk(id="b", source="b.md", heading="B", text="b", title="B"),
        ]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        store = VectorStore(chunks, vectors, use_index=True)
        results = store.search(np.array([0.1, 0.9], dtype=np.float32), top_k=1)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.id, "b")


class TfidfEmbedderTest(unittest.TestCase):
    def test_dense_embeddings_shape_and_normalization(self) -> None:
        embedder = TfidfEmbedder().fit(["RAG 的基本流程", "文本切分策略"])
        vectors = embedder.embed_documents(["RAG 的基本流程", "文本切分策略"])
        self.assertEqual(vectors.shape, (2, embedder.dimension))
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], rtol=1e-5)

        query = embedder.embed_query("RAG 流程")
        self.assertEqual(query.shape[0], embedder.dimension)
        self.assertAlmostEqual(float(np.linalg.norm(query)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
