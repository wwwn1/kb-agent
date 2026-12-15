"""工具层测试：计算器、SQL 安全、知识库检索。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kb_agent.config import ROOT
from kb_agent.tools import Toolkit, safe_calculate


class CalculatorTest(unittest.TestCase):
    def test_basic_arithmetic(self) -> None:
        self.assertEqual(safe_calculate("2 + 2"), "4")
        self.assertEqual(safe_calculate("(1067 - 354) / 1067 * 100"), "66.82286785")
        self.assertEqual(safe_calculate("sqrt(16)"), "4")

    def test_rejects_code_and_division_by_zero(self) -> None:
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('echo hi')")
        with self.assertRaises(ValueError):
            safe_calculate("1 / 0")
        with self.assertRaises(ValueError):
            safe_calculate("2 ** 10000")


class ToolkitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        db_path = Path(self.tmp.name) / "agent.db"

        class StubPipeline:
            docs_dir = ROOT / "data" / "docs"
            embedder_name = "stub"
            retrieval_label = "stub"

            def retrieve(self, query, top_k=3):
                return []

        self.toolkit = Toolkit(StubPipeline(), db_path=db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sql_select(self) -> None:
        observation, is_error = self.toolkit.execute(
            "query_database",
            {"sql": "SELECT count(*) AS n, sum(char_count) AS total FROM notes"},
        )
        self.assertFalse(is_error)
        self.assertIn('"n"', observation)
        self.assertIn("7716", observation)

    def test_sql_rejects_write_and_multi_statement(self) -> None:
        for sql in (
            "DELETE FROM notes",
            "SELECT 1; DROP TABLE notes",
            "PRAGMA table_info(notes)",
            "INSERT INTO notes VALUES (99, 'x', 'x', 1, 1)",
        ):
            observation, is_error = self.toolkit.execute("query_database", {"sql": sql})
            self.assertTrue(is_error, sql)
            self.assertIn("错误", observation)

    def test_unknown_tool_and_bad_arguments(self) -> None:
        observation, is_error = self.toolkit.execute("nope", {})
        self.assertTrue(is_error)
        self.assertIn("未知工具", observation)

        observation, is_error = self.toolkit.execute("calculator", "{not json")
        self.assertTrue(is_error)
        self.assertIn("JSON", observation)

    def test_calculator_tool(self) -> None:
        observation, is_error = self.toolkit.execute(
            "calculator", {"expression": "7 + 3"}
        )
        self.assertFalse(is_error)
        self.assertIn("10", observation)


if __name__ == "__main__":
    unittest.main()
