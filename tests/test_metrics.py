"""请求指标测试。"""

from __future__ import annotations

import unittest

from kb_agent.metrics import Metrics


class MetricsTest(unittest.TestCase):
    def test_empty_summary(self) -> None:
        summary = Metrics().summary()
        self.assertEqual(summary["total_requests"], 0)
        self.assertEqual(summary["p95_ms"], 0.0)
        self.assertEqual(summary["error_rate"], 0.0)

    def test_percentiles_and_error_rate(self) -> None:
        metrics = Metrics()
        for latency in (100, 200, 300, 400, 500):
            metrics.record(latency, mode="rag", error=False)
        metrics.record(1000, mode="agent", error=True)

        summary = metrics.summary()
        self.assertEqual(summary["total_requests"], 6)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["error_rate"], 1 / 6)
        self.assertEqual(summary["p50_ms"], 300.0)
        self.assertEqual(summary["p95_ms"], 1000.0)
        self.assertEqual(summary["by_mode"]["rag"]["total"], 5)
        self.assertEqual(summary["by_mode"]["agent"]["errors"], 1)
        self.assertEqual(summary["by_mode"]["agent"]["p95_ms"], 1000.0)


if __name__ == "__main__":
    unittest.main()
