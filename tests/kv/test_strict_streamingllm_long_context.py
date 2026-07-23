from __future__ import annotations

import os
import tempfile
import unittest

from scripts.run_strict_streamingllm_long_context import _check_trace, _write_markdown


class StrictStreamingLongTraceTest(unittest.TestCase):
    def test_trace_validates_sink_recent_and_checkpointing(self):
        trace = [
            {
                "logical_position": 5,
                "physical_length_after": 6,
                "retained_positions": [0, 1, 2, 3, 4, 5],
                "sink_positions": [0, 1],
                "recent_positions": [2, 3, 4, 5],
                "position_metadata_synchronized": True,
                "evicted": 0,
            },
            {
                "logical_position": 6,
                "physical_length_after": 6,
                "retained_positions": [0, 1, 3, 4, 5, 6],
                "sink_positions": [0, 1],
                "recent_positions": [3, 4, 5, 6],
                "position_metadata_synchronized": True,
                "evicted": 1,
            },
        ]
        report, failures = _check_trace(trace, prompt_tokens=6, budget=6, sink_size=2, recent_size=4, generated_tokens=2)
        self.assertFalse(failures)
        self.assertEqual(report["checkpoints"][-1]["cache_length"], 6)

    def test_trace_rejects_missing_sink(self):
        trace = [{
            "logical_position": 6,
            "physical_length_after": 6,
            "retained_positions": [1, 2, 3, 4, 5, 6],
            "sink_positions": [0, 1],
            "recent_positions": [3, 4, 5, 6],
            "position_metadata_synchronized": True,
            "evicted": 1,
        }]
        _, failures = _check_trace(trace, prompt_tokens=6, budget=6, sink_size=2, recent_size=4, generated_tokens=1)
        self.assertTrue(any(item["error"] == "sink_missing" for item in failures))

    def test_markdown_writer_serializes_report_fields(self):
        report = {
            "status": "STREAMING_LONG_PASS",
            "prompt_tokens": 384,
            "generated_tokens": 128,
            "kv_budget": 48,
            "eviction_step_count": 467,
            "sink_retention_rate": 1.0,
            "recent_retention_rate": 1.0,
            "peak_cuda_allocated_mb": 12.5,
            "peak_cuda_reserved_mb": 16.0,
            "failed_items": [],
        }
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "report.md")
            _write_markdown(path, report)
            with open(path, "r", encoding="utf-8") as handle:
                self.assertIn("Status: **STREAMING_LONG_PASS**", handle.read())


if __name__ == "__main__":
    unittest.main()
