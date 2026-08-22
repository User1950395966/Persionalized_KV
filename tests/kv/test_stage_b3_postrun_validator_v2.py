"""Synthetic semantic tests for the Stage B.3 v2 post-run validator."""
from __future__ import annotations

import unittest

from src.stage_b3.postrun_validator_v2 import _h2o_telemetry_counts, jsonl_line_sha256, validate_h2o_record


def h2o_record(*, compressed=True, heavy=True, cache=True, score=True, prefill=True, budget=384, shared_prefill=False):
    return {
        "policy_name": "h2o_strict_candidate",
        "kv_budget": budget,
        "shared_prefill": shared_prefill,
        "prefill_mode": "paper_style_full_prompt" if prefill else "legacy",
        "policy_checks": {
            "compression_triggered": compressed,
            "eviction_count": 3 if compressed is True else 0,
            "heavy_selection_not_zero_tie": heavy,
            "cache_length_within_budget": cache,
            "attention_score_nonempty": score,
            "attention_score_finite": score,
            "attention_score_nonzero": score,
            "attention_score_has_variance": score,
            "paper_style_prefill_valid": prefill,
            "h2o_prefill_fallback_used": False,
            "h2o_prefill_mode": "paper_style_full_prompt" if prefill else "legacy",
        },
    }


class StageB3PostrunValidatorV2Tests(unittest.TestCase):
    def test_compressed_h2o_requires_heavy_guard(self):
        self.assertEqual(validate_h2o_record(h2o_record(compressed=True, heavy=True)), [])
        self.assertIn("h2o_heavy_selection_invariant", validate_h2o_record(h2o_record(compressed=True, heavy=False)))

    def test_no_compression_exempts_only_heavy_guard(self):
        self.assertEqual(validate_h2o_record(h2o_record(compressed=False, heavy=False)), [])
        self.assertEqual(validate_h2o_record(h2o_record(compressed=False, heavy=True)), [])

    def test_telemetry_fails_closed_when_missing_or_invalid(self):
        for value in (None, "false", 0):
            record = h2o_record(compressed=False)
            record["policy_checks"]["compression_triggered"] = value
            self.assertIn("telemetry_schema_error", validate_h2o_record(record))
        record = h2o_record(compressed=False)
        record["policy_checks"].pop("compression_triggered")
        self.assertIn("telemetry_schema_error", validate_h2o_record(record))
        record = h2o_record(compressed=False)
        record["policy_checks"]["eviction_count"] = 7
        self.assertIn("telemetry_schema_error", validate_h2o_record(record))

    def test_no_compression_does_not_exempt_other_invariants(self):
        self.assertIn("h2o_cache_invariant", validate_h2o_record(h2o_record(compressed=False, cache=False)))
        self.assertIn("h2o_base_score_invariant", validate_h2o_record(h2o_record(compressed=False, score=False)))
        self.assertIn("h2o_prefill_mode_invariant", validate_h2o_record(h2o_record(compressed=False, prefill=False)))
        self.assertIn("h2o_kv_budget_invariant", validate_h2o_record(h2o_record(compressed=False, budget=192)))

    def test_job4967_sanitized_telemetry_regression(self):
        rows = [h2o_record(compressed=True, heavy=True) for _ in range(34)]
        rows += [h2o_record(compressed=False, heavy=True) for _ in range(11)]
        rows += [h2o_record(compressed=False, heavy=False) for _ in range(15)]
        self.assertTrue(all(not validate_h2o_record(row) for row in rows))
        self.assertEqual(_h2o_telemetry_counts(rows), {
            "actually_compressed": 34,
            "no_compression": 26,
            "heavy_guard_false_compressed": 0,
            "heavy_guard_false_no_compression": 15,
            "telemetry_schema_violations": 0,
        })

    def test_parsed_invalid_is_quality_not_infrastructure_failure(self):
        record = h2o_record(compressed=False, heavy=False)
        record.update({"parser_execution_status": "PASS", "prediction_validity_status": "parsed_but_invalid_prediction"})
        self.assertEqual(validate_h2o_record(record), [])
        self.assertEqual(record["parser_execution_status"], "PASS")

    def test_jsonl_hash_uses_content_not_transport_newline(self):
        self.assertEqual(jsonl_line_sha256(b'{"a":1}\n'), jsonl_line_sha256(b'{"a":1}'))


if __name__ == "__main__":
    unittest.main()
