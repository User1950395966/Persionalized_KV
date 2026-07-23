from __future__ import annotations

import os
import tempfile
import unittest

from scripts.run_strict_kv_lamp_10sample import _artifact_path, _first_divergence, _manifest_hash, _metric_scores_equivalent, _parser_execution_succeeded, _prediction_validity_status, _mean, _scope_contexts, _write_markdown
from src.kv.strict_backend.readiness import StrictReadinessState, evaluate_readiness, normalize_readiness_state


class StrictLamp10SampleHelperTest(unittest.TestCase):
    def test_manifest_hash_ignores_embedded_hash(self):
        manifest = {"status": "READY", "tasks": {"LaMP-1": {"samples": []}}, "manifest_sha256": "stale"}
        first = _manifest_hash(manifest)
        manifest["manifest_sha256"] = first
        self.assertEqual(first, _manifest_hash(manifest))

    def test_first_divergence_is_tokenwise(self):
        self.assertIsNone(_first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(_first_divergence([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(_first_divergence([1, 2], [1, 2, 3]), 2)

    def test_score_mean_helper_for_h2o_reporting(self):
        self.assertEqual(_mean([0.25, 0.75]), 0.5)

    def test_metric_score_equivalence_preserves_explicitly_unavailable_scores(self):
        self.assertTrue(_metric_scores_equivalent(None, None))
        self.assertFalse(_metric_scores_equivalent(None, 0.0))
        self.assertFalse(_metric_scores_equivalent(0.0, None))
        self.assertTrue(_metric_scores_equivalent(0.3, 0.3))

    def test_unrecognized_label_is_not_a_parser_execution_failure(self):
        self.assertTrue(_parser_execution_succeeded({"parsed_prediction": "political controversy", "parse_status": "unrecognized_category"}))
        self.assertFalse(_parser_execution_succeeded({"parsed_prediction": "", "parse_status": "empty"}))

    def test_prediction_validity_distinguishes_invalid_and_incorrect(self):
        self.assertEqual(_prediction_validity_status("LaMP-2", "classification", "political controversy", "unrecognized_category", "politics"), "parsed_but_invalid_prediction")
        self.assertEqual(_prediction_validity_status("LaMP-2", "classification", "business", "valid_category", "politics"), "valid_but_incorrect_prediction")
        self.assertEqual(_prediction_validity_status("LaMP-2", "classification", "politics", "valid_category", "politics"), "valid_and_correct_prediction")
        self.assertEqual(_prediction_validity_status("LaMP-2", "classification", "", "parser_failure", "politics"), "parser_failure")

    def test_stage_c_scope_selects_one_fixed_task_method_shard(self):
        selected = [{"task": "LaMP-2", "prompt_method": "rag", "manifest_index": index} for index in range(10)]
        other = [{"task": "LaMP-1", "prompt_method": "rag", "manifest_index": index} for index in range(10)]
        cfg = {"max_samples_per_task": 10}
        shard = _scope_contexts(cfg, selected + other, "sanity", "LaMP-2", "rag")
        self.assertEqual(len(shard), 10)
        self.assertTrue(all(row["task"] == "LaMP-2" and row["prompt_method"] == "rag" for row in shard))

    def test_readiness_reaches_validation_not_paper_ready(self):
        state = evaluate_readiness(model_integrated=True, calibration_passed=True, micro_sanity_passed=True, lamp_10sample_sanity_passed=True)
        self.assertEqual(state, StrictReadinessState.READY_FOR_STRICT_VALIDATION)
        self.assertNotEqual(state, StrictReadinessState.STRICT_REPRODUCTION_READY)

    def test_legacy_readiness_maps_to_10sample_name(self):
        self.assertEqual(normalize_readiness_state("READY_FOR_LAMP10"), StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY)


    def test_markdown_writer_and_artifact_path_use_string_keys(self):
        context = {"task": "LaMP-2", "prompt_method": "rag"}
        self.assertEqual(_artifact_path("/tmp/run", context, "full_kv_strict_backend"), "/tmp/run/per_sample/LaMP-2/rag__full_kv_strict_backend.jsonl")
        with tempfile.TemporaryDirectory() as root:
            report = os.path.join(root, "strict_kv_lamp_10sample.md")
            _write_markdown(report, "dry-run", "READY_FOR_10SAMPLE_LAMP_SANITY", [], {"status": "PASS", "checks": []})
            with open(report, "r", encoding="utf-8") as handle:
                self.assertIn("Status: **PASS**", handle.read())


    def test_smoke_scope_keeps_fixed_base_and_adds_only_budget_probe(self):
        base = {"task": "LaMP-2", "prompt_method": "rag", "manifest_index": 0, "prompt_token_ids": list(range(24))}
        probe = {"task": "LaMP-2", "prompt_method": "rag", "manifest_index": 1, "prompt_token_ids": list(range(64))}
        cfg = {"smoke": {"task": "LaMP-2", "prompt_method": "rag", "manifest_index": 0}, "strict_backend": {"kv_budget": 48}}
        selected = _scope_contexts(cfg, [base, probe], "smoke")
        self.assertEqual([row["manifest_index"] for row in selected], [0, 1])
        self.assertEqual(selected[0]["smoke_role"], "base_manifest_sample")
        self.assertEqual(selected[1]["smoke_role"], "deterministic_eviction_probe")

    def test_smoke_pass_cannot_unlock_stage_c_before_validations(self):
        state = evaluate_readiness(
            model_integrated=True, calibration_passed=True, micro_sanity_passed=True,
            smoke_passed=True, h2o_sidechannel_status="RANK_EQUIVALENT", streaming_long_status="STREAMING_LONG_PASS",
        )
        self.assertEqual(state, StrictReadinessState.SMOKE_PASS)
        ready = evaluate_readiness(
            model_integrated=True, calibration_passed=True, micro_sanity_passed=True,
            smoke_passed=True, h2o_sidechannel_status="EVICTION_EQUIVALENT", streaming_long_status="STREAMING_LONG_PASS",
        )
        self.assertEqual(ready, StrictReadinessState.READY_FOR_STAGE_C_10SAMPLE_LAMP)


if __name__ == "__main__":
    unittest.main()
