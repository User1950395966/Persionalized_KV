from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.analyze_strict_kv_invalid_outputs import _retention_ratio_bucket, tree_fingerprint
from src.kv.diagnostics.invalid_outputs import (
    build_diagnostic_manifest,
    extract_invalid_cases,
    first_divergence,
    pair_records,
    reconstruct_metric_from_contributions,
    validate_root_cause,
)
from src.kv.diagnostics.regions import (
    PromptRegionMap,
    RegionSpan,
    build_prompt_region_map,
    protected_token_indices,
    reconstruct_h2o_event_trajectory,
    region_retention,
    validate_region_map,
)
from src.kv.strict_backend.cache_state import (
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.prompt_baselines.prompt_templates import build_instruction_prompt
from tests.kv.test_strict_backend import TinyTokenizer, tiny_qwen


class CharacterTokenizer:
    def __call__(self, text, truncation=False, return_offsets_mapping=False):
        value = {
            "input_ids": list(range(len(text))),
        }
        if return_offsets_mapping:
            value["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return value


def rendered(raw: str) -> str:
    return (
        "<|im_start|>system\nSystem.<|im_end|>\n"
        "<|im_start|>user\n"
        + raw
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def base_record(task, method, sample_id, policy, status="valid_and_correct_prediction"):
    return {
        "task": task,
        "prompt_method": method,
        "sample_id": sample_id,
        "sample_key": sample_id,
        "original_index": int(sample_id[-1]),
        "policy": policy,
        "prediction_validity_status": status,
        "parse_status": "ok",
        "metric_contribution": 1.0,
    }


class PromptRegionDiagnosticsTest(unittest.TestCase):
    def test_character_span_maps_to_nonoverlapping_token_spans(self):
        sample = {"query": "article: Example article", "profile": [{"output": "politics"}]}
        raw = build_instruction_prompt("LaMP-2", sample, {"lamp2_label_space": "news_categories"})
        text = rendered(raw)
        mapping = build_prompt_region_map(
            CharacterTokenizer(), text, raw, "LaMP-2", "no_profile", expected_token_ids=range(len(text))
        )
        self.assertEqual(len(mapping.prompt_token_ids), len(text))
        self.assertTrue(mapping.tokens_for("candidate_labels"))
        self.assertTrue(mapping.tokens_for("current_query"))
        self.assertTrue(mapping.tokens_for("output_format_instruction"))

    def test_region_overlap_or_gap_fails(self):
        invalid = PromptRegionMap(
            "ab",
            (1, 2),
            (
                RegionSpan("task_definition", 0, 1, 0, 1),
                RegionSpan("current_query", 0, 2, 0, 2),
            ),
            ("task_definition", "current_query"),
        )
        with self.assertRaises(ValueError):
            validate_region_map(invalid)

    def test_region_retention_counts_removed_positions(self):
        mapping = PromptRegionMap(
            "abcd",
            (1, 2, 3, 4),
            (
                RegionSpan("task_definition", 0, 2, 0, 2),
                RegionSpan("current_query", 2, 4, 2, 4),
            ),
            ("task_definition", "task_definition", "current_query", "current_query"),
        )
        detail = region_retention(mapping, [0, 2, 3])
        self.assertEqual(detail["task_definition"]["retention_ratio"], 0.5)
        self.assertEqual(detail["task_definition"]["removed_token_indices"], [1])
        self.assertTrue(detail["current_query"]["fully_retained"])

    def test_rating_space_detection(self):
        sample = {"query": "review: Fine but uneven", "profile": []}
        raw = build_instruction_prompt("LaMP-3", sample, {})
        mapping = build_prompt_region_map(CharacterTokenizer(), rendered(raw), raw, "LaMP-3", "no_profile")
        self.assertGreater(len(mapping.tokens_for("rating_range")), 0)

    def test_candidate_label_region_detection(self):
        sample = {
            "query": 'Question? [1]: "First paper" [2]: "Second paper"',
            "profile": [],
        }
        raw = build_instruction_prompt("LaMP-1", sample, {})
        mapping = build_prompt_region_map(CharacterTokenizer(), rendered(raw), raw, "LaMP-1", "no_profile")
        candidate_text = "".join(mapping.rendered_prompt[index] for index in mapping.tokens_for("candidate_labels"))
        self.assertIn("[1]", candidate_text)
        self.assertIn("[2]", candidate_text)


class InvalidCaseHelperTest(unittest.TestCase):
    def test_invalid_case_extraction_includes_null_metric(self):
        rows = [
            {"prediction_validity_status": "parsed_but_invalid_prediction", "metric_contribution": 0.0},
            {"prediction_validity_status": "valid_but_incorrect_prediction", "metric_contribution": None},
            {"prediction_validity_status": "valid_and_correct_prediction", "metric_contribution": 1.0},
        ]
        self.assertEqual(len(extract_invalid_cases(rows)), 2)

    def test_strict_full_compressed_pairing(self):
        rows = [
            base_record("LaMP-2", "rag", "110", "full_kv_strict_backend"),
            base_record("LaMP-2", "rag", "110", "h2o_strict_candidate"),
        ]
        paired = pair_records(rows)
        self.assertEqual(set(next(iter(paired.values()))), {"full_kv_strict_backend", "h2o_strict_candidate"})

    def test_first_divergence(self):
        self.assertEqual(first_divergence([1, 2], [1, 3]), 1)
        self.assertEqual(first_divergence([1], [1, 2]), 1)
        self.assertIsNone(first_divergence([1, 2], [1, 2]))

    def test_budget_sensitivity_bucket_boundaries(self):
        self.assertEqual(_retention_ratio_bucket(0.05), "<=5%")
        self.assertEqual(_retention_ratio_bucket(0.10), "5%-10%")
        self.assertEqual(_retention_ratio_bucket(0.20), "10%-20%")
        self.assertEqual(_retention_ratio_bucket(0.40), "20%-40%")
        self.assertEqual(_retention_ratio_bucket(0.41), ">40%")

    def test_root_cause_schema_requires_evidence(self):
        validate_root_cause({"primary_cause": "UNRESOLVED", "secondary_causes": [], "evidence": ["trace missing"]})
        with self.assertRaises(ValueError):
            validate_root_cause({"primary_cause": "UNRESOLVED", "secondary_causes": [], "evidence": []})

    def test_null_metric_reconstruction(self):
        self.assertIsNone(reconstruct_metric_from_contributions("LaMP-3", [{"metric_contribution": None}]))
        self.assertEqual(
            reconstruct_metric_from_contributions(
                "LaMP-3", [{"metric_contribution": None}, {"metric_contribution": 2.0}]
            ),
            2.0,
        )

    def test_source_tree_fingerprint_detects_no_mutation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "frozen.json"
            path.write_text("{}\n", encoding="utf-8")
            before = tree_fingerprint(Path(root))
            after = tree_fingerprint(Path(root))
            self.assertEqual(before["tree_sha256"], after["tree_sha256"])

    def test_diagnostic_manifest_is_deterministic(self):
        rows = []
        for task in ("LaMP-1", "LaMP-2", "LaMP-3"):
            for method in ("rag", "proper_style_pag"):
                for suffix in ("0", "1"):
                    sample_id = task[-1] + method[0] + suffix
                    rows.append(base_record(task, method, sample_id, "full_kv_strict_backend"))
                    rows.append(base_record(task, method, sample_id, "streamingllm_strict_candidate", "parsed_but_invalid_prediction"))
                    rows.append(base_record(task, method, sample_id, "h2o_strict_candidate"))
        first = build_diagnostic_manifest(rows)
        second = build_diagnostic_manifest(list(reversed(rows)))
        self.assertEqual(first, second)


class DiagnosticCacheModeTest(unittest.TestCase):
    def setUp(self):
        self.backend = StrictQwenGenerationBackend(
            tiny_qwen(), TinyTokenizer(), max_new_tokens=3, stop_on_eos=False
        )
        self.prompt = "one two three four five six seven eight nine ten eleven twelve"
        encoded = self.backend.tokenizer(self.prompt, return_tensors="pt", truncation=False)
        self.prompt_ids = encoded["input_ids"][0].tolist()

    def test_instruction_oracles_enforce_protected_positions(self):
        protected = [0, len(self.prompt_ids) - 2, len(self.prompt_ids) - 1]
        for base_policy, result_name in (
            (STREAMINGLLM_STRICT_CANDIDATE, "streamingllm_instruction_oracle"),
            (H2O_STRICT_CANDIDATE, "h2o_instruction_oracle"),
        ):
            result = self.backend.generate(
                self.prompt,
                base_policy,
                kv_budget=6,
                sink_size=2,
                heavy_budget=3,
                recent_budget=3,
                diagnostic_mode="instruction_oracle",
                protected_positions=protected,
                history_budget=3,
                record_retained_positions=True,
                result_policy_name=result_name,
                expected_prompt_token_ids=self.prompt_ids,
            )
            for layer in result.cache_snapshot["logical_positions"]:
                for head_positions in layer:
                    self.assertTrue(set(protected).issubset(head_positions))
            self.assertEqual(result.policy, result_name)
            self.assertTrue(result.policy_checks["diagnostic_only"])

    def test_phase_separation_modes_run_without_fallback(self):
        for base_policy in (STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE):
            for mode in ("decode_only", "prefill_only"):
                result = self.backend.generate(
                    self.prompt,
                    base_policy,
                    kv_budget=6,
                    sink_size=2,
                    heavy_budget=3,
                    recent_budget=3,
                    diagnostic_mode=mode,
                    record_retained_positions=True,
                    result_policy_name=f"{base_policy}_{mode}",
                )
                self.assertEqual(result.cache_snapshot["diagnostic"]["mode"], mode)
                self.assertTrue(all(row["position_metadata_synchronized"] for row in result.cache_snapshot["position_trace"] if "position_metadata_synchronized" in row))

    def test_h2o_event_log_is_compact_and_reconstructable(self):
        result = self.backend.generate(
            self.prompt,
            H2O_STRICT_CANDIDATE,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
            record_retained_positions=True,
        )
        events = result.cache_snapshot["h2o_retention_events"]
        self.assertTrue(events)
        self.assertIn("evicted_positions", events[0]["heads"][0])
        self.assertNotIn("retained_positions_by_layer_head", result.cache_snapshot["position_trace"][-1])
        token_count = len(self.prompt_ids)
        mapping = PromptRegionMap(
            self.prompt,
            tuple(self.prompt_ids),
            (RegionSpan("task_definition", 0, len(self.prompt), 0, token_count),),
            tuple("task_definition" for _ in range(token_count)),
        )
        trajectory = reconstruct_h2o_event_trajectory(
            mapping,
            events,
            result.cache_snapshot["logical_positions"],
            result.cache_snapshot["tokens_seen"],
        )
        self.assertTrue(trajectory["final_layout_verified"])
        self.assertIsNotNone(trajectory["generation_start_retention"])


if __name__ == "__main__":
    unittest.main()
