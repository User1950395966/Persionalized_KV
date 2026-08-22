import unittest

from src.kv_innovation.analysis.outcome_association import (
    bootstrap_group_difference,
    invalid_comparison_table,
    paired_policy_difference_table,
    quality_association_table,
    spearman,
)
from scripts.stage_c.run_stage_c0_offline import metric_preservation_delta, text_sha256


class OutcomeAssociationTests(unittest.TestCase):
  def test_spearman_monotonic(self):
    self.assertEqual(spearman([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
    self.assertEqual(spearman([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)


  def test_bootstrap_is_context_level_and_deterministic(self):
    rows = [
        {"value": 0.9, "group": True},
        {"value": 0.8, "group": True},
        {"value": 0.2, "group": False},
        {"value": 0.3, "group": False},
    ]
    first = bootstrap_group_difference(rows, "value", "group", True, "fixed", replicates=100)
    second = bootstrap_group_difference(rows, "value", "group", True, "fixed", replicates=100)
    self.assertEqual(first, second)
    self.assertAlmostEqual(first[0], 0.6)


  def test_paired_policy_difference_keeps_context_as_unit(self):
    rows = []
    for sample, h2o, streaming in (("a", 0.8, 0.5), ("b", 0.6, 0.4)):
        for policy, value in (("h2o_strict_candidate", h2o), ("streamingllm_strict_candidate", streaming)):
            rows.append({
                "task": "LaMP-1", "prompt_method": "rag", "sample_id": sample,
                "kv_budget": 96, "region": "CURRENT_QUERY", "policy": policy,
                "compression_stratum": "ACTUALLY_COMPRESSED", "region_retention_ratio": value,
                "region_mean_layout_coverage": value,
                "prediction_exact_match_to_strict_full": policy == "h2o_strict_candidate",
            })
    result = paired_policy_difference_table(rows)
    self.assertEqual(result[0]["paired_context_count"], 2)
    self.assertAlmostEqual(result[0]["mean_h2o_minus_streaming_retention"], 0.25)

  def test_missing_metric_contribution_is_not_imputed(self):
    strict = {"metric_contribution": 1.0}
    compressed = {"metric_contribution": None, "metric_direction": "higher_is_better"}
    self.assertIsNone(metric_preservation_delta(strict, compressed))

  def test_stage_b1r_text_hash_is_raw_utf8_not_canonical_json(self):
    self.assertEqual(text_sha256("prompt"), "cf07194ee232eb531e15f690000d19846dea69cf05504782658afcfacb9228a2")

  def test_association_tables_flag_small_outcome_groups(self):
    base = {
        "task": "LaMP-3", "prompt_method": "rag", "policy": "streamingllm_strict_candidate",
        "kv_budget": 96, "region": "OUTPUT_CONSTRAINT", "compression_stratum": "ACTUALLY_COMPRESSED",
        "region_retention_ratio": 0.5, "metric_preservation_delta": 0.0,
    }
    rows = []
    for index in range(12):
        rows.append({
            **base,
            "prediction_exact_match_to_strict_full": index == 0,
            "prediction_validity_status": "parsed_but_invalid_prediction" if index == 0 else "valid_prediction",
        })
    self.assertEqual(quality_association_table(rows)[0]["power_status"], "UNDERPOWERED")
    self.assertEqual(invalid_comparison_table(rows)[0]["power_status"], "UNDERPOWERED")
