from __future__ import annotations

import os
import tempfile
import unittest

import torch

from scripts.run_h2o_sidechannel_validation import _write_markdown

from src.kv.strict_backend.score_collector import collect_current_query_scores
from src.kv.strict_backend.sidechannel_validation import ReferenceH2OTracker, explicit_current_query_scores, score_metrics


class H2OSideChannelReferenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.query = torch.randn(1, 4, 1, 3, dtype=torch.float32)
        self.key = torch.randn(1, 2, 5, 3, dtype=torch.float32)

    def test_float_reference_matches_production_collector(self):
        candidate, _ = collect_current_query_scores(self.query, self.key, scaling=0.5, attention_mask=None)
        reference = explicit_current_query_scores(self.query, self.key, scaling=0.5, attention_mask=None)
        self.assertTrue(torch.allclose(candidate, reference, atol=1e-6, rtol=1e-6))
        self.assertLessEqual(score_metrics(candidate, reference)["max_abs_score_error"], 1e-6)

    def test_invalid_mask_position_is_zero_for_both_paths(self):
        mask = torch.zeros(1, 1, 1, 5, dtype=torch.float32)
        mask[..., 0] = torch.finfo(mask.dtype).min
        candidate, _ = collect_current_query_scores(self.query, self.key, scaling=0.5, attention_mask=mask)
        reference = explicit_current_query_scores(self.query, self.key, scaling=0.5, attention_mask=mask)
        self.assertTrue(torch.all(candidate[..., 0] == 0))
        self.assertTrue(torch.all(reference[..., 0] == 0))
        self.assertTrue(torch.allclose(candidate, reference, atol=1e-6, rtol=1e-6))

    def test_reference_tracker_uses_deterministic_eviction_ties(self):
        tracker = ReferenceH2OTracker(num_layers=1, num_kv_heads=1, heavy_budget=2, recent_budget=2)
        positions = torch.tensor([[[0]]])
        tracker.update(0, torch.tensor([[[1.0]]]), positions)
        for position in range(1, 5):
            current = torch.tensor([[[*tracker.states[0][0].positions, position]]])
            scores = torch.ones(1, 1, current.shape[-1])
            tracker.update(position, scores, current)
        self.assertEqual(tracker.indices()[0, 0].tolist(), [0, 1, 3, 4])

    def test_markdown_writer_serializes_report_fields(self):
        report = {
            "status": "SCORE_ALLCLOSE",
            "stage_c_eligible": True,
            "prompt_tokens": 64,
            "decode_steps": 4,
            "aggregate": {
                "max_abs_score_error": 0.0,
                "mean_abs_score_error": 0.0,
                "min_pearson": 1.0,
                "min_spearman": 1.0,
                "min_topk_overlap": 1.0,
                "eviction_indices_exact_match_rate": 1.0,
                "tie_breaking": "descending_score_then_local_cache_index",
            },
            "failed_items": [],
        }
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "report.md")
            _write_markdown(path, report)
            with open(path, "r", encoding="utf-8") as handle:
                self.assertIn("Status: **SCORE_ALLCLOSE**", handle.read())


if __name__ == "__main__":
    unittest.main()
