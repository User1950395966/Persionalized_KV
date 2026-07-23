from __future__ import annotations

import unittest

import torch

from src.kv import build_kv_policy, kv_policy_metadata
from src.kv.strict_h2o import (
    H2OStrictCandidate,
    StrictH2OIntegrationError,
    gather_kv_by_head,
)


def _prefill_scores() -> torch.Tensor:
    return torch.tensor([
        [
            [9.0, 8.0, 7.0, 1.0, 0.5, 0.3, 0.2, 0.1],
            [1.0, 9.0, 2.0, 8.0, 7.0, 0.3, 0.2, 0.1],
        ],
        [
            [7.0, 1.0, 9.0, 2.0, 8.0, 0.3, 0.2, 0.1],
            [1.0, 2.0, 3.0, 9.0, 8.0, 0.3, 0.2, 0.1],
        ],
    ])


class H2OStrictCandidateTest(unittest.TestCase):
    def setUp(self):
        self.policy = H2OStrictCandidate(
            num_layers=2,
            num_kv_heads=2,
            kv_budget=6,
        )

    def test_prefill_selects_independently_by_layer_and_head(self):
        self.policy.initialize_prefill(_prefill_scores())
        indices = self.policy.retained_indices()
        self.assertEqual(indices[0, 0].tolist(), [0, 1, 2, 5, 6, 7])
        self.assertEqual(indices[0, 1].tolist(), [1, 3, 4, 5, 6, 7])
        self.assertEqual(indices[1, 0].tolist(), [0, 2, 4, 5, 6, 7])
        self.assertEqual(indices[1, 1].tolist(), [2, 3, 4, 5, 6, 7])
        self.assertEqual(self.policy.validate_state()["status"], "PASS")

    def test_decode_retains_recent_and_evicts_one_per_head(self):
        self.policy.initialize_prefill(_prefill_scores())
        decode_scores = torch.tensor([
            [[0.4, 0.3, 0.2, 0.1, 0.08, 0.06, 0.05], [0.2, 0.5, 0.3, 0.1, 0.08, 0.06, 0.05]],
            [[0.3, 0.2, 0.6, 0.1, 0.08, 0.06, 0.05], [0.2, 0.3, 0.5, 0.1, 0.08, 0.06, 0.05]],
        ])
        before = self.policy.retained_indices().clone()
        self.policy.update_from_decode_scores(8, decode_scores)
        after = self.policy.retained_indices()
        for layer in range(2):
            for head in range(2):
                self.assertEqual(after[layer, head, -3:].tolist(), [6, 7, 8])
                changed = set(before[layer, head].tolist() + [8]) - set(after[layer, head].tolist())
                self.assertEqual(len(changed), 1)
        self.assertEqual(self.policy.validate_state()["status"], "PASS")

    def test_rejects_zero_or_full_matrix_attention_input(self):
        with self.assertRaises(StrictH2OIntegrationError):
            self.policy.initialize_prefill(torch.zeros(2, 2, 8))
        with self.assertRaises(StrictH2OIntegrationError):
            self.policy.initialize_prefill(torch.ones(2, 2, 8, 8))

    def test_per_head_gather_uses_distinct_indices(self):
        key = torch.arange(10, dtype=torch.float32).reshape(1, 2, 5, 1)
        value = key + 100.0
        indices = torch.tensor([[0, 4], [1, 3]], dtype=torch.long)
        gathered_key, gathered_value = gather_kv_by_head(key, value, indices)
        self.assertEqual(gathered_key[0, 0, :, 0].tolist(), [0.0, 4.0])
        self.assertEqual(gathered_key[0, 1, :, 0].tolist(), [6.0, 8.0])
        self.assertEqual(gathered_value[0, 1, :, 0].tolist(), [106.0, 108.0])

    def test_missing_runtime_capability_fails_loudly(self):
        with self.assertRaises(StrictH2OIntegrationError):
            self.policy.assert_runtime_capabilities(
                reduced_attention_collector=True,
                per_head_cache_gather=True,
                monotonic_absolute_positions=True,
                same_backend_fullkv_reference=False,
                custom_generation_loop=True,
            )

    def test_registry_does_not_enable_paper_final_name(self):
        candidate = build_kv_policy(
            "h2o_strict_candidate",
            {"num_layers": 2, "num_kv_heads": 2, "kv_budget": 6},
        )
        self.assertIsInstance(candidate, H2OStrictCandidate)
        self.assertEqual(candidate.prefill_mode, "paper_style_full_prompt")
        with self.assertRaises(ValueError):
            build_kv_policy(
                "h2o_strict_candidate",
                {
                    "num_layers": 2,
                    "num_kv_heads": 2,
                    "kv_budget": 6,
                    "h2o_prefill_mode": "online_tokenwise_legacy",
                },
            )
        self.assertEqual(kv_policy_metadata("h2o_shared")["status"], "approximate")
        with self.assertRaises(ValueError):
            build_kv_policy(
                "strict_h2o",
                {"num_layers": 2, "num_kv_heads": 2, "kv_budget": 6},
            )


if __name__ == "__main__":
    unittest.main()
