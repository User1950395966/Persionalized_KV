from __future__ import annotations

import unittest

from src.kv import build_kv_policy, kv_policy_metadata
from src.kv.strict_streamingllm import (
    StreamingLLMStrictCandidate,
    StrictStreamingLLMIntegrationError,
)


class StreamingLLMStrictCandidateTest(unittest.TestCase):
    def setUp(self):
        self.policy = StreamingLLMStrictCandidate(kv_budget=8, sink_size=2)

    def test_below_budget_retains_full_cache(self):
        plan = self.policy.plan(6)
        self.assertEqual(plan.source_indices, tuple(range(6)))
        self.assertEqual(plan.target_position_ids, tuple(range(6)))
        self.assertEqual(plan.next_query_position, 6)

    def test_long_prompt_retains_sinks_and_recent_tokens(self):
        plan = self.policy.plan(20)
        self.assertEqual(plan.source_indices, (0, 1, 14, 15, 16, 17, 18, 19))
        self.assertEqual(plan.target_position_ids, tuple(range(8)))
        self.assertEqual(plan.next_query_position, 8)

    def test_repeated_rolls_preserve_invariants(self):
        for total_seen in range(9, 40):
            plan = self.policy.plan(total_seen)
            self.assertEqual(plan.retained_length, 8)
            self.assertEqual(plan.source_indices[:2], (0, 1))
            self.assertEqual(plan.source_indices[-6:], tuple(range(total_seen - 6, total_seen)))
            self.assertEqual(plan.target_position_ids, tuple(range(8)))

    def test_missing_strict_runtime_capability_fails_loudly(self):
        with self.assertRaises(StrictStreamingLLMIntegrationError):
            self.policy.assert_runtime_capabilities(
                pre_rope_key_cache=False,
                rolling_rope_reapplication=True,
                explicit_cache_relative_positions=True,
                custom_generation_loop=True,
            )

    def test_generic_cache_path_is_disabled(self):
        with self.assertRaises(StrictStreamingLLMIntegrationError):
            self.policy.compress_prefill(None)

    def test_registry_does_not_enable_paper_final_name(self):
        candidate = build_kv_policy(
            "streamingllm_strict_candidate",
            {"kv_budget": 8, "sink_size": 2},
        )
        self.assertIsInstance(candidate, StreamingLLMStrictCandidate)
        self.assertEqual(kv_policy_metadata("streamingllm_approx")["status"], "approximate")
        with self.assertRaises(ValueError):
            build_kv_policy("strict_streamingllm", {"kv_budget": 8, "sink_size": 2})


if __name__ == "__main__":
    unittest.main()
