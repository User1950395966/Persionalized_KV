"""Offline telemetry classification tests for Stage A."""

from __future__ import annotations

import unittest

from scripts.run_stage_a_pilot_seal import compression_status


class CompressionClassificationTest(unittest.TestCase):
    def test_h2o_full_prompt_scoring_without_pruning_is_no_compression(self):
        record = {
            "policy": "h2o_strict_candidate", "budget": 384, "prompt_token_count": 362,
            "generated_token_count": 2,
            "cache": {"prefill_cache_length": 362, "final_cache_length": 363,
                      "initial_prefill_selection_count": 1, "initial_prefill_pruning_count": 0,
                      "decode_recurrent_selection_count": 0, "total_eviction_count": 0,
                      "first_eviction_stage": None},
        }
        outcome = compression_status(record)
        self.assertFalse(outcome["prefill_compressed"])
        self.assertFalse(outcome["decode_compressed"])
        self.assertTrue(outcome["no_compression"])

    def test_prefill_cache_shrink_is_actual_compression(self):
        record = {"policy": "streamingllm_strict_candidate", "budget": 96, "prompt_token_count": 531,
                  "generated_token_count": 6, "cache": {"prefill_cache_length": 96, "final_cache_length": 96,
                  "initial_prefill_selection_count": 0, "decode_recurrent_selection_count": 5,
                  "total_eviction_count": 440, "first_eviction_stage": "prefill"}}
        outcome = compression_status(record)
        self.assertTrue(outcome["prefill_compressed"])
        self.assertTrue(outcome["ever_compressed"])

    def test_decode_eviction_is_actual_compression(self):
        record = {"policy": "streamingllm_strict_candidate", "budget": 384, "prompt_token_count": 300,
                  "generated_token_count": 100, "cache": {"prefill_cache_length": 300, "final_cache_length": 384,
                  "initial_prefill_selection_count": 0, "decode_recurrent_selection_count": 16,
                  "total_eviction_count": 16, "first_eviction_stage": "decode"}}
        outcome = compression_status(record)
        self.assertFalse(outcome["prefill_compressed"])
        self.assertTrue(outcome["decode_compressed"])
        self.assertTrue(outcome["ever_compressed"])


if __name__ == "__main__":
    unittest.main()
