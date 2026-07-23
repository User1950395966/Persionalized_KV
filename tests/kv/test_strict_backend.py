from __future__ import annotations

import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
    synchronized_gather_by_head,
)
from src.kv.strict_backend.calibration import (
    compare_generation_results,
    generate_original_sdpa,
    validate_calibration_report_schema,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.kv.strict_backend.readiness import StrictReadinessState, evaluate_readiness, normalize_readiness_state
from src.kv.strict_backend.score_collector import (
    aggregate_query_head_probabilities,
    collect_current_query_scores,
    query_head_to_kv_head_map,
)


class TinyTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt", truncation=False):
        words = text.split()
        ids = [3 + (sum(word.encode("utf-8")) % 57) for word in words] or [3]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in token_ids if not skip_special_tokens or token_id != 2)


def tiny_qwen():
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.set_attn_implementation("sdpa")
    return model


class StrictBackendTensorTest(unittest.TestCase):
    def test_gqa_query_head_mapping(self):
        self.assertEqual(query_head_to_kv_head_map(8, 2).tolist(), [0, 0, 0, 0, 1, 1, 1, 1])

    def test_score_aggregation_mean_avoids_group_scale(self):
        probabilities = torch.tensor([[[[0.8, 0.2]], [[0.6, 0.4]], [[0.1, 0.9]], [[0.3, 0.7]]]])
        grouped = aggregate_query_head_probabilities(probabilities, num_kv_heads=2, reduction="mean")
        expected = torch.tensor([[[[0.7, 0.3]], [[0.2, 0.8]]]])
        self.assertTrue(torch.allclose(grouped, expected))

    def test_current_query_collector_is_nonzero(self):
        query = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]], [[-1.0, 1.0]]]])
        key = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [-1.0, 1.0]]]])
        scores, summary = collect_current_query_scores(
            query,
            key,
            scaling=1.0,
            attention_mask=None,
        )
        self.assertEqual(tuple(scores.shape), (1, 2, 2))
        self.assertTrue(torch.all(scores > 0))
        self.assertGreater(summary.score_std, 0.0)

    def test_kv_score_position_synchronized_gather(self):
        key = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6, 1)
        value = key + 100
        score = torch.arange(12, dtype=torch.float32).reshape(2, 6)
        positions = torch.tensor([[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]])
        indices = torch.tensor([[0, 5, 3], [1, 4, 2]])
        new_key, new_value, new_score, new_positions = synchronized_gather_by_head(
            key, value, score, positions, indices
        )
        self.assertEqual(new_key[0, 0, :, 0].tolist(), [0.0, 5.0, 3.0])
        self.assertEqual(new_value[0, 1, :, 0].tolist(), [107.0, 110.0, 108.0])
        self.assertEqual(new_score[1].tolist(), [7.0, 10.0, 8.0])
        self.assertEqual(new_positions[1].tolist(), [11, 14, 12])


class StrictBackendQwenTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_qwen()
        self.tokenizer = TinyTokenizer()
        self.backend = StrictQwenGenerationBackend(self.model, self.tokenizer, max_new_tokens=3)

    def test_qwen_cache_shape_and_no_compression_identity(self):
        prompt = "one two three four five"
        full = self.backend.generate(prompt, FULL_KV_STRICT_BACKEND, kv_budget=16)
        streaming = self.backend.generate(
            prompt,
            STREAMINGLLM_STRICT_CANDIDATE,
            kv_budget=16,
            sink_size=2,
        )
        self.assertEqual(full.generated_token_ids, streaming.generated_token_ids)
        positions = streaming.cache_snapshot["logical_positions"]
        self.assertEqual(len(positions), 2)
        self.assertEqual(len(positions[0]), 2)
        self.assertEqual(streaming.cache_snapshot["layer_shapes"][0]["key"][:2], [1, 2])
        self.assertEqual(streaming.cache_snapshot["layer_shapes"][0]["key"][-1], 8)
        self.assertEqual(
            streaming.cache_snapshot["layer_shapes"][0]["key"],
            streaming.cache_snapshot["layer_shapes"][0]["value"],
        )
        self.assertLessEqual(streaming.cache_snapshot["retained_length"], 16)

    def test_streaming_rolling_positions_and_multi_eviction(self):
        prompt = "one two three four five six seven eight nine ten eleven twelve"
        result = self.backend.generate(
            prompt,
            STREAMINGLLM_STRICT_CANDIDATE,
            kv_budget=6,
            sink_size=2,
        )
        trace = result.cache_snapshot["position_trace"]
        self.assertGreater(result.cache_snapshot["eviction_step_count"], 1)
        self.assertTrue(all(row["physical_length_after"] <= 6 for row in trace))
        self.assertTrue(all(row["rope_position"] <= 5 for row in trace))
        self.assertEqual(result.policy_checks["sink_retention_rate"], 1.0)
        self.assertEqual(result.policy_checks["recent_retention_rate"], 1.0)

    def test_h2o_model_scores_and_multi_eviction(self):
        prompt = "one two three four five six seven eight nine ten eleven twelve"
        result = self.backend.generate(
            prompt,
            H2O_STRICT_CANDIDATE,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
        )
        self.assertTrue(result.policy_checks["attention_score_nonempty"])
        self.assertTrue(result.policy_checks["attention_score_nonzero"])
        self.assertTrue(result.policy_checks["attention_score_has_variance"])
        self.assertGreater(result.cache_snapshot["eviction_step_count"], 1)
        self.assertLessEqual(result.cache_snapshot["retained_length"], 6)

    def test_calibration_report_schema(self):
        prompt = "one two three four"
        original = generate_original_sdpa(
            self.model,
            self.tokenizer,
            prompt,
            max_new_tokens=3,
        )
        strict_full = self.backend.generate(prompt, FULL_KV_STRICT_BACKEND, kv_budget=16)
        report = compare_generation_results(original, strict_full, atol=1e-5, rtol=1e-5)
        validate_calibration_report_schema(report)
        self.assertIn(report["calibration_level"], {"LOGIT_ALLCLOSE", "TOKEN_EXACT"})

    def test_readiness_state_never_skips_10sample_lamp_sanity(self):
        self.assertEqual(
            evaluate_readiness(
                model_integrated=True,
                calibration_passed=True,
                micro_sanity_passed=True,
            ),
            StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY,
        )
        self.assertNotEqual(
            evaluate_readiness(
                model_integrated=True,
                calibration_passed=True,
                micro_sanity_passed=True,
            ),
            StrictReadinessState.STRICT_REPRODUCTION_READY,
        )


    def test_legacy_lamp10_state_maps_to_10sample_lamp_sanity(self):
        self.assertEqual(
            normalize_readiness_state("READY_FOR_LAMP10"),
            StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY,
        )


if __name__ == "__main__":
    unittest.main()
