from __future__ import annotations

import unittest

import torch

from src.kv.h2o_prefill_core import (
    ONLINE_TOKENWISE_LEGACY,
    PAPER_STYLE_FULL_PROMPT,
    accumulate_prefill_query_row,
    select_heavy_recent_indices,
)
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    QwenStrictKVCache,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.kv.strict_backend.h2o_prefill_collector import chunked_prefill_attention_scores
from src.kv.strict_backend.h2o_prefill_reference import (
    explicit_prefill_attention_scores,
    reference_initial_keep_indices,
)
from src.kv.strict_backend.h2o_prefill_validation import _score_comparison
from src.kv.strict_backend.score_collector import collect_current_query_scores
from src.kv.strict_h2o import H2OStrictCandidate, StrictH2OIntegrationError
from scripts.run_h2o_paper_prefill_validation import _run_case
from tests.kv.test_strict_backend import TinyTokenizer, tiny_qwen


class H2OPrefillScoreTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.query = torch.randn(1, 4, 9, 8)
        self.key = torch.randn(1, 2, 9, 8)
        self.scaling = 8**-0.5

    def test_explicit_chunked_and_tokenwise_scores_match(self):
        reference = explicit_prefill_attention_scores(
            self.query,
            self.key,
            scaling=self.scaling,
            attention_mask=None,
        )
        for chunk_size in (1, 2, 4, 9, 16):
            candidate = chunked_prefill_attention_scores(
                self.query,
                self.key,
                scaling=self.scaling,
                attention_mask=None,
                query_chunk_size=chunk_size,
            )
            self.assertTrue(torch.allclose(candidate, reference, atol=1e-6, rtol=1e-6))

        cumulative = None
        for position in range(self.query.shape[2]):
            row, _ = collect_current_query_scores(
                self.query[:, :, position : position + 1],
                self.key[:, :, : position + 1],
                scaling=self.scaling,
                attention_mask=None,
            )
            cumulative = accumulate_prefill_query_row(
                cumulative,
                row,
                context=f"test/query={position}",
            )
        self.assertTrue(torch.allclose(cumulative, reference, atol=1e-6, rtol=1e-6))

    def test_padding_and_additive_masks_are_chunk_invariant(self):
        padding_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0]])
        reference = explicit_prefill_attention_scores(
            self.query,
            self.key,
            scaling=self.scaling,
            attention_mask=padding_mask,
        )
        candidate = chunked_prefill_attention_scores(
            self.query,
            self.key,
            scaling=self.scaling,
            attention_mask=padding_mask,
            query_chunk_size=3,
        )
        self.assertTrue(torch.allclose(candidate, reference, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.all(reference[..., 6:] == 0))

        additive = torch.zeros(1, 1, 9, 9)
        additive[..., :, 0] = torch.finfo(additive.dtype).min
        reference_additive = explicit_prefill_attention_scores(
            self.query,
            self.key,
            scaling=self.scaling,
            attention_mask=additive,
        )
        candidate_additive = chunked_prefill_attention_scores(
            self.query,
            self.key,
            scaling=self.scaling,
            attention_mask=additive,
            query_chunk_size=4,
        )
        self.assertTrue(torch.allclose(candidate_additive, reference_additive, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.all(reference_additive[..., 0] == 0))

    def test_invalid_gqa_mapping_fails_loudly(self):
        with self.assertRaises(ValueError):
            chunked_prefill_attention_scores(
                torch.randn(1, 3, 4, 8),
                torch.randn(1, 2, 4, 8),
                scaling=1.0,
                attention_mask=None,
                query_chunk_size=2,
            )


    def test_validation_uses_elementwise_relative_tolerance(self):
        reference = torch.tensor([120.0, 1.0, 0.0], dtype=torch.float32)
        candidate = reference + torch.tensor([7.0e-5, 5.0e-6, 5.0e-6])
        comparison = _score_comparison(
            candidate,
            reference,
            atol=1.0e-5,
            rtol=1.0e-5,
        )
        self.assertGreater(comparison["max_abs_score_error"], 1.0e-5)
        self.assertLessEqual(comparison["max_tolerance_ratio"], 1.0)
        self.assertTrue(comparison["score_allclose"])

    def test_long_chunked_scores_meet_elementwise_tolerance(self):
        torch.manual_seed(32)
        query = torch.randn(1, 8, 192, 16)
        key = torch.randn(1, 2, 192, 16)
        scaling = 16**-0.5
        reference = explicit_prefill_attention_scores(
            query,
            key,
            scaling=scaling,
            attention_mask=None,
        )
        for chunk_size in (1, 7, 16, 32):
            with self.subTest(chunk_size=chunk_size):
                candidate = chunked_prefill_attention_scores(
                    query,
                    key,
                    scaling=scaling,
                    attention_mask=None,
                    query_chunk_size=chunk_size,
                )
                for head in range(reference.shape[1]):
                    comparison = _score_comparison(
                        candidate[0, head],
                        reference[0, head],
                        atol=1.0e-5,
                        rtol=1.0e-5,
                    )
                    self.assertTrue(comparison["score_allclose"])
                    self.assertLessEqual(comparison["max_tolerance_ratio"], 1.0)


class H2OInitialSelectionTest(unittest.TestCase):
    def test_policy_and_independent_reference_select_exactly(self):
        scores = torch.tensor([
            [[9.0, 1.0, 7.0, 2.0, 0.5, 0.4, 0.3, 0.2]],
            [[1.0, 8.0, 2.0, 7.0, 0.5, 0.4, 0.3, 0.2]],
        ])
        policy = H2OStrictCandidate(
            num_layers=2,
            num_kv_heads=1,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
        )
        policy.initialize_prefill(scores)
        expected = reference_initial_keep_indices(
            scores,
            heavy_budget=3,
            recent_budget=3,
        )
        self.assertTrue(torch.equal(policy.retained_indices(), expected))
        self.assertNotEqual(expected[0, 0].tolist(), expected[1, 0].tolist())

    def test_equal_scores_have_explicit_deterministic_ties(self):
        selection = select_heavy_recent_indices(
            list(range(8)),
            torch.ones(8),
            heavy_count=3,
            recent_count=3,
            context="equal-score-test",
        )
        self.assertTrue(selection.tie_present)
        self.assertEqual(selection.heavy_local_indices, (0, 1, 2))
        self.assertEqual(selection.recent_local_indices, (5, 6, 7))
        self.assertEqual(len(set(selection.keep_local_indices)), 6)

    def test_zero_heavy_and_zero_recent_boundaries(self):
        scores = torch.arange(1, 9, dtype=torch.float32)
        recent_only = select_heavy_recent_indices(
            list(range(8)), scores, heavy_count=0, recent_count=4, context="recent-only"
        )
        self.assertEqual(recent_only.keep_local_indices, (4, 5, 6, 7))
        heavy_only = select_heavy_recent_indices(
            list(range(8)), scores, heavy_count=4, recent_count=0, context="heavy-only"
        )
        self.assertEqual(heavy_only.keep_local_indices, (4, 5, 6, 7))

    def test_prefill_boundaries_and_single_initialization(self):
        for prompt_length in (5, 6, 7, 20):
            with self.subTest(prompt_length=prompt_length):
                policy = H2OStrictCandidate(1, 1, kv_budget=6)
                scores = torch.arange(prompt_length, 0, -1, dtype=torch.float32).reshape(1, 1, -1)
                policy.initialize_prefill(scores)
                self.assertEqual(policy.retained_indices().shape[-1], min(prompt_length, 6))
                self.assertEqual(policy.validate_state()["status"], "PASS")
                with self.assertRaises(StrictH2OIntegrationError):
                    policy.initialize_prefill(scores)

    def test_zero_and_non_finite_scores_fail_loudly(self):
        policy = H2OStrictCandidate(1, 1, kv_budget=6)
        with self.assertRaises(StrictH2OIntegrationError):
            policy.initialize_prefill(torch.zeros(1, 1, 7))
        bad = torch.ones(1, 1, 7)
        bad[..., 2] = float("nan")
        with self.assertRaises(StrictH2OIntegrationError):
            policy.initialize_prefill(bad)


class H2OPaperPrefillIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_qwen()
        self.tokenizer = TinyTokenizer()
        self.backend = StrictQwenGenerationBackend(
            self.model,
            self.tokenizer,
            max_new_tokens=3,
            stop_on_eos=False,
        )

    def test_no_compression_is_token_and_logit_exact(self):
        prompt = "one two three"
        full = self.backend.generate(prompt, FULL_KV_STRICT_BACKEND, kv_budget=16)
        h2o = self.backend.generate(
            prompt,
            H2O_STRICT_CANDIDATE,
            kv_budget=8,
            heavy_budget=4,
            recent_budget=4,
        )
        self.assertEqual(full.generated_token_ids, h2o.generated_token_ids)
        for full_logits, h2o_logits in zip(full.step_logits, h2o.step_logits):
            self.assertTrue(torch.equal(full_logits, h2o_logits))
        self.assertEqual(h2o.cache_snapshot["eviction_count"], 0)
        self.assertTrue(h2o.policy_checks["paper_style_prefill_valid"])

    def test_initial_selection_waits_for_complete_prompt(self):
        prompt = "one two three four five six seven"
        result = self.backend.generate(
            prompt,
            H2O_STRICT_CANDIDATE,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
            record_retained_positions=True,
        )
        prompt_trace = result.cache_snapshot["position_trace"][:7]
        self.assertTrue(all(row["evicted"] == 0 for row in prompt_trace[:-1]))
        self.assertEqual(prompt_trace[-1]["logical_position"], 6)
        self.assertEqual(prompt_trace[-1]["evicted"], 1)
        self.assertTrue(prompt_trace[-1]["h2o_initial_selection"])
        self.assertEqual(result.cache_snapshot["h2o_prefill"]["initial_selection_count"], 1)
        self.assertEqual(result.cache_snapshot["h2o_prefill"]["initial_pruning_count"], 1)

    def test_initial_and_decode_evictions_are_separate(self):
        prompt = "one two three four five six seven eight nine ten eleven twelve"
        result = self.backend.generate(
            prompt,
            H2O_STRICT_CANDIDATE,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
            record_retained_positions=True,
        )
        initial_events = [
            event for event in result.cache_snapshot["h2o_retention_events"]
            if event["phase"] == "initial_prefill_selection"
        ]
        decode_events = [
            event for event in result.cache_snapshot["h2o_retention_events"]
            if event["phase"] == "decode_recurrent_selection"
        ]
        self.assertEqual(len(initial_events), 1)
        self.assertGreaterEqual(len(decode_events), 1)
        self.assertTrue(result.policy_checks["paper_style_prefill_valid"])
        self.assertFalse(result.policy_checks["h2o_prefill_fallback_used"])

    def test_prefill_mode_and_legacy_guards(self):
        config = self.model.config
        with self.assertRaises(ValueError):
            QwenStrictKVCache(
                config,
                H2O_STRICT_CANDIDATE,
                kv_budget=6,
                heavy_budget=3,
                recent_budget=3,
                prompt_length=7,
            )
        with self.assertRaises(RuntimeError):
            QwenStrictKVCache(
                config,
                H2O_STRICT_CANDIDATE,
                kv_budget=6,
                heavy_budget=3,
                recent_budget=3,
                prompt_length=7,
                h2o_prefill_mode=ONLINE_TOKENWISE_LEGACY,
            )
        with self.assertRaises(RuntimeError):
            self.backend.generate(
                "one two three four five six seven",
                H2O_STRICT_CANDIDATE,
                kv_budget=6,
                heavy_budget=3,
                recent_budget=3,
                h2o_prefill_mode=ONLINE_TOKENWISE_LEGACY,
                allow_legacy_h2o_prefill=True,
            )

    def test_budget_minus_one_equal_and_plus_one_boundaries(self):
        backend = StrictQwenGenerationBackend(
            self.model,
            self.tokenizer,
            max_new_tokens=1,
            stop_on_eos=False,
        )
        prompts = {
            5: "one two three four five",
            6: "one two three four five six",
            7: "one two three four five six seven",
        }
        for prompt_length, prompt in prompts.items():
            with self.subTest(prompt_length=prompt_length):
                result = backend.generate(
                    prompt,
                    H2O_STRICT_CANDIDATE,
                    kv_budget=6,
                    heavy_budget=3,
                    recent_budget=3,
                )
                prompt_trace = result.cache_snapshot["position_trace"][:prompt_length]
                expected_evictions = max(0, prompt_length - 6)
                self.assertTrue(all(row["evicted"] == 0 for row in prompt_trace[:-1]))
                self.assertEqual(prompt_trace[-1]["evicted"], expected_evictions)
                self.assertEqual(
                    result.cache_snapshot["h2o_prefill"]["initial_pruning_count"],
                    int(expected_evictions > 0),
                )

    def test_validation_capture_matches_reference_on_tiny_qwen(self):
        case, _ = _run_case(
            self.model,
            {"name": "tiny_boundary", "prompt_tokens": 7},
            {"kv_budget": 6, "heavy_budget": 3, "recent_budget": 3},
            {
                "query_chunk_sizes": [1, 2, 4],
                "score_atol": 1e-6,
                "score_rtol": 1e-6,
                "decode_steps": 2,
            },
        )
        self.assertTrue(case["score_allclose"])
        self.assertTrue(case["topk_exact"])
        self.assertTrue(case["initial_selection_exact"])
        self.assertTrue(case["chunk_size_invariant"])
        self.assertTrue(case["decode"]["eviction_indices_exact_match"])

    def test_default_mode_is_paper_style(self):
        result = self.backend.generate(
            "one two three four five six seven",
            H2O_STRICT_CANDIDATE,
            kv_budget=6,
            heavy_budget=3,
            recent_budget=3,
        )
        self.assertEqual(result.cache_snapshot["h2o_prefill"]["mode"], PAPER_STYLE_FULL_PROMPT)


if __name__ == "__main__":
    unittest.main()
