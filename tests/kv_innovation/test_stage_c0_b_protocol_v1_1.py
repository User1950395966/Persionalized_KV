import hashlib
import inspect
import math
from pathlib import Path
import unittest

import torch

from src.kv_innovation.analysis.stage_c0_b import (
    ANCHOR_AGGREGATION_PRIMARY,
    ANCHOR_AGGREGATION_SENSITIVITY_A,
    ANCHOR_AGGREGATION_SENSITIVITY_B,
    QK_PRIMARY_SPACE,
    QK_SENSITIVITY_SPACE,
    aggregate_anchor_token_scores,
    deterministic_matched_token_sample,
    effective_page_fraction,
    fixed_layer_blocks,
    matched_anchor_token_indices,
    normalized_entropy,
    regroup_base_page_bounds,
    shared_generation_boundary_position,
    softmax_page_mass,
    top_fraction_indices,
    validate_gqa_mapping,
)
from src.kv_innovation.diagnostics.rope_v1_1 import apply_qwen_rope, relocate_anchor_q_post_rope


ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "outputs/stage_c0_b_protocol_freeze_20260811_021020"


class StageC0BProtocolV11Test(unittest.TestCase):
    def test_shared_generation_boundary_position(self):
        self.assertEqual(shared_generation_boundary_position(1), 1)
        self.assertEqual(shared_generation_boundary_position(507), 507)
        self.assertEqual(shared_generation_boundary_position(32768), 32768)
        self.assertEqual(shared_generation_boundary_position(507, 13), 520)

    def test_post_rope_anchor_relocation_math(self):
        q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0]]]])
        cos = torch.zeros((1, 1, 1, 4))
        sin = torch.ones((1, 1, 1, 4))
        expected = torch.tensor([[[[-3.0, -4.0, 1.0, 2.0], [-4.0, -3.0, 2.0, 1.0]]]])
        self.assertTrue(torch.equal(relocate_anchor_q_post_rope(q, cos, sin), expected))
        self.assertTrue(torch.equal(apply_qwen_rope(q, cos, sin), expected))

    def test_pre_rope_sensitivity_contract(self):
        self.assertEqual(QK_PRIMARY_SPACE, "POST_ROPE_SHARED_GENERATION_BOUNDARY")
        self.assertEqual(QK_SENSITIVITY_SPACE, "PRE_ROPE_POSITION_FREE")

    def test_anchor_max_aggregation(self):
        self.assertEqual(
            aggregate_anchor_token_scores([[1, 4], [3, 2]], ANCHOR_AGGREGATION_PRIMARY), [3, 4]
        )

    def test_anchor_mean_aggregation(self):
        self.assertEqual(
            aggregate_anchor_token_scores([[1, 4], [3, 2]], ANCHOR_AGGREGATION_SENSITIVITY_A), [2, 3]
        )

    def test_matched_anchor_token_sampling(self):
        pair = matched_anchor_token_indices([10, 20, 30, 40, 50], [2, 4, 6])
        self.assertEqual(pair["matched_token_count"], 3)
        self.assertEqual(pair["left_token_indices"], [10, 30, 50])
        self.assertEqual(pair["right_token_indices"], [2, 4, 6])
        self.assertEqual(deterministic_matched_token_sample([10, 20, 30, 40], 1), [20])
        self.assertEqual(
            aggregate_anchor_token_scores([[1, 4], [3, 2]], ANCHOR_AGGREGATION_SENSITIVITY_B), [3, 4]
        )

    def test_anchor_length_control_is_deterministic(self):
        expected = deterministic_matched_token_sample(list(range(17)), 6)
        for _ in range(5):
            self.assertEqual(deterministic_matched_token_sample(list(range(17)), 6), expected)
        self.assertEqual(matched_anchor_token_indices([], [1])["comparison_status"], "NOT_APPLICABLE")

    def test_criticality_softmax_normalization(self):
        mass = softmax_page_mass([1.0, -2.0, 4.0], 128)
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in mass))
        self.assertLessEqual(abs(sum(mass) - 1), 1e-6)
        with self.assertRaisesRegex(ValueError, "NONFINITE_RAW_CRITICALITY"):
            softmax_page_mass([1.0, float("nan")], 128)

    def test_entropy_edge_cases(self):
        self.assertEqual(normalized_entropy([1.0]), 0.0)
        self.assertAlmostEqual(normalized_entropy([0.25] * 4), 1.0)

    def test_effective_page_fraction(self):
        self.assertEqual(effective_page_fraction([1.0]), 1.0)
        self.assertAlmostEqual(effective_page_fraction([0.25] * 4), 1.0)
        self.assertLess(effective_page_fraction([0.97, 0.01, 0.01, 0.01]), 1.0)

    def test_topk_rounding(self):
        self.assertEqual(len(top_fraction_indices(list(range(11)), 0.10)), 2)
        self.assertEqual(len(top_fraction_indices([1], 0.05)), 1)

    def test_topk_tie_break(self):
        self.assertEqual(top_fraction_indices([2.0, 2.0, 2.0, 1.0], 0.5), [0, 1])

    def test_layer_block_partition(self):
        blocks = fixed_layer_blocks(28)
        self.assertEqual(blocks, {
            "early": list(range(0, 9)), "middle": list(range(9, 19)), "late": list(range(19, 28)),
        })

    def test_gqa_query_to_kv_mapping(self):
        mapping = validate_gqa_mapping(28, 4, 3584)
        self.assertEqual(mapping["query_head_to_kv_head"], [0] * 7 + [1] * 7 + [2] * 7 + [3] * 7)

    def test_page_regroup_16_to_32_64(self):
        pages = [
            {"page_id": i, "page_start": i * 16, "page_end_exclusive": min(70, (i + 1) * 16),
             "key_min": [float(i), -float(i)], "key_max": [float(i + 1), float(i)]}
            for i in range(5)
        ]
        by_32 = regroup_base_page_bounds(pages, 32)
        by_64 = regroup_base_page_bounds(pages, 64)
        self.assertEqual([(p["page_start"], p["page_end_exclusive"]) for p in by_32], [(0, 32), (32, 64), (64, 70)])
        self.assertEqual([(p["page_start"], p["page_end_exclusive"]) for p in by_64], [(0, 64), (64, 70)])
        self.assertEqual(by_64[0]["key_min"], [0.0, -3.0])

    def test_no_outcome_dependency(self):
        parameters = tuple(inspect.signature(deterministic_matched_token_sample).parameters)
        self.assertEqual(parameters, ("indices", "count"))
        forbidden = ("gold", "prediction", "metric", "invalid")
        referenced_names = tuple(name.lower() for name in deterministic_matched_token_sample.__code__.co_names)
        self.assertFalse(any(field in name for field in forbidden for name in referenced_names))

    def test_b1_manifest_unchanged(self):
        digest = hashlib.sha256((PARENT / "b1_context_manifest.jsonl").read_bytes()).hexdigest()
        self.assertEqual(digest, "f9a02373f96b58b75848364532d980a6ec922a01d79758b98a42693e005fe633")

    def test_b2_manifest_unchanged(self):
        digest = hashlib.sha256((PARENT / "b2_preregistered_context_manifest.jsonl").read_bytes()).hexdigest()
        self.assertEqual(digest, "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df")


if __name__ == "__main__":
    unittest.main()
