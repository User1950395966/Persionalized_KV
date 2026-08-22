import unittest

from src.kv_innovation.analysis.stage_c0_b import (
    aggregate_anchor_token_scores,
    cumulative_top_mass,
    effective_page_count,
    gini_coefficient,
    normalized_entropy,
    quest_upper_bound,
    rank_biased_overlap,
    softmax_page_mass,
    spearman_rank_correlation,
    top_fraction_jaccard,
)


class StageC0BMetricsTest(unittest.TestCase):
    def test_bound_aggregation_and_normalization(self):
        self.assertEqual(quest_upper_bound([1, -2], [-1, -3], [2, 4]), 8)
        scores = aggregate_anchor_token_scores([[1, 4], [3, 2]], "MAX_OVER_ANCHOR_TOKENS")
        self.assertEqual(scores, [3, 4])
        mass = softmax_page_mass(scores, 128)
        self.assertAlmostEqual(sum(mass), 1.0)

    def test_concentration_and_overlap_metrics(self):
        uniform = [0.25] * 4
        self.assertAlmostEqual(normalized_entropy(uniform), 1.0)
        self.assertAlmostEqual(effective_page_count(uniform), 4.0)
        self.assertAlmostEqual(gini_coefficient(uniform), 0.0)
        self.assertAlmostEqual(cumulative_top_mass(uniform, 0.25), 0.25)
        self.assertEqual(top_fraction_jaccard([4, 3, 2, 1], [4, 3, 1, 2], 0.5), 1.0)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(rank_biased_overlap([4, 3, 2, 1], [4, 3, 2, 1]), 1.0)


if __name__ == "__main__":
    unittest.main()
