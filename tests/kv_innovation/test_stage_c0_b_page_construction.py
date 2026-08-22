import unittest

from src.kv_innovation.analysis.stage_c0_b import CANONICAL_REGIONS, construct_pages


class StageC0BPageConstructionTest(unittest.TestCase):
    def test_fractional_composition_and_partial_page(self):
        count = 18
        weights = {region: [0.0] * count for region in CANONICAL_REGIONS}
        for index in range(count):
            weights["RETRIEVED_HISTORY"][index] = 1.0
        weights["RETRIEVED_HISTORY"][15] = 0.5
        weights["CURRENT_CONTENT"][15] = 0.5
        ambiguous = [False] * count
        ambiguous[15] = True
        pages = construct_pages(count, weights, ambiguous, 16, [16, 17])
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["page_start_token"], 0)
        self.assertEqual(pages[0]["page_end_token_exclusive"], 16)
        self.assertAlmostEqual(sum(pages[0]["page_region_composition"].values()), 1.0)
        self.assertEqual(pages[0]["fraction_AMBIGUOUS"], 1 / 16)
        self.assertEqual(pages[1]["page_token_count"], 2)


if __name__ == "__main__":
    unittest.main()
