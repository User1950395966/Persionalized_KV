import unittest

from src.kv_innovation.analysis.stage_c0_b import exact_anchor_schema


class StageC0BAnchorSchemaTest(unittest.TestCase):
    def test_pag_anchor_separation_and_ambiguous_exclusion(self):
        regions = [
            "SYSTEM_OR_TASK_INSTRUCTION", "USER_PROFILE", "RETRIEVED_HISTORY",
            "CURRENT_QUERY", "CANDIDATE_OR_LABEL_SPACE", "OUTPUT_CONSTRAINT",
        ]
        tokens = []
        for index, region in enumerate(regions):
            tokens.append({
                "token_index": index,
                "primary_region": region,
                "region_overlap_fractions": {region: 1.0},
                "boundary_ambiguous": False,
            })
        tokens.append({
            "token_index": 6,
            "primary_region": None,
            "region_overlap_fractions": {"USER_PROFILE": 0.5, "RETRIEVED_HISTORY": 0.5},
            "boundary_ambiguous": True,
        })
        schema = exact_anchor_schema({"task": "LaMP-1", "method": "proper_style_pag", "tokens": tokens})
        self.assertEqual(schema["anchor_token_indices"]["PROFILE_ANCHOR"], [1])
        self.assertEqual(schema["anchor_token_indices"]["HISTORY_ANCHOR"], [2])
        self.assertEqual(schema["excluded_boundary_ambiguous_token_indices"], [6])


if __name__ == "__main__":
    unittest.main()
