import unittest

from src.kv_innovation.analysis.stage_c0_b import METHODS, TASKS, rank_context_identities


class StageC0BSamplingTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"task": task, "method": method, "sample_id": f"{index:03d}"}
            for task in TASKS for method in METHODS for index in range(50)
        ]

    def test_balanced_preregistered_splits(self):
        ranked = rank_context_identities(self.rows)
        self.assertEqual(sum(row["preregistered_split"] == "B1" for row in ranked), 50)
        self.assertEqual(sum(row["preregistered_split"] == "B2" for row in ranked), 200)
        for task in TASKS:
            for method in METHODS:
                cell = [row for row in ranked if row["task"] == task and row["method"] == method]
                self.assertEqual([row["cell_rank"] for row in cell], list(range(1, 51)))

    def test_order_is_input_order_independent(self):
        forward = rank_context_identities(self.rows)
        reverse = rank_context_identities(reversed(self.rows))
        self.assertEqual(forward, reverse)


if __name__ == "__main__":
    unittest.main()
