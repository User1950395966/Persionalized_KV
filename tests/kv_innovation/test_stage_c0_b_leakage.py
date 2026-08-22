import unittest

from src.kv_innovation.analysis.stage_c0_b import METHODS, PROHIBITED_SELECTION_FIELDS, TASKS, rank_context_identities


class StageC0BLeakageTest(unittest.TestCase):
    def test_outcomes_do_not_enter_rank_or_output(self):
        rows = []
        for task in TASKS:
            for method in METHODS:
                for index in range(50):
                    rows.append({
                        "task": task,
                        "method": method,
                        "sample_id": str(index),
                        "gold": f"secret-{index}",
                        "metric_contribution": index / 50,
                        "prediction_validity_status": "invalid" if index % 2 else "valid",
                    })
        ranked = rank_context_identities(rows)
        self.assertTrue(all(not (set(row) & PROHIBITED_SELECTION_FIELDS) for row in ranked))


if __name__ == "__main__":
    unittest.main()
