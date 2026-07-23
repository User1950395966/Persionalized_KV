from __future__ import annotations

import unittest

from scripts.check_strict_stage_c_readiness import evaluate_gate


class StrictStageCReadinessTest(unittest.TestCase):
    def test_gate_requires_all_three_validations(self):
        smoke = {"status": "SMOKE_PASS", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        h2o = {"status": "EVICTION_EQUIVALENT", "stage_c_eligible": True, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        streaming = {"status": "STREAMING_LONG_PASS", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        result = evaluate_gate(smoke, h2o, streaming)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["readiness_state"], "READY_FOR_STAGE_C_10SAMPLE_LAMP")

    def test_gate_rejects_rank_only_h2o(self):
        smoke = {"status": "SMOKE_PASS", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        h2o = {"status": "RANK_EQUIVALENT", "stage_c_eligible": False, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        streaming = {"status": "STREAMING_LONG_PASS", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False}
        result = evaluate_gate(smoke, h2o, streaming)
        self.assertEqual(result["status"], "FAIL")
        self.assertNotEqual(result["readiness_state"], "READY_FOR_STAGE_C_10SAMPLE_LAMP")


if __name__ == "__main__":
    unittest.main()
