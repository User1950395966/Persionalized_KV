from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts import run_strict_kv_method_specific_pilot_dual_worker as dual
from src.utils.io import write_jsonl


def _row(order: int, policy: str, budget):
    return {
        "task": "LaMP-2", "prompt_method": "rag", "sample_key": f"sample-{order}",
        "selection_order": order, "policy": policy, "budget": budget,
        "prompt_sha256": f"prompt-{order}", "prompt_token_sha256": f"tokens-{order}",
        "generated_token_ids": [order, 1], "parsed_prediction": "sports",
    }


class StrictKvDualWorkerLegacyRegressionTest(unittest.TestCase):
    def test_overlap_requires_exact_keys_and_frozen_output_fields(self):
        policies = [("full_kv_strict_backend", "full")]
        policies += [("streamingllm_strict_candidate", budget) for budget in (96, 192, 384)]
        policies += [("h2o_strict_candidate", budget) for budget in (96, 192, 384)]
        rows = [_row(order, policy, budget) for order in (0, 1) for policy, budget in policies]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_jsonl(str(root / "per_sample" / "smoke.jsonl"), rows)
            report = dual._legacy_single_worker_regression(rows, str(root))
            self.assertEqual(report["status"], "PASS")
            changed = [dict(row) for row in rows]
            changed[0]["generated_token_ids"] = [999]
            report = dual._legacy_single_worker_regression(changed, str(root))
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["mismatches"][0]["field"], "generated_token_ids")


if __name__ == "__main__":
    unittest.main()
