from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

from src.utils.io import read_yaml
from scripts.run_h2o_paper_prefill_targeted_revalidation import (
    _before_after_rows,
    _enrich_record,
    _preflight_report,
)
from src.kv.h2o_prefill_core import ONLINE_TOKENWISE_LEGACY, PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import H2O_STRICT_CANDIDATE
from src.kv.diagnostics.invalid_outputs import read_jsonl


CONFIG = "configs/kv_strict/h2o_paper_prefill_targeted_revalidation.yaml"


class H2OTargetedRevalidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local_defaults = {
            "MODEL_PATH": "models/Qwen2.5-7B-Instruct",
            "STRICT_KV_STAGE_C_ROOT": "outputs/strict_kv_lamp_10sample_stage_c",
            "STRICT_KV_DIAGNOSTIC_MANIFEST": "outputs/strict_kv_invalid_output_diagnosis/diagnostic_manifest.json",
            "STRICT_KV_DIAGNOSTIC_RESULTS": "outputs/strict_kv_invalid_output_diagnosis/budget_sensitivity_results.jsonl",
            "H2O_PAPER_PREFILL_VALIDATION_REPORT": "outputs/h2o_paper_prefill_validation/paper_prefill_validation.json",
        }
        for name, value in local_defaults.items():
            os.environ.setdefault(name, value)
        cls.cfg = read_yaml(CONFIG)

    @unittest.skipUnless(
        os.environ.get("STRICT_KV_ENABLE_LOCAL_INTEGRATION") == "1",
        "requires local ignored strict-KV artifacts",
    )
    def test_preflight_locks_manifest_and_108_run_plan(self):
        report, sources, contexts = _preflight_report(self.cfg)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(all(report["checks"].values()))
        self.assertTrue(report["manifest_hash"])
        self.assertEqual(report["expected_model_runs"], 108)
        self.assertEqual(len(contexts), 12)
        self.assertGreater(sources["stage_c_file_count"], 0)

    @unittest.skipUnless(
        os.environ.get("STRICT_KV_ENABLE_LOCAL_INTEGRATION") == "1",
        "requires local ignored strict-KV artifacts",
    )
    def test_before_after_pairs_all_48_h2o_budget_records(self):
        old = [
            dict(row)
            for row in read_jsonl(self.cfg["frozen_sources"]["before_results"])
            if row.get("experiment") == "budget_sensitivity"
            and row.get("base_policy") == H2O_STRICT_CANDIDATE
        ]
        for row in old:
            row["h2o_prefill_mode"] = PAPER_STYLE_FULL_PROMPT
        paired, summary = _before_after_rows(self.cfg, old)
        self.assertEqual(len(paired), 48)
        self.assertEqual(len(summary), 28)
        self.assertTrue(all(row["old_invalid"] == row["new_invalid"] for row in paired))

    def test_enrichment_rejects_legacy_and_accepts_paper_prefill(self):
        record = {"base_policy": H2O_STRICT_CANDIDATE}
        legacy = SimpleNamespace(cache_snapshot={
            "h2o_prefill": {
                "mode": ONLINE_TOKENWISE_LEGACY,
                "complete": True,
                "initial_selection_count": 1,
                "legacy_opt_in": True,
                "fallback_used": False,
            }
        })
        with self.assertRaises(RuntimeError):
            _enrich_record(dict(record), legacy, self.cfg)

        paper = SimpleNamespace(cache_snapshot={
            "h2o_prefill": {
                "mode": PAPER_STYLE_FULL_PROMPT,
                "complete": True,
                "initial_selection_count": 1,
                "initial_pruning_count": 1,
                "legacy_opt_in": False,
                "fallback_used": False,
            }
        })
        enriched = _enrich_record(dict(record), paper, self.cfg)
        self.assertEqual(enriched["h2o_prefill_mode"], PAPER_STYLE_FULL_PROMPT)
        self.assertEqual(enriched["h2o_initial_selection_count"], 1)


if __name__ == "__main__":
    unittest.main()
