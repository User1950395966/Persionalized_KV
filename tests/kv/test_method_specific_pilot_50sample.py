from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
import unittest

from scripts.run_strict_kv_method_specific_pilot_50sample import (
    PAPER_STYLE_FULL_PROMPT,
    PilotError,
    _aggregate_keys_complete,
    _expected_aggregate_keys,
    _expected_result_keys,
    _open_generation_target_overlap_audit,
    _policy_budget_pairs,
    _require_h2o_paper_prefill_cache,
    _scope_shard,
    _shard_artifact_dir,
    _validate_config,
    build_manifest,
)
from src.kv import build_kv_policy
from src.kv.h2o_prefill_core import ONLINE_TOKENWISE_LEGACY
from src.utils.io import read_yaml


CONFIG = "configs/kv_strict/strict_kv_method_specific_pilot_50sample.yaml"


class MethodSpecificPilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local_defaults = {
            "MODEL_PATH": "models/Qwen2.5-7B-Instruct",
            "DATA_ROOT": "data",
            "FROZEN_V2_REFERENCE_ROOT": "outputs/full_kv_reference",
            "STRICT_KV_STAGE_C_ROOT": "outputs/strict_kv_lamp_10sample_stage_c",
            "STRICT_KV_LAMP_10SAMPLE_MANIFEST": "outputs/strict_kv_lamp_10sample_manifest.json",
            "STRICT_KV_METHOD_SPECIFIC_PILOT_50SAMPLE_MANIFEST": "outputs/strict_kv_method_specific_pilot_50sample_manifest.json",
            "H2O_TARGETED_REVALIDATION_ROOT": "outputs/h2o_paper_prefill_targeted_revalidation",
            "H2O_PAPER_PREFILL_VALIDATION_ROOT": "outputs/h2o_paper_prefill_validation",
        }
        for name, value in local_defaults.items():
            os.environ.setdefault(name, value)
        cls.cfg = read_yaml(CONFIG)

    @unittest.skipUnless(
        os.environ.get("STRICT_KV_ENABLE_LOCAL_INTEGRATION") == "1",
        "requires local ignored strict-KV artifacts",
    )
    def test_manifest_is_deterministic_and_has_locked_50_sample_scope(self):
        first = build_manifest(self.cfg)
        second = build_manifest(self.cfg)
        self.assertTrue(first["manifest_sha256"])
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        self.assertEqual(len(first["contexts"]), 500)
        self.assertTrue(all(len(first["samples"][task]) == 50 for task in first["tasks"]))

    def test_open_generation_current_query_overlap_is_audited_not_treated_as_leakage(self):
        sample = {
            "query": "Abstract: Semi-supervised orthogonal discriminant analysis via label propagation",
            "target": "Semi-supervised orthogonal discriminant analysis via label propagation",
        }
        build = {"history_text": "", "profile": ""}
        audit, failures = _open_generation_target_overlap_audit(
            "LaMP-5", sample, build, sample["query"]
        )
        self.assertTrue(audit["target_overlap_in_current_query"])
        self.assertTrue(audit["target_overlap_current_input_only"])
        self.assertEqual(failures, [])

        leaked_build = {"history_text": sample["target"], "profile": ""}
        _, failures = _open_generation_target_overlap_audit(
            "LaMP-5", sample, leaked_build, sample["query"]
        )
        self.assertEqual(failures, ["open-generation target appears outside the frozen current query"])

    def test_preflight_config_rejects_budget_48_legacy_mode_and_locked_aliases(self):
        budget_48 = deepcopy(self.cfg)
        budget_48["budget_grid"] = [48, 96, 192]
        self.assertIn("formal pilot budget grid must be 96/192/384", _validate_config(budget_48))

        legacy = deepcopy(self.cfg)
        legacy["strict_backend"]["h2o_prefill_mode"] = ONLINE_TOKENWISE_LEGACY
        self.assertIn("H2O must explicitly use paper_style_full_prompt", _validate_config(legacy))

        with self.assertRaises(ValueError):
            build_kv_policy("strict_h2o", {})
        with self.assertRaises(ValueError):
            build_kv_policy("strict_streamingllm", {})

    def test_smoke_and_formal_aggregate_key_sets_are_exact_and_shards_are_task_method_scoped(self):
        smoke_contexts = [
            {
                "task": "LaMP-2",
                "prompt_method": "rag",
                "sample_key": f"smoke-{index}",
                "selection_order": index,
            }
            for index in range(2)
        ]
        formal_contexts = [
            {
                "task": task,
                "prompt_method": method,
                "sample_key": f"{task}-{method}-{index}",
                "selection_order": index,
            }
            for task in self.cfg["tasks"]
            for method in self.cfg["prompt_methods"]
            for index in range(50)
        ]
        plan = _policy_budget_pairs(self.cfg["budget_grid"])
        self.assertEqual(plan[0], ("full_kv_strict_backend", "full"))
        self.assertEqual(len(plan), 7)
        self.assertEqual(len(plan), len(set(plan)))
        smoke_keys = _expected_aggregate_keys(smoke_contexts, self.cfg["budget_grid"])
        formal_keys = _expected_aggregate_keys(formal_contexts, self.cfg["budget_grid"])
        self.assertEqual(len(smoke_keys), 7)
        self.assertEqual(len(formal_keys), 70)
        self.assertEqual(len(_expected_result_keys(smoke_contexts, self.cfg["budget_grid"])), 14)
        self.assertEqual(len(_expected_result_keys(formal_contexts, self.cfg["budget_grid"])), 3500)

        smoke_fixture = [
            {"task": task, "prompt_method": method, "policy": policy, "budget": budget}
            for task, method, policy, budget in smoke_keys
        ]
        self.assertTrue(_aggregate_keys_complete(smoke_contexts, smoke_fixture, self.cfg["budget_grid"]))
        self.assertFalse(_aggregate_keys_complete(smoke_contexts, smoke_fixture[:-1], self.cfg["budget_grid"]))
        self.assertFalse(_aggregate_keys_complete(smoke_contexts, smoke_fixture + [dict(smoke_fixture[0])], self.cfg["budget_grid"]))
        wrong_policy = [dict(row) for row in smoke_fixture]
        wrong_policy[-1]["policy"] = "h2o_shared"
        self.assertFalse(_aggregate_keys_complete(smoke_contexts, wrong_policy, self.cfg["budget_grid"]))
        wrong_budget = [dict(row) for row in smoke_fixture]
        wrong_budget[-1]["budget"] = 48
        self.assertFalse(_aggregate_keys_complete(smoke_contexts, wrong_budget, self.cfg["budget_grid"]))

        shards = [_scope_shard(self.cfg, formal_contexts, index) for index in range(10)]
        self.assertTrue(all(len(scope) == 50 for scope, _ in shards))
        self.assertTrue(all(plan["planned_runs"] == 350 for _, plan in shards))
        self.assertEqual(
            [(plan["task"], plan["prompt_method"]) for _, plan in shards],
            [(task, method) for task in self.cfg["tasks"] for method in self.cfg["prompt_methods"]],
        )
        self.assertTrue(str(_shard_artifact_dir(Path("/tmp/pilot"), shards[0][1])).endswith("shard_00_lamp1_rag"))

    def test_pilot_h2o_cache_guard_rejects_legacy_snapshot(self):
        with self.assertRaises(PilotError):
            _require_h2o_paper_prefill_cache({
                "h2o_prefill_mode": ONLINE_TOKENWISE_LEGACY,
                "h2o_legacy_prefill_opt_in": True,
                "h2o_prefill_fallback": False,
            })
        _require_h2o_paper_prefill_cache({
            "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
            "h2o_legacy_prefill_opt_in": False,
            "h2o_prefill_fallback": False,
        })


if __name__ == "__main__":
    unittest.main()
