from __future__ import annotations

from copy import deepcopy
import unittest

from scripts.prepare_stage_b3_strict_kv_preflight import _coverage
from src.stage_b3.runtime_artifact_consumer import (
    EXPECTED_METHODS,
    EXPECTED_POLICIES,
    EXPECTED_TASKS,
    PAPER_STYLE_FULL_PROMPT,
    RuntimeContractError,
    sha256_object,
    validate_runtime_matrix,
)


SHARED = {
    "dependency_artifact_id": "dependency-id",
    "dependency_artifact_path": "/sealed/dependencies.jsonl",
    "dependency_sha256": "dependency-sha",
    "prompt_artifact_id": "prompt-id",
    "prompt_artifact_path": "/sealed/prompt.txt",
    "prompt_text_sha256": "prompt-sha",
    "token_artifact_id": "token-id",
    "token_artifact_path": "/sealed/token.json",
    "token_ids_sha256": "token-sha",
    "generation_config_id": "generation-id",
    "generation_config_path": "/sealed/generation.json",
    "generation_config_sha256": "generation-sha",
    "gold_reference_id": "gold-id",
    "gold_reference_path": "/sealed/gold.json",
    "gold_reference_sha256": "gold-sha",
    "parser_name": "parser_v1",
    "parser_path": "/frozen/parser.py",
    "parser_sha256": "parser-sha",
    "metric_name": "accuracy",
    "metric_path": "/frozen/metric.py",
    "metric_sha256": "metric-sha",
    "model_identifier": "model-id",
    "model_config_sha256": "model-sha",
    "tokenizer_identifier": "tokenizer-id",
    "tokenizer_config_sha256": "tokenizer-sha",
    "chat_template_sha256": "chat-sha",
}


def _policy_configuration(policy: str) -> dict:
    if policy == EXPECTED_POLICIES[0]:
        return {"budget_mode": "full_unbounded"}
    if policy == EXPECTED_POLICIES[1]:
        return {"kv_budget": 384, "sink_size": 4}
    return {
        "kv_budget": 384,
        "heavy_budget": 192,
        "recent_budget": 192,
        "gqa_aggregation": "mean",
        "prefill_mode": PAPER_STYLE_FULL_PROMPT,
    }


def runtime_rows() -> tuple[list[dict], list[dict]]:
    logical_rows = []
    condition_rows = []
    for index in range(60):
        logical_id = f"unit-{index:02d}"
        task = EXPECTED_TASKS[index % len(EXPECTED_TASKS)]
        method = EXPECTED_METHODS[(index // len(EXPECTED_TASKS)) % len(EXPECTED_METHODS)]
        worker_id = 0 if index < 30 else 1
        bound = {key: f"{value}-{index:02d}" for key, value in SHARED.items()}
        bound["parser_name"] = "parser_v1"
        logical_rows.append({
            "runtime_contract_id": "contract-sha",
            "logical_unit_id": logical_id,
            "task": task,
            "method": method,
            "sample_id": f"sample-{index:02d}",
            "worker_id": worker_id,
            **bound,
        })
        strict_key = f"{logical_id}:{EXPECTED_POLICIES[0]}"
        for policy in EXPECTED_POLICIES:
            config = _policy_configuration(policy)
            condition_rows.append({
                "runtime_contract_id": "contract-sha",
                "execution_key": f"{logical_id}:{policy}",
                "logical_unit_id": logical_id,
                "policy_name": policy,
                "worker_id": worker_id,
                "worker_order": index % 30,
                "strict_full_reference_key": strict_key,
                "kv_budget": None if policy == EXPECTED_POLICIES[0] else 384,
                "kv_budget_mode": "full_unbounded" if policy == EXPECTED_POLICIES[0] else "fixed",
                "shared_prefill": False,
                "prefill_mode": PAPER_STYLE_FULL_PROMPT if policy == EXPECTED_POLICIES[2] else None,
                "policy_configuration": config,
                "policy_configuration_sha256": sha256_object(config),
                **bound,
            })
    return logical_rows, condition_rows


class StageB3RuntimeContractTest(unittest.TestCase):
    def test_exact_60_by_3_runtime_matrix_passes(self):
        logical_rows, condition_rows = runtime_rows()
        report = validate_runtime_matrix(logical_rows, condition_rows)
        self.assertEqual(report["logical_unit_count"], 60)
        self.assertEqual(report["condition_row_count"], 180)
        self.assertEqual(report["policy_counts"], {policy: 60 for policy in sorted(EXPECTED_POLICIES)})
        self.assertEqual(report["strict_full_execution_key_count"], 60)
        self.assertEqual(report["worker_logical_unit_counts"], {"0": 30, "1": 30})

        selected_source = []
        selection_reasons = ("shortest_history", "median_history", "largest_history")
        for index, logical_row in enumerate(logical_rows):
            logical_row.update({
                "prompt_token_count": 100 + index if index < 29 else 385 + index,
                "prompt_has_unicode": index == 0,
                "allowed_labels": ["[1]", "[2]"] if logical_row["task"] == "LaMP-1" else [],
                "gold_reference_value": (
                    "science & technology" if logical_row["task"] == "LaMP-2"
                    else "5" if logical_row["task"] == "LaMP-3"
                    else "gold"
                ),
            })
            selected_source.append({
                "task": logical_row["task"],
                "method": logical_row["method"],
                "selection_reason": selection_reasons[index % 3],
                "selection_rule": "deterministic source-data or materialized-prompt order; no prediction/correctness used",
            })
        coverage = _coverage(logical_rows, selected_source, {"p95": 430})
        self.assertEqual(coverage["prompt_tokens"]["count_le_384"], 29)
        self.assertEqual(coverage["prompt_tokens"]["count_gt_384"], 31)
        self.assertTrue(coverage["checks"]["budget_side_distribution"])
        self.assertTrue(coverage["checks"]["central_or_median_prompt_regime"])
        self.assertTrue(coverage["checks"]["short_prompt_regime"])
        self.assertTrue(coverage["checks"]["long_prompt_regime"])
        self.assertFalse(coverage["sealed_selection_changed"])

    def test_h2o_prefill_and_shared_prefill_are_hard_bound(self):
        logical_rows, condition_rows = runtime_rows()
        h2o = next(row for row in condition_rows if row["policy_name"] == EXPECTED_POLICIES[2])
        h2o["prefill_mode"] = "online_tokenwise_legacy"
        with self.assertRaisesRegex(RuntimeContractError, "paper_style_full_prompt"):
            validate_runtime_matrix(logical_rows, condition_rows)
        h2o["prefill_mode"] = PAPER_STYLE_FULL_PROMPT
        h2o["shared_prefill"] = True
        with self.assertRaisesRegex(RuntimeContractError, "shared prefill"):
            validate_runtime_matrix(logical_rows, condition_rows)

    def test_paired_token_hash_mismatch_is_rejected(self):
        logical_rows, condition_rows = runtime_rows()
        rows = deepcopy(condition_rows)
        rows[1]["token_ids_sha256"] = "different-token-sha"
        with self.assertRaisesRegex(RuntimeContractError, "paired field mismatch"):
            validate_runtime_matrix(logical_rows, rows)


if __name__ == "__main__":
    unittest.main()
