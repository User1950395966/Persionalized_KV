from __future__ import annotations

from copy import deepcopy
import unittest

from scripts.prepare_stage_b3_strict_kv_preflight import _partition
from src.stage_b3.runtime_artifact_consumer import (
    EXPECTED_POLICIES,
    RuntimeContractError,
    plan_resume,
)


def _conditions(units: int = 2) -> list[dict]:
    rows = []
    for unit in range(units):
        logical_id = f"unit-{unit}"
        strict_key = f"{logical_id}:{EXPECTED_POLICIES[0]}"
        for order, policy in enumerate(EXPECTED_POLICIES):
            rows.append({
                "execution_key": f"{logical_id}:{policy}",
                "logical_unit_id": logical_id,
                "policy_name": policy,
                "runtime_contract_id": "contract-sha",
                "strict_full_reference_key": strict_key,
                "worker_id": unit % 2,
                "worker_order": unit,
                "condition_order": order,
            })
    return rows


def _completed(condition: dict) -> dict:
    return {
        "execution_key": condition["execution_key"],
        "logical_unit_id": condition["logical_unit_id"],
        "policy_name": condition["policy_name"],
        "runtime_contract_id": condition["runtime_contract_id"],
        "strict_full_reference_key": condition["strict_full_reference_key"],
        "completion_status": "completed_success",
    }


class StageB3ResumeAndPartitionTest(unittest.TestCase):
    def test_resume_skips_committed_keys_without_duplicate_append(self):
        conditions = _conditions()
        completed = [_completed(row) for row in conditions[:3]]
        report = plan_resume(conditions, completed)
        self.assertEqual(report["completed_execution_keys"], 3)
        self.assertEqual(len(report["pending_execution_keys"]), 3)
        self.assertEqual(report["duplicate_append_count"], 0)
        self.assertIs(report["strict_full_reference_preserved"], True)

    def test_resume_rejects_duplicates_corruption_and_orphan_compressed_records(self):
        conditions = _conditions()
        strict = _completed(conditions[0])
        with self.assertRaisesRegex(RuntimeContractError, "duplicate completed"):
            plan_resume(conditions, [strict, deepcopy(strict)])
        corrupt = {**strict, "completion_status": "partial"}
        with self.assertRaisesRegex(RuntimeContractError, "corrupt or incomplete"):
            plan_resume(conditions, [corrupt])
        compressed = _completed(conditions[1])
        with self.assertRaisesRegex(RuntimeContractError, "lacks committed strict-full"):
            plan_resume(conditions, [compressed])

    def test_resume_rejects_runtime_contract_drift(self):
        conditions = _conditions()
        completed = _completed(conditions[0])
        completed["runtime_contract_id"] = "different-contract"
        with self.assertRaisesRegex(RuntimeContractError, "runtime_contract_id"):
            plan_resume(conditions, [completed])

    def test_two_worker_partition_is_complete_disjoint_and_balanced(self):
        selected = [
            {"logical_unit_id": f"unit-{index:02d}", "prompt_token_count": 95 + index * 31}
            for index in range(60)
        ]
        assignments = _partition(selected)
        worker_0 = {key for key, value in assignments.items() if value["worker_id"] == 0}
        worker_1 = {key for key, value in assignments.items() if value["worker_id"] == 1}
        self.assertEqual(len(worker_0), 30)
        self.assertEqual(len(worker_1), 30)
        self.assertTrue(worker_0.isdisjoint(worker_1))
        self.assertEqual(worker_0 | worker_1, {row["logical_unit_id"] for row in selected})
        loads = {
            worker: sum(
                row["prompt_token_count"] * 3 + 96
                for row in selected
                if assignments[row["logical_unit_id"]]["worker_id"] == worker
            )
            for worker in (0, 1)
        }
        self.assertLess(max(loads.values()) / min(loads.values()), 1.05)


if __name__ == "__main__":
    unittest.main()
