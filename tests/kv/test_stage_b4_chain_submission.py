from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import run_stage_b4_full_data_chain as controller
from src.stage_b4 import shard_validator
from src.stage_b4.chain import (
    ChainContractError,
    ChainStateStore,
    SHARD_PLAN_SHA256,
    atomic_write_json,
    complete_successor_submission,
    initial_state,
    load_chain_mapping,
    parse_job_ids,
    reserve_successor,
    successor_command,
    validate_chain_index,
)


class ChainPrimitiveTests(unittest.TestCase):
    def test_chain_index_accepts_exact_range(self):
        self.assertEqual(validate_chain_index("0"), 0)
        self.assertEqual(validate_chain_index("56"), 56)

    def test_chain_index_rejects_invalid_values(self):
        for value in (-1, 57, "1.0", "01", True, None):
            with self.subTest(value=value), self.assertRaises(ChainContractError):
                validate_chain_index(value)

    def test_mapping_requires_bijection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mapping.json"
            atomic_write_json(path, {"mapping": {str(index): index for index in range(57)}})
            self.assertEqual(load_chain_mapping(path), {index: index for index in range(57)})
            payload = {str(index): index for index in range(57)}
            payload["56"] = 55
            atomic_write_json(path, {"mapping": payload})
            with self.assertRaises(ChainContractError):
                load_chain_mapping(path)

    def test_successor_command_is_single_non_array_job(self):
        command = successor_command(sbatch_path=Path("/tmp/chain.sbatch"), current_job_id="5000", next_index=4)
        rendered = " ".join(command)
        self.assertIn("--dependency=afterok:5000", rendered)
        self.assertIn("CHAIN_INDEX=4", rendered)
        self.assertNotIn("--array", rendered)

    def test_job_id_parser(self):
        self.assertEqual(parse_job_ids("12|a|RUNNING\n13|b|PENDING\n"), ["12", "13"])

    def test_successor_reservation_is_idempotent(self):
        state = initial_state(chain_id="x", seal_sha256="a", shard_plan_sha256=SHARD_PLAN_SHA256)
        self.assertTrue(reserve_successor(state, current_index=0, next_index=1))
        self.assertFalse(reserve_successor(state, current_index=0, next_index=1))
        complete_successor_submission(state, next_index=1, job_id="5001")
        self.assertFalse(reserve_successor(state, current_index=0, next_index=1))


class SuccessorSubmissionTests(unittest.TestCase):
    def _store(self, root: Path) -> ChainStateStore:
        store = ChainStateStore(root / "control")
        atomic_write_json(store.state_path, initial_state(chain_id="x", seal_sha256="seal", shard_plan_sha256=SHARD_PLAN_SHA256))
        return store

    def test_successor_is_submitted_once_and_persisted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = self._store(root)
            result = subprocess.CompletedProcess([], 0, "6001\n", "")
            with mock.patch.object(controller, "_submitted_job_count", return_value=(1, ["6000"])), mock.patch.object(controller, "_run", return_value=result) as run:
                first = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
                second = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
            self.assertEqual(first, "6001")
            self.assertEqual(second, "6001")
            self.assertEqual(run.call_count, 1)
            state = json.loads(store.state_path.read_text())
            self.assertEqual(state["successor_submission_status"], "SUBMITTED")
            self.assertEqual(state["successor_job_id"], "6001")

    def test_submit_limit_pauses_without_global_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = self._store(root)
            with mock.patch.object(controller, "_submitted_job_count", return_value=(4, ["1", "2", "3", "4"])), mock.patch.object(controller, "_run") as run:
                value = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
            self.assertIsNone(value)
            run.assert_not_called()
            state = json.loads(store.state_path.read_text())
            self.assertEqual(state["successor_submission_status"], "PAUSED_SUBMIT_LIMIT")
            self.assertTrue((root / "failure_control/CHAIN_PAUSED_SUBMIT_LIMIT.json").is_file())
            self.assertFalse((root / "control/GLOBAL_STOP.json").exists())

    def test_assoc_limit_retries_at_most_three_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = self._store(root)
            result = subprocess.CompletedProcess([], 1, "", "AssocMaxSubmitJobLimit")
            with mock.patch.object(controller, "_submitted_job_count", return_value=(1, ["6000"])), mock.patch.object(controller, "_run", return_value=result) as run, mock.patch.object(controller.time, "sleep"):
                value = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
            self.assertIsNone(value)
            self.assertEqual(run.call_count, 3)
            state = json.loads(store.state_path.read_text())
            self.assertEqual(state["successor_submission_status"], "FAILED_AFTER_RETRIES")
            self.assertFalse((root / "control/GLOBAL_STOP.json").exists())

    def test_restarted_submitting_state_fails_closed_without_resubmission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = self._store(root)
            with store.locked() as state:
                state["successor_index"] = 1
                state["successor_submission_status"] = "SUBMITTING"
            with mock.patch.object(controller, "_submitted_job_count") as count, mock.patch.object(controller, "_run") as run:
                value = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
            self.assertIsNone(value)
            count.assert_not_called()
            run.assert_not_called()
            state = json.loads(store.state_path.read_text())
            self.assertEqual(state["successor_submission_status"], "SUBMISSION_UNCERTAIN")
            self.assertTrue((root / "failure_control/CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN.json").is_file())

    def test_restarted_persisted_intent_continues_before_submit_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = self._store(root)
            with store.locked() as state:
                state["successor_index"] = 1
                state["successor_submission_status"] = "INTENT_PERSISTED"
                state["successor_submission_owner_job_id"] = "6000"
            result = subprocess.CompletedProcess([], 0, "6001\n", "")
            with mock.patch.object(controller, "_submitted_job_count", return_value=(1, ["6000"])), mock.patch.object(controller, "_run", return_value=result) as run:
                value = controller._submit_successor(store=store, correction_root=root, sbatch_path=root / "chain.sbatch", current_job_id="6000", current_index=0, next_index=1)
            self.assertEqual(value, "6001")
            self.assertEqual(run.call_count, 1)
            state = json.loads(store.state_path.read_text())
            self.assertEqual(state["successor_submission_status"], "SUBMITTED")


class ControllerResumeTests(unittest.TestCase):
    def _roots(self, temporary: str):
        base = Path(temporary)
        full = base / "full"
        correction = base / "correction"
        (full / "manifests").mkdir(parents=True)
        (full / "submission").mkdir(parents=True)
        (full / "control").mkdir(parents=True)
        (correction / "runtime_contract").mkdir(parents=True)
        mapping = {"mapping": {str(index): index for index in range(57)}}
        atomic_write_json(full / "submission/array_index_to_shard_id.json", mapping)
        atomic_write_json(correction / "runtime_contract/chain_index_to_shard_id.json", mapping)
        (full / "manifests/calibrated_shard_plan.jsonl").write_text("", encoding="utf-8")
        store = ChainStateStore(correction / "control")
        atomic_write_json(store.state_path, initial_state(chain_id="x", seal_sha256="seal", shard_plan_sha256=SHARD_PLAN_SHA256))
        return full, correction

    def _run_final_index(self, full: Path, correction: Path, reports: list[dict]):
        patches = (
            mock.patch.object(controller, "verify_chain_seal", return_value={"chain_submission_seal_sha256": "seal"}),
            mock.patch.object(controller, "verify_submission_seal", return_value={"status": "PASS"}),
            mock.patch.object(controller, "sha256_file", return_value=SHARD_PLAN_SHA256),
            mock.patch.object(controller, "validate_shard", side_effect=reports),
            mock.patch.dict(os.environ, {"SLURM_JOB_ID": "7000", "CHAIN_INDEX": "56"}, clear=False),
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4], mock.patch.object(controller, "_run_one_shard") as run:
            status = controller.main(["--full-data-root", str(full), "--correction-root", str(correction), "--chain-index", "56"])
        return status, run

    def test_already_complete_shard_skips_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            full, correction = self._roots(temporary)
            status, run = self._run_final_index(full, correction, [{"status": "PASS"}, {"status": "PASS"}])
            self.assertEqual(status, 0)
            run.assert_not_called()
            self.assertTrue((correction / "control/CHAIN_COMPLETE.json").is_file())

    def test_partial_shard_uses_safe_resume_executor_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            full, correction = self._roots(temporary)
            status, run = self._run_final_index(full, correction, [{"status": "INCOMPLETE"}, {"status": "PASS"}])
            self.assertEqual(status, 0)
            run.assert_called_once_with(full.resolve(), 56)


class ShardValidatorFirstLaunchTests(unittest.TestCase):
    def test_absent_records_and_failure_files_are_incomplete_not_corrupt(self):
        expected = [
            {"execution_key": f"key-{policy}", "logical_unit_id": "logical-1", "policy_name": policy}
            for policy in ("full_kv_strict_backend", "streamingllm_strict_candidate", "h2o_strict_candidate")
        ]
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(shard_validator, "verify_runtime_manifest_seal"), mock.patch.object(shard_validator, "read_jsonl", return_value=expected) as read:
            report = shard_validator.validate_shard(Path(temporary), 0)
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["actual_record_count"], 0)
        self.assertEqual(report["missing_record_count"], 3)
        self.assertEqual(read.call_count, 1)


if __name__ == "__main__":
    unittest.main()
