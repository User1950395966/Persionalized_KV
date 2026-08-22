"""CPU-only contracts for the Stage B.4 full-data submission freeze."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.run_stage_b4_full_data_array import _parse_runtime_prediction, _validate_runtime_result
from src.stage_b3.runtime_artifact_consumer import RuntimeContractError
from src.stage_b4.global_stop import (
    GlobalStopActive,
    NON_TRIGGERS,
    STOP_TRIGGERS,
    check_global_stop,
    contract,
    write_global_stop,
)
from src.stage_b4.prelaunch import PrelaunchVerificationError, main as prelaunch_main, sha256_file, verify_submission_seal
from src.stage_b4.runtime_contract import EXPECTED_POLICIES, PAIRED_FIELDS, read_jsonl, validate_runtime_matrix


def matrix(logical_count=2):
    logical = []
    conditions = []
    for index in range(logical_count):
        logical_id = f"stage_b:LaMP-1:no_profile:{index}"
        base = {
            "runtime_contract_id": "contract", "logical_unit_id": logical_id,
            "task": "LaMP-1", "method": "no_profile", "sample_id": str(index),
            "worker_id": index % 2,
            **{field: f"{field}-{index}" for field in PAIRED_FIELDS},
        }
        logical.append(base)
        strict_key = f"stage_b4:{logical_id}:{EXPECTED_POLICIES[0]}"
        for policy in EXPECTED_POLICIES:
            conditions.append({
                **base, "execution_key": f"stage_b4:{logical_id}:{policy}",
                "policy_name": policy, "condition_name": policy,
                "strict_full_reference_key": strict_key,
                "shared_prefill": False,
                "kv_budget": None if policy == EXPECTED_POLICIES[0] else 384,
                "kv_budget_mode": "full_unbounded" if policy == EXPECTED_POLICIES[0] else "fixed",
                "prefill_mode": "paper_style_full_prompt" if policy == EXPECTED_POLICIES[2] else None,
            })
    return logical, conditions


class StageB4RuntimeContractTests(unittest.TestCase):
    def test_manifest_derived_matrix_passes(self):
        logical, conditions = matrix()
        report = validate_runtime_matrix(logical, conditions, expected_logical_count=2)
        self.assertEqual(report["condition_row_count"], 6)

    def test_duplicate_execution_key_fails_closed(self):
        logical, conditions = matrix()
        conditions[-1]["execution_key"] = conditions[0]["execution_key"]
        with self.assertRaises(RuntimeContractError):
            validate_runtime_matrix(logical, conditions, expected_logical_count=2)

    def test_logical_unit_cannot_split_across_workers(self):
        logical, conditions = matrix()
        conditions[0]["worker_id"] = 1
        with self.assertRaises(RuntimeContractError):
            validate_runtime_matrix(logical, conditions, expected_logical_count=2)

    def test_wrong_budget_or_prefill_fails(self):
        logical, conditions = matrix()
        conditions[-1]["kv_budget"] = 192
        with self.assertRaises(RuntimeContractError):
            validate_runtime_matrix(logical, conditions, expected_logical_count=2)
        logical, conditions = matrix()
        conditions[-1]["prefill_mode"] = "legacy"
        with self.assertRaises(RuntimeContractError):
            validate_runtime_matrix(logical, conditions, expected_logical_count=2)


class StageB4GlobalStopTests(unittest.TestCase):
    def test_contract_has_required_checkpoints_and_nontriggers(self):
        value = contract()
        self.assertEqual(len(value["checkpoints"]), 3)
        self.assertIn("parsed_but_invalid_prediction", NON_TRIGGERS)
        self.assertNotIn("parsed_but_invalid_prediction", STOP_TRIGGERS)

    def test_atomic_first_writer_wins_and_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "GLOBAL_STOP.json"
            first = write_global_stop(path, reason="oom", detail="first", shard_id=4)
            second = write_global_stop(path, reason="fallback", detail="second", shard_id=5)
            self.assertEqual(first, second)
            self.assertEqual(json.loads(path.read_text())["reason"], "oom")
            with self.assertRaises(GlobalStopActive):
                check_global_stop(path, checkpoint="before_model_load")

    def test_quality_outcome_cannot_write_sentinel(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "GLOBAL_STOP.json"
            with self.assertRaises(ValueError):
                write_global_stop(path, reason="parsed_but_invalid_prediction", detail="quality", shard_id=0)
            self.assertFalse(path.exists())


class StageB4RuntimeFailClosedTests(unittest.TestCase):
    def h2o_result(self, *, compressed=False, eviction_count=0):
        return SimpleNamespace(policy_checks={
            "cache_length_within_budget": True,
            "attention_score_nonempty": True,
            "attention_score_finite": True,
            "attention_score_nonzero": True,
            "attention_score_has_variance": True,
            "paper_style_prefill_valid": True,
            "h2o_prefill_mode": "paper_style_full_prompt",
            "h2o_prefill_fallback_used": False,
            "compression_triggered": compressed,
            "eviction_count": eviction_count,
            "heavy_selection_not_zero_tie": True,
        })

    def test_h2o_runtime_guard_accepts_consistent_no_compression(self):
        _validate_runtime_result(EXPECTED_POLICIES[2], self.h2o_result())

    def test_h2o_runtime_guard_fails_closed_on_missing_or_inconsistent_telemetry(self):
        result = self.h2o_result()
        result.policy_checks.pop("compression_triggered")
        with self.assertRaisesRegex(RuntimeError, "telemetry schema violation"):
            _validate_runtime_result(EXPECTED_POLICIES[2], result)
        with self.assertRaisesRegex(RuntimeError, "telemetry schema violation"):
            _validate_runtime_result(EXPECTED_POLICIES[2], self.h2o_result(compressed=False, eviction_count=1))

    def test_parser_execution_error_fails_before_record_commit(self):
        with mock.patch(
            "scripts.run_stage_b4_full_data_array._B3_PARSE_AND_METRIC",
            return_value={"parser_execution_status": "ERROR", "parser_error": "synthetic"},
        ):
            with self.assertRaisesRegex(RuntimeError, "parser execution error"):
                _parse_runtime_prediction({}, "raw")


class StageB4PrelaunchTests(unittest.TestCase):
    def build_root(self, directory: str) -> tuple[Path, Path]:
        root = Path(directory)
        (root / "seals").mkdir()
        target = root / "target.json"
        target.write_text("{}\n", encoding="utf-8")
        seal = {
            "logical_unit_count": 40208, "execution_key_count": 120624,
            "planned_shard_count": 57, "array_spec": "0-56%1",
            "files": [{"path": str(target), "sha256": sha256_file(target)}],
        }
        seal_path = root / "seals/full_data_submission_seal.json"
        seal_path.write_text(json.dumps(seal), encoding="utf-8")
        (root / "seals/full_data_submission_seal_sha256.txt").write_text(sha256_file(seal_path) + "\n")
        return root, target

    def test_valid_seal_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.build_root(directory)
            self.assertEqual(verify_submission_seal(root)["status"], "PASS")

    def test_tampered_file_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root, target = self.build_root(directory)
            target.write_text('{"changed":true}\n', encoding="utf-8")
            with self.assertRaises(PrelaunchVerificationError):
                verify_submission_seal(root)

    def test_runtime_prelaunch_failure_activates_global_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root, target = self.build_root(directory)
            target.write_text('{"changed":true}\n', encoding="utf-8")
            with self.assertRaises(PrelaunchVerificationError):
                prelaunch_main([
                    "--output-root", str(root), "--activate-global-stop-on-failure",
                ])
            payload = json.loads((root / "control/GLOBAL_STOP.json").read_text())
            self.assertEqual(payload["reason"], "runtime_source_seal_mismatch")


class StageB4PreparedPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("STAGE_B4_PREPARED_OUTPUT_ROOT")
        if not value:
            raise RuntimeError("STAGE_B4_PREPARED_OUTPUT_ROOT is required for Stage B.4 integration tests")
        cls.root = Path(value).resolve()

    def test_array_mapping_is_exact_and_off_by_one_free(self):
        payload = json.loads((self.root / "submission/array_index_to_shard_id.json").read_text())
        self.assertEqual(payload["array_spec"], "0-56%1")
        self.assertEqual(payload["mapping"], {str(index): index for index in range(57)})

    def test_full_matrix_line_counts_and_unique_keys(self):
        logical_path = self.root / "runtime_contract/full_data_runtime_logical_unit_manifest.jsonl"
        condition_path = self.root / "runtime_contract/full_data_condition_manifest.jsonl"
        logical = read_jsonl(logical_path)
        conditions = read_jsonl(condition_path)
        self.assertEqual(len(logical), 40208)
        self.assertEqual(len({row["logical_unit_id"] for row in logical}), 40208)
        self.assertEqual(len(conditions), 120624)
        self.assertEqual(len({row["execution_key"] for row in conditions}), 120624)

    def test_all_shards_keep_logical_units_indivisible(self):
        seen = set()
        for shard_id in range(57):
            runtime = self.root / "shards" / f"shard_{shard_id:03d}" / "runtime_contract"
            logical = read_jsonl(runtime / "runtime_logical_unit_manifest.jsonl")
            conditions = read_jsonl(runtime / "runtime_condition_manifest.jsonl")
            validate_runtime_matrix(logical, conditions, expected_logical_count=len(logical))
            ids = {row["logical_unit_id"] for row in logical}
            self.assertFalse(ids & seen)
            seen |= ids
        self.assertEqual(len(seen), 40208)

    def test_sbatch_resources_and_rendering_are_frozen(self):
        text = (self.root / "submission/submit_full_data_array.sbatch").read_text()
        for expected in ("#SBATCH --array=0-56%1", "#SBATCH --time=16:00:00", "#SBATCH --gres=gpu:2", "#SBATCH --cpus-per-task=8", "#SBATCH --mem=128G"):
            self.assertIn(expected, text)
        self.assertNotIn("CUDA_VISIBLE_DEVICES=0,1", text)
        self.assertIn("prelaunch_verify.py", text)
        self.assertNotIn("sbatch ", text)

    def test_corrected_validator_and_submission_seal_are_bound(self):
        identity = json.loads((self.root / "validators/validator_identity.json").read_text())
        self.assertEqual(identity["validator_sha256"], "5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9")
        self.assertEqual(verify_submission_seal(self.root)["status"], "PASS")

    def test_prelaunch_wrapper_executes_outside_repo_cwd(self):
        process = subprocess.run(
            [
                "/opt/anaconda3/envs/lamp/bin/python",
                str(self.root / "submission/prelaunch_verify.py"),
                "--output-root", str(self.root),
            ],
            cwd="/tmp", text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
