from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from scripts import run_strict_kv_method_specific_pilot_dual_worker as dual
from scripts import strict_kv_pilot_runtime as runtime


class StrictKvDualWorkerFinalizationTest(unittest.TestCase):
    def _records(self) -> dict:
        return {
            ("full-a",): {"task": "LaMP-2", "prompt_method": "rag", "sample_key": "a", "policy": "full_kv_strict_backend"},
            ("full-b",): {"task": "LaMP-2", "prompt_method": "rag", "sample_key": "b", "policy": "full_kv_strict_backend"},
        }

    def _heartbeats(self, root: Path, statuses=("COMPLETED", "COMPLETED")) -> list[Path]:
        paths = []
        for index, status in enumerate(statuses):
            path = root / f"worker_{index}.heartbeat.json"
            runtime.atomic_write_json(path, {"worker_id": index, "status": status})
            paths.append(path)
        return paths

    def _finalize(self, root: Path, **overrides) -> dict:
        records = self._records()
        paths = self._heartbeats(root, overrides.pop("heartbeat_statuses", ("COMPLETED", "COMPLETED")))
        expected = overrides.pop("expected_keys", set(records))
        return dual._finalize_progress(
            root,
            records=records,
            expected_keys=expected,
            expected_records=len(expected),
            context_count=2,
            worker_paths=paths,
            worker_exit_codes=overrides.pop("worker_exit_codes", {"0": 0, "1": 0}),
            failures=overrides.pop("failures", []),
            partial_tails=overrides.pop("partial_tails", []),
            resume_skipped=overrides.pop("resume_skipped", 0),
            **overrides,
        )

    def test_successful_finalization_is_atomic_and_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            progress = self._finalize(root)
            self.assertEqual(progress["status"], "COMPLETED")
            self.assertEqual(progress["active_workers"], 0)
            self.assertEqual(progress["completed_workers"], 2)
            self.assertEqual(progress["failed_workers"], 0)
            self.assertEqual(progress["completed_records"], progress["expected_records"])
            persisted = json.loads((root / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["completion_timestamp"], persisted["last_progress_timestamp"])
            self.assertFalse((root / "progress.json.tmp").exists())

    def test_failed_worker_or_heartbeat_finalization_is_failed_and_raises(self):
        cases = (
            {"worker_exit_codes": {"0": 0, "1": 1}},
            {"heartbeat_statuses": ("COMPLETED", "FAILED")},
        )
        for override in cases:
            with self.subTest(override=override), tempfile.TemporaryDirectory() as temporary:
                progress = self._finalize(Path(temporary), **override)
                self.assertEqual(progress["status"], "FAILED")
                self.assertEqual(progress["active_workers"], 0)
                self.assertGreaterEqual(progress["failed_workers"], 1)
                with self.assertRaises(dual.DualWorkerPilotError):
                    dual._require_completed_finalization(progress)

    def test_missing_conflicting_or_partial_records_cannot_finalize(self):
        cases = (
            {"expected_keys": {("full-a",), ("full-b",), ("missing",)}},
            {"duplicate_records": 1},
            {"conflicting_duplicate_records": 1},
            {"partial_tails": [{"reason": "unterminated_tail"}]},
        )
        for override in cases:
            with self.subTest(override=override), tempfile.TemporaryDirectory() as temporary:
                progress = self._finalize(Path(temporary), **override)
                self.assertEqual(progress["status"], "FAILED")
                with self.assertRaises(dual.DualWorkerPilotError):
                    dual._require_completed_finalization(progress)

    @unittest.skipUnless(
        os.environ.get("STRICT_KV_ENABLE_LOCAL_INTEGRATION") == "1"
        and os.environ.get("STRICT_KV_DUAL_WORKER_REPLAY_ROOT"),
        "requires local ignored dual-worker smoke artifacts",
    )
    def test_local_artifacts_replay_to_completed_without_mutating_source(self):
        source = Path(os.environ["STRICT_KV_DUAL_WORKER_REPLAY_ROOT"])
        source_progress_before = (source / "progress.json").read_bytes()
        paths = [source / "workers" / f"worker_{index}" / "records.jsonl" for index in range(2)]
        records, recoveries = runtime.load_unique_records(paths)
        self.assertEqual(recoveries, [])
        self.assertEqual(len(records), 28)
        with tempfile.TemporaryDirectory() as temporary:
            progress = dual._finalize_progress(
                Path(temporary), records=records, expected_keys=set(records), expected_records=28,
                context_count=4, worker_paths=[source / "workers" / f"worker_{index}" / "heartbeat.json" for index in range(2)],
                worker_exit_codes={"0": 0, "1": 0}, failures=[], partial_tails=[], resume_skipped=0,
            )
            self.assertEqual(progress["status"], "COMPLETED")
            self.assertEqual(progress["active_workers"], 0)
            self.assertEqual(progress["completed_workers"], 2)
            self.assertEqual(progress["completed_records"], 28)
            self.assertEqual(progress["expected_records"], 28)
            self.assertEqual((source / "progress.json").read_bytes(), source_progress_before)
