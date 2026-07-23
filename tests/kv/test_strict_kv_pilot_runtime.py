from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts import strict_kv_pilot_runtime as runtime


def _record(*, policy="full_kv_strict_backend", budget="full", value="x"):
    return {
        "task": "LaMP-2",
        "prompt_method": "rag",
        "sample_key": "sample-1",
        "policy": policy,
        "budget": budget,
        "generation_config_hash": "generation-hash",
        "prompt_sha256": "prompt-hash",
        "value": value,
    }


class StrictKvPilotRuntimeTest(unittest.TestCase):
    def test_durable_record_round_trip_and_canonical_budget_rules(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            timing = runtime.append_jsonl_durable(path, _record())
            self.assertGreaterEqual(timing["serialization_seconds"], 0.0)
            self.assertGreaterEqual(timing["fsync_seconds"], 0.0)
            loaded, partial = runtime.scan_jsonl(path, allow_incomplete_tail=False)
            self.assertIsNone(partial)
            self.assertEqual(loaded, [_record()])
            self.assertEqual(runtime.canonical_record_key(loaded[0])[4], "full")
            compressed = _record(policy="h2o_strict_candidate", budget=192)
            self.assertEqual(runtime.canonical_record_key(compressed)[4], 192)

    def test_partial_tail_is_backed_up_and_excluded_on_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "records.jsonl"
            runtime.append_jsonl_durable(path, _record())
            with path.open("ab") as handle:
                handle.write(b'{"task":"partial"')
            recovery = runtime.recover_incomplete_tail(path, root / "recovery")
            self.assertIsNotNone(recovery)
            self.assertTrue(Path(recovery["backup_path"]).is_file())
            rows, partial = runtime.scan_jsonl(path, allow_incomplete_tail=False)
            self.assertIsNone(partial)
            self.assertEqual(rows, [_record()])

    def test_duplicate_and_conflicting_records_fail_loudly(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            runtime.append_jsonl_durable(path, _record())
            runtime.append_jsonl_durable(path, _record())
            with self.assertRaises(runtime.DuplicateRecordError):
                runtime.load_unique_records([path])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            runtime.append_jsonl_durable(path, _record(value="first"))
            runtime.append_jsonl_durable(path, _record(value="second"))
            with self.assertRaises(runtime.ConflictingDuplicateRecord):
                runtime.load_unique_records([path])

    def test_deterministic_two_worker_partition_is_complete_and_disjoint(self):
        contexts = [
            {"task": "LaMP-2", "prompt_method": "rag", "sample_key": f"sample-{index}", "selection_order": index}
            for index in range(50)
        ]
        assignments = runtime.partition_contexts(contexts, 2)
        self.assertEqual([len(rows) for rows in assignments], [25, 25])
        self.assertEqual([row["selection_order"] for row in assignments[0]], list(range(0, 50, 2)))
        self.assertEqual([row["selection_order"] for row in assignments[1]], list(range(1, 50, 2)))
        all_keys = [row["sample_key"] for rows in assignments for row in rows]
        self.assertEqual(len(all_keys), len(set(all_keys)), 50)

    def test_atomic_heartbeat_replaces_valid_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "heartbeat.json"
            writer = runtime.HeartbeatWriter(path, {"status": "STARTING", "worker_id": 0}, interval_seconds=30)
            writer.write_now()
            writer.update(status="RUNNING", completed_records=3)
            writer.write_now()
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "RUNNING")
            self.assertEqual(payload["completed_records"], 3)
            self.assertIn("timestamp_utc", payload)


if __name__ == "__main__":
    unittest.main()
