import tempfile
from pathlib import Path
import unittest

from scripts.validate_stage_b4_full_data_v2 import _read_jsonl
from src.stage_b3.runtime_artifact_consumer import RuntimeContractError


class StageB4FullDataValidatorV2Tests(unittest.TestCase):
    def test_absent_optional_worker_failure_file_is_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "workers" / "worker_0" / "failures.jsonl"
            self.assertEqual(_read_jsonl(path), [])

    def test_absent_required_jsonl_still_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records" / "records.jsonl"
            with self.assertRaises(RuntimeContractError):
                _read_jsonl(path)

    def test_malformed_existing_failure_file_still_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "failures" / "failures.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaises(RuntimeContractError):
                _read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
