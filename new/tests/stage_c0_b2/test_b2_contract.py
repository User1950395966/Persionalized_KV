import hashlib
import json
from pathlib import Path
import sys
import unittest

NEW_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NEW_ROOT.parent
sys.path.insert(0, str(NEW_ROOT))
sys.path.insert(1, str(PROJECT_ROOT))

from scripts.stage_c0_b2.run_stage_c0_b_gpu_b2 import (  # noqa: E402
    B2_MANIFEST_SHA256,
    EXPECTED_CONTEXT_COUNT,
    PROTOCOL_ROOT,
    load_annotations,
    matched_contract_for_context,
    verify_protocol,
)


class B2ContractTests(unittest.TestCase):
    def test_frozen_manifest_and_balance(self):
        path = PROTOCOL_ROOT / "b2_preregistered_context_manifest.jsonl"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), B2_MANIFEST_SHA256)
        rows, matched = verify_protocol(PROTOCOL_ROOT)
        self.assertEqual(len(rows), EXPECTED_CONTEXT_COUNT)
        self.assertEqual(len(matched), EXPECTED_CONTEXT_COUNT)
        counts = {}
        for row in rows:
            key = (row["task"], row["method"])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(set(counts.values()), {20})

    def test_matched_contract_is_outcome_blind(self):
        rows, matched = verify_protocol(PROTOCOL_ROOT)
        forbidden = {"gold", "prediction", "metric", "invalid", "raw_generated_text"}
        for row in rows:
            contract = matched[row["context_id"]]
            serialized = json.dumps(contract).lower()
            self.assertTrue(all(token not in serialized for token in forbidden))
            self.assertEqual(contract, matched_contract_for_context(row))

    def test_annotation_resolution_uses_manifest_pinned_hash(self):
        rows, _ = verify_protocol(PROTOCOL_ROOT)
        selected = {(row["task"], row["method"], str(row["sample_id"])) for row in rows}
        expected = {
            (row["task"], row["method"], str(row["sample_id"])): row["annotation_sha256"]
            for row in rows
        }
        annotations = load_annotations(Path(rows[0]["annotation_source_path"]), selected, expected)
        key = ("LaMP-3", "rag", "2113")
        self.assertEqual(annotations[key]["prompt_token_ids_sha256"], next(
            row["token_ids_sha256"] for row in rows
            if (row["task"], row["method"], str(row["sample_id"])) == key
        ))


if __name__ == "__main__":
    unittest.main()
