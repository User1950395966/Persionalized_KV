from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts import run_strict_kv_method_specific_pilot_dual_worker as dual
from scripts import strict_kv_pilot_runtime as runtime
from src.kv.strict_backend.cache_state import FULL_KV_STRICT_BACKEND, H2O_STRICT_CANDIDATE, STREAMINGLLM_STRICT_CANDIDATE


class StrictKvDualWorkerResumePlanTest(unittest.TestCase):
    def test_three_of_seven_committed_runs_leave_four_and_never_repeat_strict_full(self):
        context = {
            "task": "LaMP-2", "prompt_method": "rag", "sample_key": "sample-0",
            "selection_order": 0, "prompt_sha256": "prompt-hash", "prompt_token_ids": [1, 2, 3],
        }
        generation_hash = "generation-hash"
        expected = dual._expected_keys([context], [96, 192, 384], generation_hash)
        completed_specs = [
            (FULL_KV_STRICT_BACKEND, "full"),
            (STREAMINGLLM_STRICT_CANDIDATE, 96),
            (H2O_STRICT_CANDIDATE, 96),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            for policy, budget in completed_specs:
                runtime.append_jsonl_durable(path, {
                    "task": context["task"], "prompt_method": context["prompt_method"],
                    "sample_key": context["sample_key"], "policy": policy, "budget": budget,
                    "generation_config_hash": generation_hash, "prompt_sha256": context["prompt_sha256"],
                    "worker_id": 0,
                })
            loaded, _ = runtime.load_unique_records([path])
            missing = expected - set(loaded)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(len(missing), 4)
            strict_full_key = dual._context_result_key(context, FULL_KV_STRICT_BACKEND, "full", generation_hash)
            self.assertIn(strict_full_key, loaded)
            self.assertNotIn(strict_full_key, missing)


if __name__ == "__main__":
    unittest.main()
