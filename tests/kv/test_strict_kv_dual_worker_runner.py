from __future__ import annotations

import unittest

from scripts import run_strict_kv_method_specific_pilot_dual_worker as dual
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import H2O_STRICT_CANDIDATE, STREAMINGLLM_STRICT_CANDIDATE


class StrictKvDualWorkerRunnerTest(unittest.TestCase):
    def _context(self, order: int, task: str = "LaMP-2", method: str = "rag") -> dict:
        return {
            "task": task,
            "prompt_method": method,
            "sample_key": f"sample-{order}",
            "selection_order": order,
            "prompt_sha256": f"prompt-{order}",
            "prompt_token_ids": [1, 2, 3],
        }

    def test_engineering_smoke_scope_and_expected_keys_are_exact(self):
        contexts = [self._context(index) for index in range(4)]
        contexts.append(self._context(0, task="LaMP-1"))
        scope = dual._scope_smoke(contexts, [0, 1, 2, 3])
        self.assertEqual([row["selection_order"] for row in scope], [0, 1, 2, 3])
        expected = dual._expected_keys(scope, [96, 192, 384], "generation-hash")
        self.assertEqual(len(expected), 28)

    def test_policy_kwargs_preserve_strict_h2o_and_streaming_settings(self):
        context = self._context(0)
        streaming = dual._policy_kwargs(STREAMINGLLM_STRICT_CANDIDATE, 192, 4, context)
        self.assertEqual(streaming["kv_budget"], 192)
        self.assertEqual(streaming["sink_size"], 4)
        h2o = dual._policy_kwargs(H2O_STRICT_CANDIDATE, 192, 4, context)
        self.assertEqual(h2o["heavy_budget"], 96)
        self.assertEqual(h2o["recent_budget"], 96)
        self.assertEqual(h2o["h2o_prefill_mode"], PAPER_STYLE_FULL_PROMPT)
        self.assertTrue(h2o["record_retained_positions"])

    def test_shared_prefill_mode_has_no_enabled_choice(self):
        args = dual.parse_args([
            "--config", "config.yaml", "--stage", "smoke", "--output-dir", "output",
        ])
        self.assertEqual(args.shared_prefill_mode, dual.SHARED_PREFILL_OFF)
        with self.assertRaises(SystemExit):
            dual.parse_args([
                "--config", "config.yaml", "--stage", "smoke", "--output-dir", "output",
                "--shared-prefill-mode", "unsafe",
            ])


if __name__ == "__main__":
    unittest.main()
