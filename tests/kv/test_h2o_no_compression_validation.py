from __future__ import annotations

from types import SimpleNamespace
import unittest

from scripts.run_strict_kv_method_specific_pilot_50sample import (
    H2O_STRICT_CANDIDATE,
    PilotError,
    _validate_result,
)


class H2ONoCompressionValidationTest(unittest.TestCase):
    def _checks(self, **overrides):
        checks = {
            "cache_length_within_budget": True,
            "attention_score_nonempty": True,
            "attention_score_finite": True,
            "attention_score_nonzero": True,
            "attention_score_has_variance": True,
            "heavy_selection_not_zero_tie": False,
            "paper_style_prefill_valid": True,
            "compression_triggered": False,
        }
        checks.update(overrides)
        return checks

    def test_no_compression_does_not_require_selected_heavy_layout_diversity(self):
        _validate_result(
            SimpleNamespace(policy_checks=self._checks()),
            H2O_STRICT_CANDIDATE,
        )

    def test_compression_retains_heavy_layout_diversity_guard(self):
        with self.assertRaises(PilotError):
            _validate_result(
                SimpleNamespace(policy_checks=self._checks(compression_triggered=True)),
                H2O_STRICT_CANDIDATE,
            )

    def test_paper_style_prefill_guard_remains_required_without_compression(self):
        with self.assertRaises(PilotError):
            _validate_result(
                SimpleNamespace(policy_checks=self._checks(paper_style_prefill_valid=False)),
                H2O_STRICT_CANDIDATE,
            )


if __name__ == "__main__":
    unittest.main()
