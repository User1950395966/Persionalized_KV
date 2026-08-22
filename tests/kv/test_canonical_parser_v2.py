"""Unit tests for the isolated Stage A canonicalization parser."""

from __future__ import annotations

import inspect
import unittest

from src.evaluation.canonical_parser_v2 import canonicalize


class CanonicalParserV2Test(unittest.TestCase):
    def test_deterministic(self):
        values = [canonicalize("LaMP-1", "Answer: [2]", ["[1]", "[2]"], []) for _ in range(10)]
        self.assertTrue(all(value == values[0] for value in values))

    def test_api_is_gold_blind(self):
        names = set(inspect.signature(canonicalize).parameters)
        self.assertEqual(names, {"task", "raw_text", "allowed_labels", "rating_space"})
        forbidden = {"gold", "metric", "correctness", "sibling", "strict_full"}
        self.assertFalse(names & forbidden)

    def test_exact_wrapper_recovery(self):
        result = canonicalize("LaMP-1", "Final answer: ([2])", ["[1]", "[2]"], [])
        self.assertTrue(result.valid)
        self.assertEqual(result.prediction, "[2]")
        self.assertEqual(result.rule_id, "V2_SINGLE_WRAPPER_EXACT_LABEL")

    def test_multiple_label_rejection(self):
        result = canonicalize("LaMP-1", "[1] or [2]", ["[1]", "[2]"], [])
        self.assertFalse(result.valid)
        self.assertTrue(result.ambiguity)
        self.assertEqual(result.audit_category, "AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS")

    def test_out_of_space_and_fuzzy_rejection(self):
        out_of_space = canonicalize("LaMP-2", "technology news", ["technology", "style"], [])
        fuzzy = canonicalize("LaMP-2", "technlogy", ["technology", "style"], [])
        self.assertFalse(out_of_space.valid)
        self.assertFalse(fuzzy.valid)

    def test_numeric_safety(self):
        self.assertEqual(canonicalize("LaMP-3", "Rating: 4.0", [], [1, 2, 3, 4, 5]).prediction, "4")
        self.assertFalse(canonicalize("LaMP-3", "4.7", [], [1, 2, 3, 4, 5]).valid)
        self.assertFalse(canonicalize("LaMP-3", "0", [], [1, 2, 3, 4, 5]).valid)
        self.assertFalse(canonicalize("LaMP-3", "3 or 4", [], [1, 2, 3, 4, 5]).valid)
        self.assertFalse(canonicalize("LaMP-3", "4.6", [], [1, 2, 3, 4, 5]).valid)

    def test_open_generation_preservation(self):
        raw = "Title: A Stable Result\n"
        result = canonicalize("LaMP-5", raw, [], [])
        self.assertTrue(result.valid)
        self.assertEqual(result.prediction, raw)
        self.assertEqual(result.rule_id, "V2_OPEN_GENERATION_PRESERVED")

    def test_rejection_audit_categories_do_not_recover(self):
        self.assertEqual(canonicalize("LaMP-1", "None", ["[1]", "[2]"], []).audit_category, "EMPTY_OR_NONANSWER")
        self.assertEqual(canonicalize("LaMP-2", "Fashion & Style", ["style & beauty", "science & technology"], []).audit_category, "SEMANTIC_PARAPHRASE_ONLY")
        self.assertTrue(canonicalize("LaMP-2", "style & technology", ["style & beauty", "science & technology"], []).ambiguity)

if __name__ == "__main__":
    unittest.main()
