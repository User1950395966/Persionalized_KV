"""Gold-blind deterministic canonicalization for offline Stage A sensitivity analysis.

This module is separate from the runner's frozen parser v1. It removes only a
small, documented set of transport-format wrappers around a complete legal
answer and never attempts semantic interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
import unicodedata
from typing import Sequence


PARSER_NAME = "parser_v2_canonicalized"
PARSER_VERSION = "2.0.2"
RULE_IDS = (
    "V2_IDENTITY_EXACT_LABEL",
    "V2_SINGLE_WRAPPER_EXACT_LABEL",
    "V2_SINGLE_SUFFIX_PUNCTUATION_EXACT_LABEL",
    "V2_NUMERIC_EXACT_INTEGER",
    "V2_NUMERIC_INTEGER_DECIMAL",
    "V2_OVERLAY_PRESERVE_V1_VALID",
    "V2_OPEN_GENERATION_PRESERVED",
)
_WRAPPER_PREFIXES = ("answer:", "final answer:", "label:", "category:", "rating:", "score:")
_PAIRS = (("\"", "\""), ("'", "'"), ("`", "`"), ("(", ")"))
_TRAILING_PUNCTUATION = ".!?"
_NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")


@dataclass(frozen=True)
class CanonicalizationResult:
    """A deterministic, auditable parser-v2 outcome."""

    prediction: str | None
    valid: bool
    parse_status: str
    rule_id: str | None
    reason: str
    audit_category: str
    normalized_text: str
    ambiguity: bool


def _normalize_text(raw_text: object) -> str:
    return unicodedata.normalize("NFKC", str(raw_text or "")).replace("\r\n", "\n").replace("\r", "\n").strip()


def _unique_labels(labels: Sequence[object]) -> list[str]:
    result: list[str] = []
    for value in labels:
        label = _normalize_text(value)
        if label and label not in result:
            result.append(label)
    return result


def _exact_label(text: str, legal_labels: Sequence[str]) -> str | None:
    matches = [label for label in legal_labels if text == label]
    return matches[0] if len(matches) == 1 else None


def _strip_one_balanced_wrapper(text: str) -> tuple[str, bool]:
    for left, right in _PAIRS:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            return text[1:-1].strip(), True
    return text, False


def _strip_one_whitelisted_prefix(text: str) -> tuple[str, bool]:
    lowered = text.casefold()
    for prefix in _WRAPPER_PREFIXES:
        if lowered.startswith(prefix):
            return text[len(prefix):].strip(), True
    return text, False


def _label_mentions(text: str, legal_labels: Sequence[str]) -> set[str]:
    """Find whole-label mentions for rejection only, never to choose an answer."""

    mentions: set[str] = set()
    for label in legal_labels:
        pattern = r"(?<!\w)" + re.escape(label) + r"(?!\w)"
        if label and re.search(pattern, text):
            mentions.add(label)
    return mentions


def _label_token_candidates(text: str, legal_labels: Sequence[str]) -> set[str]:
    """Classify rejected text without mapping it to a legal label."""

    tokens = set(re.findall(r"[a-z0-9]+", text.casefold()))
    candidates: set[str] = set()
    for label in legal_labels:
        label_tokens = set(re.findall(r"[a-z0-9]+", label.casefold()))
        if tokens & label_tokens:
            candidates.add(label)
    return candidates


def _invalid(text: str, legal_labels: Sequence[str], *, numeric: bool = False) -> CanonicalizationResult:
    mentions = _label_mentions(text, legal_labels)
    numeric_mentions = _NUMBER_PATTERN.findall(text) if numeric else []
    token_candidates = _label_token_candidates(text, legal_labels)
    nonanswer = {"none", "[none]", "n/a", "na", "not applicable"}
    if len(mentions) > 1 or (numeric and len(set(numeric_mentions)) > 1) or len(token_candidates) > 1:
        category, reason, ambiguity = "AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS", "multiple legal-output cues are present; no cue is selected", True
    elif not text or text.casefold() in nonanswer:
        category, reason, ambiguity = "EMPTY_OR_NONANSWER", "output contains no task answer", False
    elif numeric and not numeric_mentions:
        category, reason, ambiguity = "EMPTY_OR_NONANSWER", "rating output contains explanation but no numeric answer", False
    elif numeric and numeric_mentions:
        category, reason, ambiguity = "OUT_OF_LABEL_SPACE", "numeric output is not an exact legal discrete rating", False
    elif mentions or token_candidates:
        category, reason, ambiguity = "SEMANTIC_PARAPHRASE_ONLY", "output has label-like wording but lacks an exact deterministic mapping", False
    else:
        category, reason, ambiguity = "OUT_OF_LABEL_SPACE", "output is not an exact legal task output", False
    return CanonicalizationResult(None, False, "invalid", None, reason, category, text, ambiguity)


def _canonicalize_label(text: str, legal_labels: Sequence[str]) -> CanonicalizationResult:
    direct = _exact_label(text, legal_labels)
    if direct is not None:
        return CanonicalizationResult(direct, True, "valid", "V2_IDENTITY_EXACT_LABEL", "complete exact legal label", "EXACT_VALID", text, False)
    candidate, had_prefix = _strip_one_whitelisted_prefix(text)
    candidate, had_pair = _strip_one_balanced_wrapper(candidate)
    matched = _exact_label(candidate, legal_labels)
    if matched is not None and (had_prefix or had_pair):
        return CanonicalizationResult(matched, True, "valid", "V2_SINGLE_WRAPPER_EXACT_LABEL", "one whitelisted wrapper around a complete exact legal label", "RECOVERABLE_EXACT_WRAPPER", candidate, False)
    if candidate.endswith(tuple(_TRAILING_PUNCTUATION)):
        punctured = candidate[:-1].strip()
        matched = _exact_label(punctured, legal_labels)
        if matched is not None:
            return CanonicalizationResult(matched, True, "valid", "V2_SINGLE_SUFFIX_PUNCTUATION_EXACT_LABEL", "one suffix punctuation mark after a complete exact legal label", "RECOVERABLE_EXACT_WRAPPER", punctured, False)
    return _invalid(text, legal_labels)


def _canonicalize_rating(text: str, rating_space: Sequence[object]) -> CanonicalizationResult:
    legal_values = sorted({int(value) for value in rating_space})
    legal_labels = [str(value) for value in legal_values]
    candidate, had_prefix = _strip_one_whitelisted_prefix(text)
    candidate, had_pair = _strip_one_balanced_wrapper(candidate)
    if candidate.endswith(tuple(_TRAILING_PUNCTUATION)):
        candidate = candidate[:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", candidate):
        return _invalid(text, legal_labels, numeric=True)
    try:
        value = Decimal(candidate)
    except InvalidOperation:
        return _invalid(text, legal_labels, numeric=True)
    if value != value.to_integral_value():
        return CanonicalizationResult(None, False, "invalid", None, "non-integer numeric answer cannot be rounded", "OUT_OF_LABEL_SPACE", candidate, False)
    integer = int(value)
    if integer not in legal_values:
        return CanonicalizationResult(None, False, "invalid", None, "integer rating is outside the frozen legal rating space", "OUT_OF_LABEL_SPACE", candidate, False)
    rule = "V2_NUMERIC_INTEGER_DECIMAL" if "." in candidate else "V2_NUMERIC_EXACT_INTEGER"
    category = "RECOVERABLE_EXPLICIT_NUMERIC_WRAPPER" if had_prefix or had_pair or rule == "V2_NUMERIC_INTEGER_DECIMAL" else "EXACT_VALID"
    return CanonicalizationResult(str(integer), True, "valid", rule, "unique exact legal integer rating", category, candidate, False)


def canonicalize(task: str, raw_text: object, allowed_labels: Sequence[object], rating_space: Sequence[object]) -> CanonicalizationResult:
    """Canonicalize raw output without gold, metrics, correctness, or siblings."""

    text = _normalize_text(raw_text)
    if task in {"LaMP-5", "LaMP-7"}:
        if not text:
            return CanonicalizationResult(None, False, "invalid", None, "empty open-generation output", "EMPTY_OR_NONANSWER", text, False)
        return CanonicalizationResult(str(raw_text), True, "valid", "V2_OPEN_GENERATION_PRESERVED", "open-generation output preserved exactly", "EXACT_VALID", text, False)
    if task == "LaMP-3":
        return _canonicalize_rating(text, rating_space)
    return _canonicalize_label(text, _unique_labels(allowed_labels))
