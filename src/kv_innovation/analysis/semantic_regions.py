"""Exact, no-retokenization semantic annotations for frozen Qwen prompts."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


CANONICAL_REGIONS = (
    "SYSTEM_OR_TASK_INSTRUCTION",
    "USER_PROFILE",
    "RETRIEVED_HISTORY",
    "ICL_HISTORY",
    "CURRENT_QUERY",
    "CURRENT_CONTENT",
    "CANDIDATE_OR_LABEL_SPACE",
    "OUTPUT_CONSTRAINT",
    "STRUCTURAL_DELIMITER",
    "OTHER",
)


def canonical_hash(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CharRegion:
    char_start: int
    char_end: int
    region: str
    component: str


@dataclass(frozen=True)
class TokenRegion:
    token_index: int
    token_id: int
    token_string: str
    decoded_piece: str
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    primary_region: str | None
    region_overlap_fractions: dict[str, float]
    boundary_ambiguous: bool
    utf8_boundary_ambiguous: bool


def _append(spans: list[CharRegion], start: int, end: int, region: str, component: str) -> None:
    if end < start:
        raise RuntimeError(f"NEGATIVE_REGION_SPAN: {component}")
    if end == start:
        return
    spans.append(CharRegion(start, end, region, component))


def _unique_index(text: str, marker: str, start: int = 0) -> int:
    first = text.find(marker, start)
    if first < 0:
        raise RuntimeError(f"MISSING_EXACT_STRUCTURAL_MARKER: {marker!r}")
    if text.find(marker, first + 1) >= 0:
        raise RuntimeError(f"NON_UNIQUE_EXACT_STRUCTURAL_MARKER: {marker!r}")
    return first


def _partition_task_instruction(text: str, task: str, base: int) -> list[CharRegion]:
    spans: list[CharRegion] = []
    if task == "LaMP-1":
        prefix = (
            "You are given an author's historical papers and a current citation-identification query.\n"
            "Select the most appropriate citation/reference for the current query from the candidate options.\n"
        )
        if text.startswith(prefix):
            qmark = "Current query:\n"
            cmark = "\nCandidates:\n"
            output = (
                "\nAnswer with only the correct candidate label. Do not explain.\n"
                "Answer:"
            )
            if not text.endswith(output):
                raise RuntimeError("LAMP1_OUTPUT_CONSTRAINT_MISMATCH")
            q0 = len(prefix)
            if not text.startswith(qmark, q0):
                raise RuntimeError("LAMP1_CURRENT_QUERY_MARKER_MISMATCH")
            c0 = _unique_index(text, cmark, q0 + len(qmark))
            out0 = len(text) - len(output)
            if c0 >= out0:
                raise RuntimeError("LAMP1_REGION_ORDER_MISMATCH")
            _append(spans, base, base + len(prefix), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
            _append(spans, base + q0, base + q0 + len(qmark), "STRUCTURAL_DELIMITER", "current_query_marker")
            _append(spans, base + q0 + len(qmark), base + c0, "CURRENT_QUERY", "current_query")
            _append(spans, base + c0, base + c0 + len(cmark), "STRUCTURAL_DELIMITER", "candidate_marker")
            _append(spans, base + c0 + len(cmark), base + out0, "CANDIDATE_OR_LABEL_SPACE", "candidate_space")
            _append(spans, base + out0, base + len(text), "OUTPUT_CONSTRAINT", "output_constraint")
            return spans
        prefix = "Identify the most appropriate citation/reference for the following query.\n"
        output = "\nAnswer with only the citation/reference label. Do not explain.\nAnswer:"
        if not text.startswith(prefix) or not text.endswith(output):
            raise RuntimeError("LAMP1_FALLBACK_TEMPLATE_MISMATCH")
        _append(spans, base, base + len(prefix), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
        _append(spans, base + len(prefix), base + len(text) - len(output), "CURRENT_QUERY", "current_query")
        _append(spans, base + len(text) - len(output), base + len(text), "OUTPUT_CONSTRAINT", "output_constraint")
        return spans

    if task == "LaMP-2":
        variants = (
            (
                "Which category does this article relate to among the following categories? ",
                "Just answer with the category name without further explanation.\n",
                "categories: [",
                "]\narticle: ",
                "\nCategory:",
            ),
            (
                "Which tag does this movie relate to among the following tags? ",
                "Just answer with the tag name without further explanation.\n",
                "tags: [",
                "]\ndescription: ",
                "\nTag:",
            ),
        )
        for definition, constraint, label_marker, content_marker, output in variants:
            prefix = definition + constraint + label_marker
            if not text.startswith(prefix):
                continue
            split = _unique_index(text, content_marker, len(prefix))
            if not text.endswith(output):
                raise RuntimeError("LAMP2_OUTPUT_CONSTRAINT_MISMATCH")
            out0 = len(text) - len(output)
            _append(spans, base, base + len(definition), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
            _append(spans, base + len(definition), base + len(definition + constraint), "OUTPUT_CONSTRAINT", "verbal_output_constraint")
            _append(spans, base + len(definition + constraint), base + len(prefix), "STRUCTURAL_DELIMITER", "label_space_marker")
            _append(spans, base + len(prefix), base + split, "CANDIDATE_OR_LABEL_SPACE", "label_space")
            _append(spans, base + split, base + split + len(content_marker), "STRUCTURAL_DELIMITER", "current_content_marker")
            _append(spans, base + split + len(content_marker), base + out0, "CURRENT_CONTENT", "current_content")
            _append(spans, base + out0, base + len(text), "OUTPUT_CONSTRAINT", "answer_prefix")
            return spans
        raise RuntimeError("LAMP2_TEMPLATE_MISMATCH")

    if task == "LaMP-3":
        definition = "What is the score of the following review on a "
        scale = "scale of 1 to 5"
        constraint = "? Just answer with 1, 2, 3, 4, or 5 without further explanation.\n"
        marker = "review: "
        output = "\nScore:"
        prefix = definition + scale + constraint + marker
        if not text.startswith(prefix) or not text.endswith(output):
            raise RuntimeError("LAMP3_TEMPLATE_MISMATCH")
        out0 = len(text) - len(output)
        cursor = base
        _append(spans, cursor, cursor + len(definition), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
        cursor += len(definition)
        _append(spans, cursor, cursor + len(scale), "CANDIDATE_OR_LABEL_SPACE", "rating_scale")
        cursor += len(scale)
        _append(spans, cursor, cursor + len(constraint), "OUTPUT_CONSTRAINT", "verbal_output_constraint")
        cursor += len(constraint)
        _append(spans, cursor, cursor + len(marker), "STRUCTURAL_DELIMITER", "current_content_marker")
        cursor += len(marker)
        _append(spans, cursor, base + out0, "CURRENT_CONTENT", "current_content")
        _append(spans, base + out0, base + len(text), "OUTPUT_CONSTRAINT", "answer_prefix")
        return spans

    if task == "LaMP-5":
        definition = "Generate a title for the following abstract of a paper.\n"
        marker = "Abstract: "
        output = "\nTitle:"
        if not text.startswith(definition + marker) or not text.endswith(output):
            raise RuntimeError("LAMP5_TEMPLATE_MISMATCH")
        out0 = len(text) - len(output)
        _append(spans, base, base + len(definition), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
        _append(spans, base + len(definition), base + len(definition + marker), "STRUCTURAL_DELIMITER", "current_content_marker")
        _append(spans, base + len(definition + marker), base + out0, "CURRENT_CONTENT", "current_content")
        _append(spans, base + out0, base + len(text), "OUTPUT_CONSTRAINT", "answer_prefix")
        return spans

    if task == "LaMP-7":
        definition = "Rewrite the following tweet in the user's writing style while preserving its original meaning.\n"
        constraint = "Only output the rewritten tweet. Do not explain.\n"
        marker = "Original tweet:\n"
        output = "\nRewritten tweet:"
        prefix = definition + constraint + marker
        if not text.startswith(prefix) or not text.endswith(output):
            raise RuntimeError("LAMP7_TEMPLATE_MISMATCH")
        out0 = len(text) - len(output)
        _append(spans, base, base + len(definition), "SYSTEM_OR_TASK_INSTRUCTION", "task_definition")
        _append(spans, base + len(definition), base + len(definition + constraint), "OUTPUT_CONSTRAINT", "verbal_output_constraint")
        _append(spans, base + len(definition + constraint), base + len(prefix), "STRUCTURAL_DELIMITER", "current_content_marker")
        _append(spans, base + len(prefix), base + out0, "CURRENT_CONTENT", "current_content")
        _append(spans, base + out0, base + len(text), "OUTPUT_CONSTRAINT", "answer_prefix")
        return spans
    raise RuntimeError(f"UNSUPPORTED_TASK: {task}")


def partition_raw_prompt(raw_prompt: str, task: str, method: str, base: int = 0) -> list[CharRegion]:
    spans: list[CharRegion] = []
    if method in {"rag", "icl_recent"}:
        opening = "### User History\n"
        divider = "\n\n### User Instruction\n"
        if not raw_prompt.startswith(opening):
            raise RuntimeError(f"{method.upper()}_PROMPT_OPENING_MISMATCH")
        split = _unique_index(raw_prompt, divider, len(opening))
        history_region = "RETRIEVED_HISTORY" if method == "rag" else "ICL_HISTORY"
        _append(spans, base, base + len(opening), "STRUCTURAL_DELIMITER", "history_marker")
        _append(spans, base + len(opening), base + split, history_region, "history")
        _append(spans, base + split, base + split + len(divider), "STRUCTURAL_DELIMITER", "instruction_marker")
        spans.extend(_partition_task_instruction(raw_prompt[split + len(divider):], task, base + split + len(divider)))
    elif method == "no_profile":
        opening = "### User Instruction\n"
        if not raw_prompt.startswith(opening):
            raise RuntimeError("NO_PROFILE_PROMPT_OPENING_MISMATCH")
        _append(spans, base, base + len(opening), "STRUCTURAL_DELIMITER", "instruction_marker")
        spans.extend(_partition_task_instruction(raw_prompt[len(opening):], task, base + len(opening)))
    elif method == "proper_style_pag":
        opening = "[User Profile]\n"
        hmark = "\n\n[Relevant User History]\n"
        tmark = "\n\n[Current Task]\n"
        imark = "\n\n[Instruction]\n"
        if not raw_prompt.startswith(opening):
            raise RuntimeError("PAG_PROMPT_OPENING_MISMATCH")
        h0 = _unique_index(raw_prompt, hmark, len(opening))
        t0 = _unique_index(raw_prompt, tmark, h0 + len(hmark))
        i0 = _unique_index(raw_prompt, imark, t0 + len(tmark))
        _append(spans, base, base + len(opening), "STRUCTURAL_DELIMITER", "profile_marker")
        _append(spans, base + len(opening), base + h0, "USER_PROFILE", "user_profile")
        _append(spans, base + h0, base + h0 + len(hmark), "STRUCTURAL_DELIMITER", "history_marker")
        _append(spans, base + h0 + len(hmark), base + t0, "RETRIEVED_HISTORY", "retrieved_history")
        _append(spans, base + t0, base + t0 + len(tmark), "STRUCTURAL_DELIMITER", "current_task_marker")
        spans.extend(_partition_task_instruction(raw_prompt[t0 + len(tmark):i0], task, base + t0 + len(tmark)))
        _append(spans, base + i0, base + i0 + len(imark), "STRUCTURAL_DELIMITER", "pag_instruction_marker")
        _append(spans, base + i0 + len(imark), base + len(raw_prompt), "OUTPUT_CONSTRAINT", "pag_meta_instruction")
    else:
        raise RuntimeError(f"UNSUPPORTED_PROMPT_METHOD: {method}")
    _validate_partition(spans, base, base + len(raw_prompt))
    return spans


def partition_rendered_prompt(rendered: str, raw_prompt: str, task: str, method: str) -> list[CharRegion]:
    system_open = "<|im_start|>system\n"
    system_close_user_open = "<|im_end|>\n<|im_start|>user\n"
    assistant_suffix = "<|im_end|>\n<|im_start|>assistant\n"
    if not rendered.startswith(system_open) or not rendered.endswith(assistant_suffix):
        raise RuntimeError("CHAT_TEMPLATE_STRUCTURE_MISMATCH")
    user0 = _unique_index(rendered, system_close_user_open, len(system_open))
    raw0 = user0 + len(system_close_user_open)
    if rendered[raw0:len(rendered) - len(assistant_suffix)] != raw_prompt:
        raise RuntimeError("FROZEN_RAW_PROMPT_NOT_EXACTLY_EMBEDDED")
    spans: list[CharRegion] = []
    _append(spans, 0, len(system_open), "STRUCTURAL_DELIMITER", "chat_system_open")
    _append(spans, len(system_open), user0, "SYSTEM_OR_TASK_INSTRUCTION", "chat_system_instruction")
    _append(spans, user0, raw0, "STRUCTURAL_DELIMITER", "chat_system_close_user_open")
    spans.extend(partition_raw_prompt(raw_prompt, task, method, raw0))
    _append(spans, len(rendered) - len(assistant_suffix), len(rendered), "STRUCTURAL_DELIMITER", "chat_assistant_prefix")
    _validate_partition(spans, 0, len(rendered))
    return spans


def _validate_partition(spans: Iterable[CharRegion], expected_start: int, expected_end: int) -> None:
    cursor = expected_start
    for span in sorted(spans, key=lambda row: (row.char_start, row.char_end)):
        if span.region not in CANONICAL_REGIONS:
            raise RuntimeError(f"UNKNOWN_CANONICAL_REGION: {span.region}")
        if span.char_start != cursor:
            raise RuntimeError(f"REGION_PARTITION_GAP_OR_OVERLAP: expected={cursor} got={span.char_start}")
        cursor = span.char_end
    if cursor != expected_end:
        raise RuntimeError(f"REGION_PARTITION_INCOMPLETE: expected={expected_end} got={cursor}")


def bytes_to_unicode_decoder() -> dict[str, int]:
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), ord("ÿ") + 1))
    unicode_values = list(byte_values)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            unicode_values.append(256 + extra)
            extra += 1
    return {chr(codepoint): byte for byte, codepoint in zip(byte_values, unicode_values)}


class FrozenByteLevelDecoder:
    def __init__(self, tokenizer_json_path: Path):
        payload = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        if payload.get("model", {}).get("type") != "BPE" or payload.get("decoder", {}).get("type") != "ByteLevel":
            raise RuntimeError("UNSUPPORTED_TOKENIZER_CONTRACT")
        normalizer = payload.get("normalizer", {})
        if normalizer.get("type") not in {None, "NFC"}:
            raise RuntimeError(f"UNSUPPORTED_TOKENIZER_NORMALIZER: {normalizer.get('type')}")
        self.normalizer_type = normalizer.get("type")
        self.id_to_token = {int(idx): token for token, idx in payload["model"]["vocab"].items()}
        self.special = {int(row["id"]): str(row["content"]) for row in payload.get("added_tokens", [])}
        self.byte_decoder = bytes_to_unicode_decoder()

    def token_bytes(self, token_id: int) -> tuple[str, bytes]:
        if token_id in self.special:
            token = self.special[token_id]
            return token, token.encode("utf-8")
        if token_id not in self.id_to_token:
            raise RuntimeError(f"UNKNOWN_FROZEN_TOKEN_ID: {token_id}")
        token = self.id_to_token[token_id]
        try:
            return token, bytes(self.byte_decoder[char] for char in token)
        except KeyError as exc:
            raise RuntimeError(f"NON_BYTELEVEL_TOKEN_STRING: id={token_id}") from exc

    def decode_with_byte_spans(self, token_ids: list[int]) -> tuple[str, list[tuple[str, bytes, int, int]]]:
        rows = []
        chunks = []
        cursor = 0
        for token_id in token_ids:
            token, raw = self.token_bytes(int(token_id))
            rows.append((token, raw, cursor, cursor + len(raw)))
            chunks.append(raw)
            cursor += len(raw)
        combined = b"".join(chunks)
        try:
            decoded = combined.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RuntimeError("FROZEN_TOKEN_SEQUENCE_INVALID_UTF8") from exc
        return decoded, rows


def _char_byte_ranges(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    boundaries = [0]
    ranges = []
    cursor = 0
    for char in text:
        end = cursor + len(char.encode("utf-8"))
        ranges.append((cursor, end))
        boundaries.append(end)
        cursor = end
    return boundaries, ranges


def annotate_frozen_prompt(
    decoder: FrozenByteLevelDecoder,
    token_ids: list[int],
    rendered_prompt: str,
    raw_prompt: str,
    task: str,
    method: str,
) -> dict:
    frozen_before = list(token_ids)
    decoded, token_rows = decoder.decode_with_byte_spans(token_ids)
    if decoded == rendered_prompt:
        aligned_rendered = rendered_prompt
        aligned_raw = unicodedata.normalize("NFC", raw_prompt) if decoder.normalizer_type == "NFC" else raw_prompt
        normalization_difference = aligned_raw != raw_prompt
        reconstruction_status = (
            "PASS_EXPLICIT_TOKENIZER_NFC_NORMALIZATION"
            if normalization_difference else "PASS_EXACT"
        )
    elif decoder.normalizer_type == "NFC" and unicodedata.normalize("NFC", rendered_prompt) == decoded:
        aligned_rendered = decoded
        aligned_raw = unicodedata.normalize("NFC", raw_prompt)
        reconstruction_status = "PASS_EXPLICIT_TOKENIZER_NFC_NORMALIZATION"
        normalization_difference = True
    else:
        raise RuntimeError("FROZEN_TOKEN_DECODE_RENDERED_PROMPT_MISMATCH")
    char_regions = partition_rendered_prompt(aligned_rendered, aligned_raw, task, method)
    boundaries, char_ranges = _char_byte_ranges(aligned_rendered)
    byte_regions = [
        (boundaries[row.char_start], boundaries[row.char_end], row.region)
        for row in char_regions
    ]
    boundary_set = set(boundaries)
    annotations: list[TokenRegion] = []
    ambiguous_count = 0
    for index, (token_string, raw, byte_start, byte_end) in enumerate(token_rows):
        overlapping_chars = [idx for idx, (start, end) in enumerate(char_ranges) if end > byte_start and start < byte_end]
        if not overlapping_chars:
            raise RuntimeError(f"TOKEN_WITHOUT_CHARACTER_COVERAGE: {index}")
        char_start = overlapping_chars[0]
        char_end = overlapping_chars[-1] + 1
        overlap_bytes: dict[str, int] = {}
        for start, end, region in byte_regions:
            overlap = max(0, min(byte_end, end) - max(byte_start, start))
            if overlap:
                overlap_bytes[region] = overlap_bytes.get(region, 0) + overlap
        if sum(overlap_bytes.values()) != byte_end - byte_start:
            raise RuntimeError(f"TOKEN_REGION_BYTE_COVERAGE_MISMATCH: {index}")
        fractions = {key: value / max(1, len(raw)) for key, value in sorted(overlap_bytes.items())}
        utf8_ambiguous = byte_start not in boundary_set or byte_end not in boundary_set
        boundary_ambiguous = len(fractions) != 1 or utf8_ambiguous
        primary = next(iter(fractions)) if len(fractions) == 1 and not boundary_ambiguous else None
        if boundary_ambiguous:
            ambiguous_count += 1
        annotations.append(TokenRegion(
            token_index=index,
            token_id=int(token_ids[index]),
            token_string=token_string,
            decoded_piece=raw.decode("utf-8", errors="replace"),
            byte_start=byte_start,
            byte_end=byte_end,
            char_start=char_start,
            char_end=char_end,
            primary_region=primary,
            region_overlap_fractions=fractions,
            boundary_ambiguous=boundary_ambiguous,
            utf8_boundary_ambiguous=utf8_ambiguous,
        ))
    if token_ids != frozen_before:
        raise RuntimeError("FROZEN_TOKEN_IDS_MODIFIED")
    region_weights = {region: [0.0] * len(token_ids) for region in CANONICAL_REGIONS}
    for token in annotations:
        for region, fraction in token.region_overlap_fractions.items():
            region_weights[region][token.token_index] = fraction
    total_weight = sum(sum(values) for values in region_weights.values())
    if abs(total_weight - len(token_ids)) > 1e-8:
        raise RuntimeError("REGION_ANNOTATION_TOKEN_WEIGHT_COVERAGE_MISMATCH")
    return {
        "schema_version": 1,
        "task": task,
        "method": method,
        "prompt_token_count": len(token_ids),
        "prompt_token_ids_sha256": canonical_hash(token_ids),
        "decoded_prompt_exact_match": decoded == rendered_prompt,
        "prompt_reconstruction_status": reconstruction_status,
        "tokenizer_normalizer": decoder.normalizer_type,
        "tokenizer_normalization_difference": normalization_difference,
        "saved_rendered_prompt_char_count": len(rendered_prompt),
        "aligned_decoded_prompt_char_count": len(aligned_rendered),
        "region_annotation_coverage": 1.0,
        "boundary_ambiguous_token_count": ambiguous_count,
        "char_regions": [asdict(row) for row in char_regions],
        "tokens": [asdict(row) for row in annotations],
        "region_weights": region_weights,
    }
