"""Prompt token-region mapping and retention diagnostics.

The mapper annotates an already frozen prompt. It never changes prompt text or
token IDs. Atomic output spans are non-overlapping by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


REGION_NAMES = {
    "system_instruction",
    "task_definition",
    "output_format_instruction",
    "candidate_labels",
    "rating_range",
    "current_query",
    "user_history",
    "retrieved_history",
    "profile_summary",
    "separators",
    "assistant_prefix",
}
COMPRESSIBLE_REGION_NAMES = {"user_history", "retrieved_history", "profile_summary"}
KEY_REGION_NAMES = {
    "system_instruction",
    "task_definition",
    "output_format_instruction",
    "candidate_labels",
    "rating_range",
    "current_query",
    "assistant_prefix",
}


@dataclass(frozen=True)
class RegionSpan:
    name: str
    char_start: int
    char_end: int
    token_start: int
    token_end: int

    @property
    def token_count(self) -> int:
        return self.token_end - self.token_start

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "char_span": [self.char_start, self.char_end],
            "token_span": [self.token_start, self.token_end],
            "token_count": self.token_count,
            "protected_by_instruction_oracle": self.name not in COMPRESSIBLE_REGION_NAMES,
        }


@dataclass(frozen=True)
class PromptRegionMap:
    rendered_prompt: str
    prompt_token_ids: Tuple[int, ...]
    spans: Tuple[RegionSpan, ...]
    token_region_names: Tuple[str, ...]

    def tokens_for(self, region_name: str) -> Tuple[int, ...]:
        return tuple(index for index, name in enumerate(self.token_region_names) if name == region_name)

    def grouped_tokens(self) -> Dict[str, List[int]]:
        return {
            name: list(self.tokens_for(name))
            for name in sorted(set(self.token_region_names))
        }

    def to_dict(self) -> dict:
        return {
            "rendered_prompt_char_count": len(self.rendered_prompt),
            "prompt_token_count": len(self.prompt_token_ids),
            "spans": [span.to_dict() for span in self.spans],
            "token_indices_by_region": self.grouped_tokens(),
            "compressible_regions": sorted(COMPRESSIBLE_REGION_NAMES),
            "protected_token_count": len(protected_token_indices(self)),
        }


def _assign(labels: List[str], start: int, end: int, name: str) -> None:
    if name not in REGION_NAMES:
        raise ValueError(f"unknown prompt region: {name}")
    if start < 0 or end < start or end > len(labels):
        raise ValueError(f"invalid character span for {name}: [{start}, {end})")
    labels[start:end] = [name] * (end - start)


def _find(text: str, needle: str, start: int = 0, end: Optional[int] = None) -> Optional[Tuple[int, int]]:
    stop = len(text) if end is None else int(end)
    index = text.find(needle, int(start), stop)
    return None if index < 0 else (index, index + len(needle))


def _assign_marker(labels: List[str], text: str, marker: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    found = _find(text, marker, start, end)
    if found:
        _assign(labels, found[0], found[1], "separators")
    return found


def _structure_regions(
    rendered: str,
    raw_start: int,
    raw_end: int,
    method: str,
    labels: List[str],
) -> Tuple[int, int]:
    """Label prompt-method context and return the current task block."""
    method = str(method)
    if method == "proper_style_pag":
        profile_header = _assign_marker(labels, rendered, "[User Profile]\n", raw_start, raw_end)
        history_header = _assign_marker(labels, rendered, "[Relevant User History]\n", raw_start, raw_end)
        task_header = _assign_marker(labels, rendered, "[Current Task]\n", raw_start, raw_end)
        instruction_header = _assign_marker(labels, rendered, "\n\n[Instruction]\n", raw_start, raw_end)
        if not all((profile_header, history_header, task_header, instruction_header)):
            raise ValueError("proper_style_pag prompt is missing a frozen structural marker")
        _assign(labels, profile_header[1], history_header[0], "profile_summary")
        _assign(labels, history_header[1], task_header[0], "retrieved_history")
        _assign(labels, instruction_header[1], raw_end, "output_format_instruction")
        return task_header[1], instruction_header[0]

    instruction_header = _assign_marker(labels, rendered, "### User Instruction\n", raw_start, raw_end)
    if instruction_header is None:
        raise ValueError("prompt is missing the frozen User Instruction marker")
    if method == "rag":
        history_header = _assign_marker(labels, rendered, "### User History\n", raw_start, instruction_header[0])
        if history_header is None:
            raise ValueError("rag prompt is missing the frozen User History marker")
        _assign(labels, history_header[1], instruction_header[0], "retrieved_history")
    elif method != "no_profile":
        raise ValueError(f"unsupported diagnostic prompt method: {method}")
    return instruction_header[1], raw_end


def _assign_regex(
    labels: List[str],
    text: str,
    pattern: str,
    name: str,
    start: int,
    end: int,
    flags: int = 0,
) -> List[Tuple[int, int]]:
    spans = []
    for match in re.finditer(pattern, text[start:end], flags):
        span = (start + match.start(), start + match.end())
        _assign(labels, span[0], span[1], name)
        spans.append(span)
    return spans


def _task_regions(text: str, task: str, start: int, end: int, labels: List[str]) -> None:
    block = text[start:end]

    def marker_span(marker: str) -> Optional[Tuple[int, int]]:
        return _find(text, marker, start, end)

    if task == "LaMP-1":
        current = marker_span("Current query:\n")
        candidates = marker_span("Candidates:\n")
        output = marker_span("Answer with only the correct candidate label. Do not explain.\n")
        if not all((current, candidates, output)):
            raise ValueError("LaMP-1 prompt is missing query/candidate/output regions")
        _assign(labels, current[0], current[1], "separators")
        _assign(labels, current[1], candidates[0], "current_query")
        _assign(labels, candidates[0], output[0], "candidate_labels")
        _assign(labels, output[0], end, "output_format_instruction")
        return

    if task == "LaMP-2":
        candidate_matches = _assign_regex(
            labels, text, r"(?:categories|tags): \[[^\n]*\]", "candidate_labels", start, end
        )
        query_match = re.search(r"\n(?:article|description): (.*)\n(?:Category|Tag):\s*$", block, re.DOTALL)
        if not candidate_matches or query_match is None:
            raise ValueError("LaMP-2 prompt is missing label-space or current-query regions")
        query_start = start + query_match.start(1)
        query_end = start + query_match.end(1)
        _assign(labels, query_start, query_end, "current_query")
        _assign_regex(
            labels,
            text,
            r"Just answer with the (?:category|tag) name without further explanation\.",
            "output_format_instruction",
            start,
            end,
        )
        _assign_regex(labels, text, r"(?:Category|Tag):\s*$", "output_format_instruction", start, end, re.MULTILINE)
        return

    if task == "LaMP-3":
        query_match = re.search(r"\nreview: (.*)\nScore:\s*$", block, re.DOTALL)
        if query_match is None:
            raise ValueError("LaMP-3 prompt is missing current review")
        _assign(labels, start + query_match.start(1), start + query_match.end(1), "current_query")
        _assign_regex(
            labels,
            text,
            r"Just answer with 1, 2, 3, 4, or 5 without further explanation\.",
            "output_format_instruction",
            start,
            end,
        )
        _assign_regex(labels, text, r"Score:\s*$", "output_format_instruction", start, end, re.MULTILINE)
        rating_spans = []
        rating_spans.extend(_assign_regex(labels, text, r"on a scale of 1 to 5", "rating_range", start, end))
        rating_spans.extend(_assign_regex(labels, text, r"1, 2, 3, 4, or 5", "rating_range", start, end))
        if not rating_spans:
            raise ValueError("LaMP-3 prompt is missing the 1-5 rating range")
        return

    query_patterns = {
        "LaMP-4": (r"\nArticle: (.*)\nHeadline:\s*$", r"Headline:\s*$"),
        "LaMP-5": (r"\nAbstract: (.*)\nTitle:\s*$", r"Title:\s*$"),
        "LaMP-7": (r"\nOriginal tweet:\n(.*)\nRewritten tweet:\s*$", r"Rewritten tweet:\s*$"),
    }
    if task not in query_patterns:
        raise ValueError(f"unsupported diagnostic task: {task}")
    query_pattern, cue_pattern = query_patterns[task]
    query_match = re.search(query_pattern, block, re.DOTALL)
    if query_match is None:
        raise ValueError(f"{task} prompt is missing its current-query region")
    _assign(labels, start + query_match.start(1), start + query_match.end(1), "current_query")
    _assign_regex(labels, text, cue_pattern, "output_format_instruction", start, end, re.MULTILINE)
    if task == "LaMP-7":
        _assign_regex(
            labels,
            text,
            r"Only output the rewritten tweet\. Do not explain\.",
            "output_format_instruction",
            start,
            end,
        )


def semantic_character_labels(rendered_prompt: str, raw_prompt: str, task: str, method: str) -> Tuple[str, ...]:
    rendered = str(rendered_prompt)
    raw = str(raw_prompt)
    raw_start = rendered.find(raw)
    if raw_start < 0 or rendered.find(raw, raw_start + 1) >= 0:
        raise ValueError("frozen raw prompt must occur exactly once in rendered prompt")
    raw_end = raw_start + len(raw)
    labels = ["separators"] * len(rendered)

    first_system_end = rendered.find("<|im_end|>")
    if first_system_end >= 0 and first_system_end < raw_start:
        first_system_end += len("<|im_end|>")
        _assign(labels, 0, first_system_end, "system_instruction")
    _assign(labels, raw_start, raw_end, "task_definition")
    task_start, task_end = _structure_regions(rendered, raw_start, raw_end, method, labels)
    _task_regions(rendered, task, task_start, task_end, labels)

    assistant = rendered.find("<|im_start|>assistant", raw_end)
    if assistant >= 0:
        _assign(labels, assistant, len(rendered), "assistant_prefix")
    return tuple(labels)


def _flatten_tokenizer_field(value) -> List:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("diagnostic token mapping requires batch size one")
        value = value[0]
    return list(value)


def build_prompt_region_map(
    tokenizer,
    rendered_prompt: str,
    raw_prompt: str,
    task: str,
    method: str,
    expected_token_ids: Optional[Sequence[int]] = None,
) -> PromptRegionMap:
    encoded = tokenizer(
        rendered_prompt,
        truncation=False,
        return_offsets_mapping=True,
    )
    token_ids = tuple(int(value) for value in _flatten_tokenizer_field(encoded["input_ids"]))
    offsets = [tuple(map(int, pair)) for pair in _flatten_tokenizer_field(encoded["offset_mapping"])]
    if len(token_ids) != len(offsets):
        raise ValueError("token IDs and offset mapping lengths differ")
    if expected_token_ids is not None and token_ids != tuple(map(int, expected_token_ids)):
        raise ValueError("diagnostic tokenizer IDs differ from frozen Stage C IDs")

    char_labels = semantic_character_labels(rendered_prompt, raw_prompt, task, method)
    token_labels: List[Optional[str]] = []
    for char_start, char_end in offsets:
        if char_end > char_start:
            counts: Dict[str, int] = {}
            for label in char_labels[char_start:char_end]:
                counts[label] = counts.get(label, 0) + 1
            token_labels.append(max(counts, key=lambda label: (counts[label], label)))
        else:
            token_labels.append(None)

    for index, label in enumerate(token_labels):
        if label is not None:
            continue
        next_label = next((value for value in token_labels[index + 1 :] if value is not None), None)
        previous_label = next((value for value in reversed(token_labels[:index]) if value is not None), None)
        token_labels[index] = next_label or previous_label or "separators"

    spans: List[RegionSpan] = []
    token_start = 0
    while token_start < len(token_ids):
        name = str(token_labels[token_start])
        token_end = token_start + 1
        while token_end < len(token_ids) and token_labels[token_end] == name:
            token_end += 1
        nonempty = [offsets[index] for index in range(token_start, token_end) if offsets[index][1] > offsets[index][0]]
        if nonempty:
            char_start = min(pair[0] for pair in nonempty)
            char_end = max(pair[1] for pair in nonempty)
        else:
            char_start = char_end = 0
        spans.append(RegionSpan(name, char_start, char_end, token_start, token_end))
        token_start = token_end

    result = PromptRegionMap(
        rendered_prompt=str(rendered_prompt),
        prompt_token_ids=token_ids,
        spans=tuple(spans),
        token_region_names=tuple(str(value) for value in token_labels),
    )
    validate_region_map(result)
    return result


def validate_region_map(region_map: PromptRegionMap) -> None:
    if len(region_map.prompt_token_ids) != len(region_map.token_region_names):
        raise ValueError("region token labels do not cover all prompt tokens")
    prior_end = 0
    for span in region_map.spans:
        if span.name not in REGION_NAMES:
            raise ValueError(f"unknown atomic span region: {span.name}")
        if span.token_start != prior_end or span.token_end <= span.token_start:
            raise ValueError("atomic token spans overlap or leave a gap")
        prior_end = span.token_end
    if prior_end != len(region_map.prompt_token_ids):
        raise ValueError("atomic token spans do not cover the prompt")


def protected_token_indices(region_map: PromptRegionMap) -> Tuple[int, ...]:
    return tuple(
        index
        for index, name in enumerate(region_map.token_region_names)
        if name not in COMPRESSIBLE_REGION_NAMES
    )


def region_retention(
    region_map: PromptRegionMap,
    retained_positions: Iterable[int],
) -> Dict[str, dict]:
    retained = set(int(position) for position in retained_positions)
    output: Dict[str, dict] = {}
    for name, tokens in region_map.grouped_tokens().items():
        kept = [token for token in tokens if token in retained]
        total = len(tokens)
        output[name] = {
            "token_count": total,
            "retained_token_count": len(kept),
            "retention_ratio": len(kept) / total if total else None,
            "fully_retained": bool(total) and len(kept) == total,
            "partially_retained": bool(kept) and len(kept) < total,
            "retained_token_indices": kept,
            "removed_token_indices": [token for token in tokens if token not in retained],
        }
    return output


def streaming_retention_trajectory(
    region_map: PromptRegionMap,
    position_trace: Sequence[Mapping[str, object]],
) -> dict:
    prompt_length = len(region_map.prompt_token_ids)
    eviction_rows = [row for row in position_trace if int(row.get("evicted", 0)) > 0]
    snapshots = []
    first_loss: Dict[str, Optional[int]] = {name: None for name in region_map.grouped_tokens()}
    generation_start = None
    for row in position_trace:
        logical_position = int(row["logical_position"])
        positions = row.get("retained_positions")
        if positions is None:
            continue
        retained = region_retention(region_map, positions)
        for name, detail in retained.items():
            region_tokens = region_map.tokens_for(name)
            region_seen = bool(region_tokens) and max(region_tokens) <= logical_position
            if region_seen and not detail["fully_retained"] and first_loss[name] is None:
                first_loss[name] = logical_position
        if int(row.get("evicted", 0)) > 0:
            snapshots.append({
                "logical_position": logical_position,
                "phase": "prefill" if logical_position < prompt_length else "decode",
                "retention": retained,
            })
        if logical_position == prompt_length - 1:
            generation_start = retained
    return {
        "trajectory_available": True,
        "eviction_step_count": len(eviction_rows),
        "first_region_loss_step": first_loss,
        "generation_start_retention": generation_start,
        "eviction_snapshots": snapshots,
    }


def h2o_final_retention(
    region_map: PromptRegionMap,
    retained_positions_by_layer_head: Sequence[Sequence[Sequence[int]]],
) -> dict:
    rows = []
    for layer_index, layer in enumerate(retained_positions_by_layer_head):
        for head_index, positions in enumerate(layer):
            rows.append({
                "layer": layer_index,
                "kv_head": head_index,
                "retention": region_retention(region_map, positions),
            })
    return {
        "trajectory_available": False,
        "trajectory_unavailable_reason": "Stage C H2O traces did not record per-eviction retained indices",
        "final_layer_head_retention": rows,
    }


def reconstruct_h2o_event_trajectory(
    region_map: PromptRegionMap,
    events: Sequence[Mapping[str, object]],
    final_positions_by_layer_head: Sequence[Sequence[Sequence[int]]],
    tokens_seen: int,
) -> dict:
    """Reconstruct exact retained layouts from compact per-head eviction events."""
    if not final_positions_by_layer_head:
        raise ValueError("H2O reconstruction requires final layer/head positions")
    layer_count = len(final_positions_by_layer_head)
    head_count = len(final_positions_by_layer_head[0])
    layouts = [[set() for _ in range(head_count)] for _ in range(layer_count)]
    region_tokens = region_map.grouped_tokens()
    region_totals = {name: len(tokens) for name, tokens in region_tokens.items()}
    retained_counts = [
        [
            {name: 0 for name in region_tokens}
            for _ in range(head_count)
        ]
        for _ in range(layer_count)
    ]
    events_by_step: Dict[int, List[Mapping[str, object]]] = {}
    for event in events:
        step = int(event["logical_position"])
        if step in events_by_step:
            raise ValueError(f"duplicate H2O retention event at logical position {step}")
        events_by_step[step] = list(event.get("heads") or [])

    prompt_length = len(region_map.prompt_token_ids)
    generation_start = None
    snapshots = []
    first_loss: Dict[str, Optional[int]] = {name: None for name in region_map.grouped_tokens()}
    for logical_position in range(int(tokens_seen)):
        for layer in layouts:
            for head_layout in layer:
                head_layout.add(logical_position)
        if logical_position < prompt_length:
            region_name = region_map.token_region_names[logical_position]
            for layer_counts in retained_counts:
                for head_counts in layer_counts:
                    head_counts[region_name] += 1
        event_heads = events_by_step.get(logical_position, [])
        for row in event_heads:
            layer = int(row["layer"])
            head = int(row["kv_head"])
            for removed in row.get("evicted_positions") or []:
                removed = int(removed)
                if removed not in layouts[layer][head]:
                    raise ValueError(
                        f"H2O event removes absent position {removed} at layer={layer}, head={head}"
                    )
                layouts[layer][head].remove(removed)
                if removed < prompt_length:
                    retained_counts[layer][head][region_map.token_region_names[removed]] -= 1

        if event_heads or logical_position == prompt_length - 1:
            aggregated = {}
            for name, tokens in region_tokens.items():
                total = region_totals[name]
                counts = [
                    retained_counts[layer][head][name]
                    for layer in range(layer_count)
                    for head in range(head_count)
                ]
                ratios = [count / total for count in counts] if total else []
                aggregated[name] = {
                    "layout_count": len(counts),
                    "retention_ratio_min": min(ratios) if ratios else None,
                    "retention_ratio_mean": sum(ratios) / len(ratios) if ratios else None,
                    "retention_ratio_max": max(ratios) if ratios else None,
                    "fully_retained_layout_rate": (
                        sum(count == total for count in counts) / len(counts)
                        if counts and total else None
                    ),
                }
                seen = bool(tokens) and max(tokens) <= logical_position
                if seen and any(count < total for count in counts) and first_loss[name] is None:
                    first_loss[name] = logical_position
            snapshot = {
                "logical_position": logical_position,
                "phase": "prefill" if logical_position < prompt_length else "decode",
                "region_retention": aggregated,
            }
            if event_heads:
                snapshots.append(snapshot)
            if logical_position == prompt_length - 1:
                generation_start = snapshot

    for layer_index, layer in enumerate(final_positions_by_layer_head):
        for head_index, expected in enumerate(layer):
            if layouts[layer_index][head_index] != set(map(int, expected)):
                raise ValueError(
                    f"H2O event-log reconstruction differs from final layout at layer={layer_index}, head={head_index}"
                )
    return {
        "trajectory_available": True,
        "event_count": len(events),
        "first_region_loss_step": first_loss,
        "generation_start_retention": generation_start,
        "eviction_snapshots": snapshots,
        "final_layout_verified": True,
    }
