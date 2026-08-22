"""CPU-only contracts for the pre-registered Stage C.0-B diagnostic.

This module deliberately contains no model loading or forward execution.  It
freezes identity-only sampling, semantic anchors, page construction, Qwen GQA
mapping, score aggregation, descriptive metrics, and analysis-only oracles.
"""
from __future__ import annotations

import hashlib
import math
from statistics import mean
from typing import Iterable, Sequence


TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
METHODS = ("rag", "proper_style_pag")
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
PROHIBITED_SELECTION_FIELDS = frozenset({
    "gold",
    "prediction",
    "parsed_prediction",
    "raw_generated_text",
    "metric",
    "metric_contribution",
    "prediction_validity_status",
    "invalid",
    "strict_full_agreement",
    "prediction_exact_match_to_strict_full",
})
DEFAULT_SELECTION_SEED = "stage_c0_b_preregistered_v1_20260811"
ANCHOR_AGGREGATION_PRIMARY = "MAX_OVER_ALL_EXACT_ANCHOR_TOKENS"
ANCHOR_AGGREGATION_SENSITIVITY_A = "MEAN_OVER_ALL_EXACT_ANCHOR_TOKENS"
ANCHOR_AGGREGATION_SENSITIVITY_B = "MAX_OVER_MATCHED_ANCHOR_TOKEN_COUNT"
MASS_SUM_TOLERANCE = 1e-6
QK_PRIMARY_SPACE = "POST_ROPE_SHARED_GENERATION_BOUNDARY"
QK_SENSITIVITY_SPACE = "PRE_ROPE_POSITION_FREE"


def canonical_json_sha256(value: object) -> str:
    import json

    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def selection_digest(task: str, method: str, sample_id: str, seed: str = DEFAULT_SELECTION_SEED) -> str:
    """Return the frozen outcome-blind rank key for a context identity."""
    if task not in TASKS or method not in METHODS:
        raise ValueError(f"OUT_OF_PROTOCOL_CELL: {task}/{method}")
    identity = "\x1f".join((seed, task, method, str(sample_id)))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def rank_context_identities(rows: Iterable[dict], seed: str = DEFAULT_SELECTION_SEED) -> list[dict]:
    """Rank a complete 50-context-per-cell universe using identity fields only."""
    identities: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (str(row["task"]), str(row["method"]), str(row["sample_id"]))
        if key in identities:
            raise ValueError(f"DUPLICATE_CONTEXT_IDENTITY: {key}")
        identities[key] = {"task": key[0], "method": key[1], "sample_id": key[2]}
    expected_cells = {(task, method) for task in TASKS for method in METHODS}
    output: list[dict] = []
    for cell in sorted(expected_cells):
        cell_rows = [row for key, row in identities.items() if key[:2] == cell]
        if len(cell_rows) != 50:
            raise ValueError(f"CELL_CONTEXT_COUNT_MISMATCH: {cell}: {len(cell_rows)}")
        ordered = sorted(
            cell_rows,
            key=lambda row: (selection_digest(row["task"], row["method"], row["sample_id"], seed), row["sample_id"]),
        )
        for offset, row in enumerate(ordered, start=1):
            rank = offset
            split = "B1" if rank <= 5 else "B2" if rank <= 25 else "TECHNICAL_FALLBACK"
            output.append({
                **row,
                "selection_seed": seed,
                "selection_sha256": selection_digest(row["task"], row["method"], row["sample_id"], seed),
                "cell_rank": rank,
                "preregistered_split": split,
                "fallback_rank": rank - 25 if split == "TECHNICAL_FALLBACK" else None,
            })
    return output


def validate_gqa_mapping(num_attention_heads: int, num_key_value_heads: int, hidden_size: int) -> dict:
    if num_attention_heads <= 0 or num_key_value_heads <= 0 or hidden_size <= 0:
        raise ValueError("NONPOSITIVE_ARCHITECTURE_DIMENSION")
    if num_attention_heads % num_key_value_heads:
        raise ValueError("QUERY_HEADS_NOT_DIVISIBLE_BY_KV_HEADS")
    if hidden_size % num_attention_heads:
        raise ValueError("HIDDEN_SIZE_NOT_DIVISIBLE_BY_QUERY_HEADS")
    group_size = num_attention_heads // num_key_value_heads
    mapping = [head // group_size for head in range(num_attention_heads)]
    expected = [kv for kv in range(num_key_value_heads) for _ in range(group_size)]
    if mapping != expected:
        raise ValueError("GQA_REPEAT_INTERLEAVE_MAPPING_MISMATCH")
    return {
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "query_heads_per_kv_head": group_size,
        "head_dim": hidden_size // num_attention_heads,
        "query_head_to_kv_head": mapping,
        "mapping_rule": "kv_head = floor(query_head / query_heads_per_kv_head)",
        "mapping_status": "PASS",
    }


def fixed_layer_blocks(num_layers: int) -> dict[str, list[int]]:
    if num_layers != 28:
        raise ValueError(f"PROTOCOL_EXPECTS_28_LAYERS: {num_layers}")
    return {
        "early": list(range(0, 9)),
        "middle": list(range(9, 19)),
        "late": list(range(19, 28)),
    }


def shared_generation_boundary_position(prompt_token_count: int, past_seen_tokens: int = 0) -> int:
    """Return the position used by the first decode query after a prompt prefill."""
    if prompt_token_count <= 0 or past_seen_tokens < 0:
        raise ValueError("INVALID_GENERATION_BOUNDARY_INPUT")
    return past_seen_tokens + prompt_token_count


def deterministic_matched_token_sample(indices: Sequence[int], count: int) -> list[int]:
    """Select an outcome-blind, equally spaced ordered subset including endpoints."""
    ordered = [int(index) for index in indices]
    if any(right <= left for left, right in zip(ordered, ordered[1:])):
        raise ValueError("ANCHOR_INDICES_NOT_STRICTLY_ORDERED")
    if count <= 0 or count > len(ordered):
        raise ValueError("INVALID_MATCHED_ANCHOR_TOKEN_COUNT")
    if count == 1:
        return [ordered[(len(ordered) - 1) // 2]]
    positions = [(offset * (len(ordered) - 1)) // (count - 1) for offset in range(count)]
    selected = [ordered[position] for position in positions]
    if len(set(selected)) != count:
        raise ValueError("MATCHED_ANCHOR_TOKEN_SAMPLE_DUPLICATE")
    return selected


def matched_anchor_token_indices(left: Sequence[int], right: Sequence[int]) -> dict[str, object]:
    """Return pairwise matched exact-token selections, or an explicit N/A record."""
    if not left or not right:
        return {
            "comparison_status": "NOT_APPLICABLE",
            "matched_token_count": 0,
            "left_token_indices": [],
            "right_token_indices": [],
        }
    count = min(len(left), len(right))
    return {
        "comparison_status": "APPLICABLE",
        "matched_token_count": count,
        "left_token_indices": deterministic_matched_token_sample(left, count),
        "right_token_indices": deterministic_matched_token_sample(right, count),
    }


def exact_anchor_schema(annotation: dict) -> dict:
    """Resolve anchors from exact, unambiguous frozen token annotations."""
    task = annotation["task"]
    method = annotation["method"]
    by_region = {region: [] for region in CANONICAL_REGIONS}
    ambiguous = []
    for token in annotation["tokens"]:
        if token["boundary_ambiguous"]:
            ambiguous.append(int(token["token_index"]))
            continue
        region = token.get("primary_region")
        if region in by_region:
            by_region[region].append(int(token["token_index"]))
    current_region = "CURRENT_QUERY" if task == "LaMP-1" else "CURRENT_CONTENT"
    anchors = {
        "CURRENT_QUERY_ANCHOR": by_region[current_region],
        "HISTORY_ANCHOR": by_region["RETRIEVED_HISTORY"],
        "INSTRUCTION_ANCHOR": by_region["SYSTEM_OR_TASK_INSTRUCTION"],
        "OUTPUT_CONSTRAINT_ANCHOR": by_region["OUTPUT_CONSTRAINT"],
    }
    if by_region["CANDIDATE_OR_LABEL_SPACE"]:
        anchors["CANDIDATE_OR_LABEL_ANCHOR"] = by_region["CANDIDATE_OR_LABEL_SPACE"]
    if method == "proper_style_pag":
        anchors["PROFILE_ANCHOR"] = by_region["USER_PROFILE"]
    required = {"CURRENT_QUERY_ANCHOR", "HISTORY_ANCHOR", "INSTRUCTION_ANCHOR", "OUTPUT_CONSTRAINT_ANCHOR"}
    if method == "proper_style_pag":
        required.add("PROFILE_ANCHOR")
    missing = sorted(name for name in required if not anchors.get(name))
    if missing:
        raise ValueError(f"EMPTY_REQUIRED_EXACT_ANCHOR: {task}/{method}: {missing}")
    return {
        "anchor_token_indices": anchors,
        "excluded_boundary_ambiguous_token_indices": ambiguous,
        "personalization_composite": (
            ["PROFILE_ANCHOR", "HISTORY_ANCHOR"] if method == "proper_style_pag" else ["HISTORY_ANCHOR"]
        ),
        "constraint_composite": [
            name for name in ("INSTRUCTION_ANCHOR", "CANDIDATE_OR_LABEL_ANCHOR", "OUTPUT_CONSTRAINT_ANCHOR")
            if name in anchors
        ],
        "composite_rule": "ARITHMETIC_MEAN_OF_COMPONENT_PAGE_PROBABILITY_DISTRIBUTIONS",
        "anchor_position_rule": "SHARED_FIRST_GENERATION_POSITION_PROMPT_LENGTH",
    }


def construct_pages(
    token_count: int,
    region_weights: dict[str, Sequence[float]],
    ambiguous_flags: Sequence[bool],
    page_size: int,
    current_anchor_indices: Sequence[int] = (),
) -> list[dict]:
    """Group frozen token indices and retain fractional semantic composition."""
    if token_count <= 0 or page_size <= 0:
        raise ValueError("NONPOSITIVE_PAGE_CONSTRUCTION_ARGUMENT")
    if len(ambiguous_flags) != token_count:
        raise ValueError("AMBIGUOUS_FLAG_LENGTH_MISMATCH")
    for region, weights in region_weights.items():
        if region not in CANONICAL_REGIONS or len(weights) != token_count:
            raise ValueError(f"REGION_WEIGHT_CONTRACT_MISMATCH: {region}")
    pages = []
    current = [int(index) for index in current_anchor_indices]
    for page_id, start in enumerate(range(0, token_count, page_size)):
        end = min(token_count, start + page_size)
        length = end - start
        composition = {
            region: sum(float(value) for value in region_weights.get(region, [])[start:end]) / length
            for region in CANONICAL_REGIONS
        }
        if abs(sum(composition.values()) - 1.0) > 1e-8:
            raise ValueError(f"PAGE_REGION_COMPOSITION_NOT_NORMALIZED: {page_id}")
        midpoint = (start + end - 1) / 2
        primary = max(CANONICAL_REGIONS, key=lambda region: (composition[region], -CANONICAL_REGIONS.index(region)))
        pages.append({
            "page_id": page_id,
            "page_start_token": start,
            "page_end_token_exclusive": end,
            "page_token_count": length,
            "page_region_composition": composition,
            "fraction_AMBIGUOUS": sum(bool(value) for value in ambiguous_flags[start:end]) / length,
            "primary_region_for_display_only": primary,
            "absolute_start_position": start,
            "absolute_end_position": end - 1,
            "relative_position": midpoint / max(1, token_count - 1),
            "distance_to_prompt_end": token_count - end,
            "distance_to_current_query": min((abs(midpoint - index) for index in current), default=None),
            "distance_to_output_boundary": token_count - end,
        })
    if pages[-1]["page_end_token_exclusive"] != token_count:
        raise ValueError("PAGE_TOKEN_UNIVERSE_INCOMPLETE")
    return pages


def quest_upper_bound(query: Sequence[float], key_min: Sequence[float], key_max: Sequence[float]) -> float:
    if not query or len(query) != len(key_min) or len(query) != len(key_max):
        raise ValueError("QUEST_BOUND_DIMENSION_MISMATCH")
    return sum(max(float(q) * float(lo), float(q) * float(hi)) for q, lo, hi in zip(query, key_min, key_max))


def aggregate_anchor_token_scores(token_page_scores: Sequence[Sequence[float]], mode: str) -> list[float]:
    if not token_page_scores:
        raise ValueError("EMPTY_ANCHOR_TOKEN_SCORE_SET")
    page_count = len(token_page_scores[0])
    if page_count == 0 or any(len(row) != page_count for row in token_page_scores):
        raise ValueError("ANCHOR_TOKEN_PAGE_SCORE_SHAPE_MISMATCH")
    columns = zip(*token_page_scores)
    if mode in ("MAX_OVER_ANCHOR_TOKENS", ANCHOR_AGGREGATION_PRIMARY, ANCHOR_AGGREGATION_SENSITIVITY_B):
        return [max(column) for column in columns]
    if mode in ("MEAN_OVER_ANCHOR_TOKENS", ANCHOR_AGGREGATION_SENSITIVITY_A):
        return [mean(column) for column in columns]
    raise ValueError(f"UNKNOWN_ANCHOR_AGGREGATION: {mode}")


def softmax_page_mass(
    raw_scores: Sequence[float], head_dim: int, temperature: float = 1.0,
    tolerance: float = MASS_SUM_TOLERANCE,
) -> list[float]:
    if not raw_scores or head_dim <= 0:
        raise ValueError("INVALID_SCORE_NORMALIZATION_INPUT")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("INVALID_SOFTMAX_TEMPERATURE")
    values = [float(value) for value in raw_scores]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("NONFINITE_RAW_CRITICALITY")
    scaled = [value / math.sqrt(head_dim) / temperature for value in values]
    ceiling = max(scaled)
    weights = [math.exp(value - ceiling) for value in scaled]
    denominator = sum(weights)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("NONFINITE_SCORE_NORMALIZATION")
    masses = [value / denominator for value in weights]
    if (
        any(not math.isfinite(value) or value < 0 for value in masses)
        or abs(sum(masses) - 1.0) > tolerance
    ):
        raise ValueError("INVALID_NORMALIZED_CRITICALITY_MASS")
    return masses


def mean_distributions(distributions: Sequence[Sequence[float]]) -> list[float]:
    if not distributions:
        raise ValueError("EMPTY_DISTRIBUTION_COMPOSITE")
    count = len(distributions[0])
    if count == 0 or any(len(row) != count for row in distributions):
        raise ValueError("DISTRIBUTION_SHAPE_MISMATCH")
    result = [mean(values) for values in zip(*distributions)]
    denominator = sum(result)
    if denominator <= 0:
        raise ValueError("ZERO_COMPOSITE_MASS")
    return [value / denominator for value in result]


def average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (float(values[index]), index))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and float(values[order[end]]) == float(values[order[cursor]]):
            end += 1
        rank = (cursor + end - 1) / 2 + 1
        for offset in range(cursor, end):
            ranks[order[offset]] = rank
        cursor = end
    return ranks


def spearman_rank_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    left_rank = average_ranks(left)
    right_rank = average_ranks(right)
    left_mean, right_mean = mean(left_rank), mean(right_rank)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_rank, right_rank))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left_rank) * sum((b - right_mean) ** 2 for b in right_rank)
    )
    return numerator / denominator if denominator else None


def top_fraction_indices(scores: Sequence[float], fraction: float) -> list[int]:
    if not scores or not 0 < fraction <= 1:
        raise ValueError("INVALID_TOP_FRACTION")
    count = max(1, math.ceil(len(scores) * fraction))
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))[:count]


def top_fraction_jaccard(left: Sequence[float], right: Sequence[float], fraction: float) -> float:
    if len(left) != len(right):
        raise ValueError("JACCARD_SCORE_LENGTH_MISMATCH")
    left_set = set(top_fraction_indices(left, fraction))
    right_set = set(top_fraction_indices(right, fraction))
    return len(left_set & right_set) / len(left_set | right_set)


def normalized_entropy(distribution: Sequence[float]) -> float:
    if not distribution:
        raise ValueError("EMPTY_DISTRIBUTION")
    total = sum(float(value) for value in distribution)
    if total <= 0:
        raise ValueError("NONPOSITIVE_DISTRIBUTION_MASS")
    probs = [max(0.0, float(value)) / total for value in distribution]
    entropy = -sum(value * math.log(value) for value in probs if value > 0)
    return entropy / math.log(len(probs)) if len(probs) > 1 else 0.0


def effective_page_count(distribution: Sequence[float]) -> float:
    entropy = normalized_entropy(distribution)
    return math.exp(entropy * math.log(len(distribution))) if len(distribution) > 1 else 1.0


def effective_page_fraction(distribution: Sequence[float]) -> float:
    if not distribution:
        raise ValueError("EMPTY_DISTRIBUTION")
    return effective_page_count(distribution) / len(distribution)


def regroup_base_page_bounds(base_pages: Sequence[dict], target_page_size: int) -> list[dict]:
    """Compose 32/64-token key bounds exactly from consecutive 16-token pages."""
    if target_page_size not in (32, 64) or not base_pages:
        raise ValueError("INVALID_PAGE_REGROUP_TARGET")
    group_size = target_page_size // 16
    ordered = sorted(base_pages, key=lambda page: int(page["page_id"]))
    if [int(page["page_id"]) for page in ordered] != list(range(len(ordered))):
        raise ValueError("BASE_PAGE_IDS_NOT_CONTIGUOUS")
    output = []
    for target_id, start in enumerate(range(0, len(ordered), group_size)):
        group = ordered[start:start + group_size]
        if any(int(right["page_start"]) != int(left["page_end_exclusive"]) for left, right in zip(group, group[1:])):
            raise ValueError("BASE_PAGE_TOKEN_BOUNDS_NOT_CONTIGUOUS")
        key_min = group[0]["key_min"]
        key_max = group[0]["key_max"]
        if not key_min or len(key_min) != len(key_max):
            raise ValueError("INVALID_BASE_KEY_BOUND_DIMENSION")
        if any(len(page["key_min"]) != len(key_min) or len(page["key_max"]) != len(key_max) for page in group):
            raise ValueError("INCONSISTENT_BASE_KEY_BOUND_DIMENSION")
        output.append({
            "page_id": target_id,
            "page_start": int(group[0]["page_start"]),
            "page_end_exclusive": int(group[-1]["page_end_exclusive"]),
            "key_min": [min(float(page["key_min"][dim]) for page in group) for dim in range(len(key_min))],
            "key_max": [max(float(page["key_max"][dim]) for page in group) for dim in range(len(key_max))],
            "composed_from_base_page_ids": [int(page["page_id"]) for page in group],
        })
    return output


def gini_coefficient(distribution: Sequence[float]) -> float:
    values = sorted(max(0.0, float(value)) for value in distribution)
    total = sum(values)
    if not values or total <= 0:
        raise ValueError("NONPOSITIVE_GINI_INPUT")
    n = len(values)
    weighted = sum((index + 1) * value for index, value in enumerate(values))
    return (2 * weighted) / (n * total) - (n + 1) / n


def cumulative_top_mass(distribution: Sequence[float], fraction: float) -> float:
    indices = top_fraction_indices(distribution, fraction)
    total = sum(float(value) for value in distribution)
    if total <= 0:
        raise ValueError("NONPOSITIVE_TOP_MASS_INPUT")
    return sum(float(distribution[index]) for index in indices) / total


def rank_biased_overlap(left: Sequence[float], right: Sequence[float], persistence: float = 0.9) -> float:
    """Finite extrapolated RBO over complete page rankings."""
    if len(left) != len(right) or not left or not 0 < persistence < 1:
        raise ValueError("INVALID_RBO_INPUT")
    left_order = sorted(range(len(left)), key=lambda index: (-float(left[index]), index))
    right_order = sorted(range(len(right)), key=lambda index: (-float(right[index]), index))
    left_seen: set[int] = set()
    right_seen: set[int] = set()
    weighted = 0.0
    agreement = 0.0
    for depth, (left_index, right_index) in enumerate(zip(left_order, right_order), start=1):
        left_seen.add(left_index)
        right_seen.add(right_index)
        agreement = len(left_seen & right_seen) / depth
        weighted += agreement * persistence ** (depth - 1)
    return (1 - persistence) * weighted + agreement * persistence ** len(left_order)


def _macro_composition(page: dict) -> dict[str, float]:
    composition = page["page_region_composition"]
    return {
        "PERSONALIZATION": composition.get("USER_PROFILE", 0.0) + composition.get("RETRIEVED_HISTORY", 0.0),
        "CURRENT_INPUT": composition.get("CURRENT_QUERY", 0.0) + composition.get("CURRENT_CONTENT", 0.0),
        "TASK_CONSTRAINT": (
            composition.get("SYSTEM_OR_TASK_INSTRUCTION", 0.0)
            + composition.get("CANDIDATE_OR_LABEL_SPACE", 0.0)
            + composition.get("OUTPUT_CONSTRAINT", 0.0)
        ),
        "OTHER": (
            composition.get("ICL_HISTORY", 0.0)
            + composition.get("STRUCTURAL_DELIMITER", 0.0)
            + composition.get("OTHER", 0.0)
        ),
    }


def query_topk(scores: Sequence[float], budget_pages: int) -> list[int]:
    if budget_pages <= 0 or budget_pages > len(scores):
        raise ValueError("INVALID_SELECTION_BUDGET")
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))[:budget_pages]


def region_balanced_topk(scores: Sequence[float], pages: Sequence[dict], budget_pages: int) -> list[int]:
    """Uniform-macro-coverage greedy oracle with query-score tie breaking."""
    if len(scores) != len(pages) or budget_pages <= 0 or budget_pages > len(scores):
        raise ValueError("INVALID_REGION_BALANCED_INPUT")
    macros = [_macro_composition(page) for page in pages]
    active = [name for name in ("PERSONALIZATION", "CURRENT_INPUT", "TASK_CONSTRAINT", "OTHER") if any(row[name] > 0 for row in macros)]
    target = budget_pages / len(active)
    coverage = {name: 0.0 for name in active}
    selected: list[int] = []
    while len(selected) < budget_pages:
        candidates = []
        for index, composition in enumerate(macros):
            if index in selected:
                continue
            gain = sum(max(0.0, target - coverage[name]) * composition[name] for name in active)
            candidates.append((gain, float(scores[index]), -index, index))
        chosen = max(candidates)[-1]
        selected.append(chosen)
        for name in active:
            coverage[name] += macros[chosen][name]
    return selected


def query_plus_coverage(scores: Sequence[float], pages: Sequence[dict], budget_pages: int) -> list[int]:
    """Fixed 50/50 query then coverage oracle; query receives the odd slot."""
    query_slots = (budget_pages + 1) // 2
    selected = query_topk(scores, query_slots)
    if len(selected) == budget_pages:
        return selected
    macros = [_macro_composition(page) for page in pages]
    focus = ("PERSONALIZATION", "CURRENT_INPUT", "TASK_CONSTRAINT")
    coverage = {name: sum(macros[index][name] for index in selected) for name in focus}
    target = budget_pages / len(focus)
    while len(selected) < budget_pages:
        candidates = []
        for index, composition in enumerate(macros):
            if index in selected:
                continue
            gain = sum(max(0.0, target - coverage[name]) * composition[name] for name in focus)
            candidates.append((gain, float(scores[index]), -index, index))
        chosen = max(candidates)[-1]
        selected.append(chosen)
        for name in focus:
            coverage[name] += macros[chosen][name]
    return selected
