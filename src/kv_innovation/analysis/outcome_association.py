"""Context-level descriptive associations and deterministic bootstrap intervals."""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from statistics import mean, median


def _finite(values):
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def summarize(values) -> dict:
    clean = _finite(values)
    if not clean:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": mean(clean),
        "median": median(clean),
        "min": min(clean),
        "max": max(clean),
    }


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = (cursor + end - 1) / 2 + 1
        for offset in range(cursor, end):
            ranks[order[offset]] = rank
        cursor = end
    return ranks


def spearman(x_values, y_values) -> float | None:
    pairs = [
        (float(x), float(y)) for x, y in zip(x_values, y_values)
        if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if len(pairs) < 3:
        return None
    x, y = zip(*pairs)
    rx, ry = _average_ranks(list(x)), _average_ranks(list(y))
    mx, my = mean(rx), mean(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denominator = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return numerator / denominator if denominator else None


def _seed(label: object) -> int:
    digest = hashlib.sha256(repr(label).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def bootstrap_mean_ci(values, label: object, replicates: int = 1000) -> tuple[float | None, float | None]:
    clean = _finite(values)
    if not clean:
        return None, None
    rng = random.Random(_seed(label))
    results = []
    for _ in range(replicates):
        results.append(mean(rng.choice(clean) for _ in clean))
    results.sort()
    return results[int(0.025 * replicates)], results[min(replicates - 1, int(0.975 * replicates))]


def bootstrap_group_difference(
    rows: list[dict], value_key: str, group_key: str, positive_value: object, label: object, replicates: int = 1000
) -> tuple[float | None, float | None, float | None]:
    positive = _finite(row.get(value_key) for row in rows if row.get(group_key) == positive_value)
    negative = _finite(row.get(value_key) for row in rows if row.get(group_key) != positive_value)
    if not positive or not negative:
        return None, None, None
    effect = mean(positive) - mean(negative)
    rng = random.Random(_seed(label))
    samples = []
    for _ in range(replicates):
        pos_mean = mean(rng.choice(positive) for _ in positive)
        neg_mean = mean(rng.choice(negative) for _ in negative)
        samples.append(pos_mean - neg_mean)
    samples.sort()
    return effect, samples[int(0.025 * replicates)], samples[min(replicates - 1, int(0.975 * replicates))]


def quality_association_table(rows: list[dict]) -> list[dict]:
    keys = ("task", "prompt_method", "policy", "kv_budget", "region")
    groups = defaultdict(list)
    for row in rows:
        if row.get("compression_stratum") == "ACTUALLY_COMPRESSED":
            groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        agree = [row["region_retention_ratio"] for row in group if row.get("prediction_exact_match_to_strict_full") is True]
        disagree = [row["region_retention_ratio"] for row in group if row.get("prediction_exact_match_to_strict_full") is False]
        effect, low, high = bootstrap_group_difference(
            group,
            "region_retention_ratio",
            "prediction_exact_match_to_strict_full",
            True,
            ("agreement", key),
        )
        output.append({
            **dict(zip(keys, key)),
            "context_count": len(group),
            "agreement_count": len(agree),
            "disagreement_count": len(disagree),
            "smaller_outcome_group_count": min(len(agree), len(disagree)),
            "power_status": "DESCRIPTIVE" if min(len(agree), len(disagree)) >= 10 else "UNDERPOWERED",
            "mean_retention_agreement": mean(agree) if agree else None,
            "mean_retention_disagreement": mean(disagree) if disagree else None,
            "agreement_minus_disagreement_retention": effect,
            "effect_bootstrap_ci_low": low,
            "effect_bootstrap_ci_high": high,
            "spearman_retention_vs_prediction_agreement": spearman(
                [row["region_retention_ratio"] for row in group],
                [1.0 if row.get("prediction_exact_match_to_strict_full") else 0.0 for row in group],
            ),
            "spearman_retention_vs_metric_preservation_delta": spearman(
                [row["region_retention_ratio"] for row in group],
                [row.get("metric_preservation_delta") for row in group],
            ),
            "exploratory_association_only": True,
        })
    return output


def invalid_comparison_table(rows: list[dict], minimum_invalid: int = 10) -> list[dict]:
    keys = ("task", "prompt_method", "policy", "kv_budget", "region")
    constrained = {"LaMP-1", "LaMP-2", "LaMP-3"}
    groups = defaultdict(list)
    for row in rows:
        if row.get("task") in constrained and row.get("compression_stratum") == "ACTUALLY_COMPRESSED":
            groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        valid = [row["region_retention_ratio"] for row in group if row.get("prediction_validity_status") != "parsed_but_invalid_prediction"]
        invalid = [row["region_retention_ratio"] for row in group if row.get("prediction_validity_status") == "parsed_but_invalid_prediction"]
        effect, low, high = bootstrap_group_difference(
            group,
            "region_retention_ratio",
            "prediction_validity_status",
            "parsed_but_invalid_prediction",
            ("invalid", key),
        )
        output.append({
            **dict(zip(keys, key)),
            "context_count": len(group),
            "valid_count": len(valid),
            "invalid_count": len(invalid),
            "mean_retention_valid": mean(valid) if valid else None,
            "mean_retention_invalid": mean(invalid) if invalid else None,
            "invalid_minus_valid_retention": effect,
            "effect_bootstrap_ci_low": low,
            "effect_bootstrap_ci_high": high,
            "smaller_validity_group_count": min(len(valid), len(invalid)),
            "power_status": "DESCRIPTIVE" if min(len(valid), len(invalid)) >= minimum_invalid else "UNDERPOWERED",
            "exploratory_association_only": True,
        })
    return output


def paired_policy_difference_table(rows: list[dict]) -> list[dict]:
    pair_keys = ("task", "prompt_method", "sample_id", "kv_budget", "region")
    pairs = defaultdict(dict)
    for row in rows:
        if row.get("compression_stratum") == "ACTUALLY_COMPRESSED":
            pairs[tuple(row[key] for key in pair_keys)][row["policy"]] = row
    cell_keys = ("task", "prompt_method", "kv_budget", "region")
    groups = defaultdict(list)
    for pair_key, policies in pairs.items():
        if "h2o_strict_candidate" not in policies or "streamingllm_strict_candidate" not in policies:
            continue
        h2o = policies["h2o_strict_candidate"]
        streaming = policies["streamingllm_strict_candidate"]
        groups[(pair_key[0], pair_key[1], pair_key[3], pair_key[4])].append({
            "retention_difference": h2o["region_retention_ratio"] - streaming["region_retention_ratio"],
            "coverage_difference": h2o["region_mean_layout_coverage"] - streaming["region_mean_layout_coverage"],
            "h2o_agrees": h2o.get("prediction_exact_match_to_strict_full"),
            "streaming_agrees": streaming.get("prediction_exact_match_to_strict_full"),
        })
    output = []
    for key, group in sorted(groups.items()):
        diffs = [row["retention_difference"] for row in group]
        low, high = bootstrap_mean_ci(diffs, ("paired_policy", key))
        h2o_only = [row["retention_difference"] for row in group if row["h2o_agrees"] and not row["streaming_agrees"]]
        streaming_only = [row["retention_difference"] for row in group if row["streaming_agrees"] and not row["h2o_agrees"]]
        output.append({
            **dict(zip(cell_keys, key)),
            "paired_context_count": len(group),
            "mean_h2o_minus_streaming_retention": mean(diffs),
            "mean_difference_bootstrap_ci_low": low,
            "mean_difference_bootstrap_ci_high": high,
            "h2o_only_agreement_context_count": len(h2o_only),
            "mean_difference_when_h2o_only_agrees": mean(h2o_only) if h2o_only else None,
            "streaming_only_agreement_context_count": len(streaming_only),
            "mean_difference_when_streaming_only_agrees": mean(streaming_only) if streaming_only else None,
            "exploratory_association_only": True,
        })
    return output
