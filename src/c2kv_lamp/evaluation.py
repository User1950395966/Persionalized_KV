from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Callable

import numpy as np

try:
    from rouge_score import rouge_scorer
except ModuleNotFoundError:  # Optional until a generation metric is requested.
    rouge_scorer = None


def _rouge_scorer() -> Any:
    if rouge_scorer is None:
        raise RuntimeError("LaMP-5 metrics require the optional 'rouge-score' package")
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def parse_prediction(task: str, prediction: str, labels: list[str] | None = None) -> tuple[Any, bool]:
    stripped = prediction.strip()
    if task == "LaMP-1":
        legal = labels or ["[1]", "[2]"]
        return (stripped, True) if stripped in legal else (None, False)
    if task == "LaMP-3":
        return (int(stripped), True) if re.fullmatch(r"[1-5]", stripped) else (None, False)
    if task == "LaMP-5":
        return stripped, True
    raise ValueError(task)


def sample_utility(task: str, parsed: Any, valid: bool, gold: str) -> float | None:
    if task == "LaMP-1":
        return float(valid and parsed == gold.strip())
    if task == "LaMP-3":
        return -abs(float(parsed) - float(gold)) if valid else None
    scorer = _rouge_scorer()
    return float(scorer.score(gold, parsed if valid else "")["rougeL"].fmeasure)


def aggregate_condition(task: str, rows: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    successes = [row for row in rows if row.get("status") == "SUCCESS"]
    valids = [row for row in successes if row.get("valid_output")]
    result: dict[str, Any] = {
        "task": task,
        "condition": rows[0]["condition"] if rows else None,
        "planned": planned,
        "successful_generations": len(successes),
        "engineering_failures": planned - len(successes),
        "valid_outputs": len(valids),
        "invalid_rate": (len(successes) - len(valids)) / len(successes) if successes else None,
    }
    if task == "LaMP-1":
        result["accuracy"] = sum(float(row["utility_score"]) for row in successes) / len(successes) if successes else None
    elif task == "LaMP-3":
        errors = [abs(float(row["parsed_prediction"]) - float(row["gold"])) for row in valids]
        result["mae_valid"] = sum(errors) / len(errors) if errors else None
        result["rmse_valid"] = math.sqrt(sum(value * value for value in errors) / len(errors)) if errors else None
    else:
        if rouge_scorer is None:
            raise RuntimeError("LaMP-5 metrics require the optional 'rouge-score' package")
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        scores = [scorer.score(row["gold"], row.get("parsed_prediction") or "") for row in successes]
        result["rouge_l"] = sum(score["rougeL"].fmeasure for score in scores) / len(scores) if scores else None
        result["rouge_1"] = sum(score["rouge1"].fmeasure for score in scores) / len(scores) if scores else None
    return result


def clustered_bootstrap_delta(
    pairs: list[dict[str, Any]],
    score: Callable[[dict[str, Any]], float],
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        by_user[str(row["user_id"])].append(row)
    users = sorted(by_user)
    if not users:
        return {"delta": None, "ci_low": None, "ci_high": None, "clusters": 0, "pairs": 0}
    observed = float(np.mean([score(row) for row in pairs]))
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled_users = rng.choice(users, size=len(users), replace=True)
        sampled = [row for user in sampled_users for row in by_user[str(user)]]
        draws[index] = np.mean([score(row) for row in sampled])
    return {
        "delta": observed,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "clusters": len(users),
        "pairs": len(pairs),
        "iterations": iterations,
        "seed": seed,
    }
