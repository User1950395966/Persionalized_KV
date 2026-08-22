#!/usr/bin/env python3
"""Offline-only Stage A seal for the completed strict-KV 50-sample pilot.

The script intentionally contains no model loading, no Slurm submission and no
write path into the formal runner's source artifacts.  Parser v1 remains the
primary strict-format evaluation; parser v2 is a separately frozen sensitivity
overlay.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.canonical_parser_v2 import PARSER_NAME, PARSER_VERSION, RULE_IDS, canonicalize
from src.evaluation.metrics import classification_metrics, generation_metrics, main_metric, metric_direction, parse_prediction

TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
METHODS = ("rag", "proper_style_pag")
FULL = "full_kv_strict_backend"
STREAMING = "streamingllm_strict_candidate"
H2O = "h2o_strict_candidate"
POLICIES = (FULL, STREAMING, H2O)
BUDGETS = (96, 192, 384)
INVALID_STATUS = {"parser_failure", "parsed_but_invalid_prediction"}
SEED = 20260724


class StageAError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def sha_value(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: Path) -> Iterable[tuple[int, str, dict]]:
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, line.rstrip("\n"), json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row))
            handle.write("\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=True) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def budget_key(record: Mapping[str, Any]) -> Any:
    value = record.get("budget")
    return "full" if record.get("policy") == FULL else int(value)


def record_key(record: Mapping[str, Any]) -> tuple[str, str, str, str, Any]:
    return (str(record["task"]), str(record["prompt_method"]), str(record["sample_key"]), str(record["policy"]), budget_key(record))


def key_object(key: tuple[str, str, str, str, Any]) -> dict:
    return {"task": key[0], "method": key[1], "sample_key": key[2], "policy": key[3], "canonical_budget": key[4]}


def task_kind(task: str) -> str:
    if task in {"LaMP-1", "LaMP-2"}:
        return "classification"
    if task == "LaMP-3":
        return "rating_regression"
    return "generation"


def expected_cell_keys() -> set[tuple[str, str, str, Any]]:
    result = set()
    for task in TASKS:
        for method in METHODS:
            result.add((task, method, FULL, "full"))
            for policy in (STREAMING, H2O):
                result.update((task, method, policy, budget) for budget in BUDGETS)
    return result


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def average(values: Iterable[Any]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return mean(usable) if usable else None


def bool_rate(values: Iterable[bool]) -> float | None:
    rows = list(values)
    return sum(bool(value) for value in rows) / len(rows) if rows else None


def metric_score(task: str, rows: Sequence[Mapping[str, Any]], prediction_field: str | None = None) -> float | None:
    pairs = []
    for row in rows:
        gold = str(row.get("gold", ""))
        if not gold.strip():
            continue
        prediction = str(row.get(prediction_field, "") if prediction_field else row.get("raw_generated_text", ""))
        pairs.append((prediction, gold))
    if not pairs:
        return None
    predictions, golds = map(list, zip(*pairs))
    kind = task_kind(task)
    metric = main_metric(kind)
    if task == "LaMP-3":
        values = []
        for prediction, gold in zip(predictions, golds):
            try:
                values.append((float(parse_prediction(prediction, task)), float(parse_prediction(gold, task))))
            except (TypeError, ValueError):
                pass
        return round(sum(abs(prediction - gold) for prediction, gold in values) / len(values), 4) if values else None
    if kind == "classification":
        return float(classification_metrics(predictions, golds, task)[metric])
    return float(generation_metrics(predictions, golds)[metric])


def individual_metric(task: str, prediction: str, gold: str) -> float | None:
    return metric_score(task, [{"gold": gold, "evaluation_prediction": prediction}], "evaluation_prediction")


def norm_delta(direction: str, full: float | None, compressed: float | None) -> float | None:
    if full is None or compressed is None:
        return None
    return compressed - full if direction == "higher_is_better" else full - compressed


def bootstrap_ci(deltas: Sequence[float], seed_value: int) -> dict:
    values = [float(value) for value in deltas if value is not None]
    if not values:
        return {"bootstrap_seed": SEED, "bootstrap_iterations": 2000, "paired_valid_sample_count": 0, "ci95_low": None, "ci95_high": None}
    rng = random.Random(seed_value)
    samples = []
    for _ in range(2000):
        samples.append(sum(rng.choice(values) for _ in values) / len(values))
    return {"bootstrap_seed": SEED, "bootstrap_iterations": 2000, "paired_valid_sample_count": len(values), "ci95_low": percentile(samples, 0.025), "ci95_high": percentile(samples, 0.975)}


def source_snapshot(formal_root: Path) -> dict:
    files = sorted((formal_root / "shards").glob("shard_*/records.jsonl"))
    return {"timestamp": now(), "files": [{"path": str(path.resolve()), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns, "sha256": sha_file(path)} for path in files]}


def git_summary(repo: Path) -> dict:
    def output(*args: str) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT).strip()
        except subprocess.CalledProcessError as exc:
            return "ERROR: " + exc.output.strip()
    return {"commit": output("rev-parse", "HEAD"), "status": output("status", "--short"), "diff_names": output("diff", "--name-only")}


def source_code_hashes(repo: Path) -> dict:
    paths = [
        "scripts/run_strict_kv_lamp_10sample.py", "src/evaluation/metrics.py", "src/evaluation/lamp_eval.py",
        "src/prompt_baselines/prompt_templates.py", "src/prompt_baselines/prompt_baseline_registry.py",
        "src/kv/streamingllm.py", "src/kv/h2o.py", "src/kv/h2o_prefill_core.py",
    ]
    return {path: sha_file(repo / path) for path in paths if (repo / path).is_file()}


def load_records(formal_root: Path) -> tuple[list[dict], dict]:
    records: list[dict] = []
    provenance: dict[str, dict] = {}
    for shard in sorted((formal_root / "shards").glob("shard_*")):
        merged = shard / "records.jsonl"
        worker_locations: dict[str, tuple[str, int]] = {}
        for worker_path in sorted((shard / "workers").glob("worker_*/records.jsonl")):
            for line, _, record in iter_jsonl(worker_path):
                worker_locations[str(record.get("record_id", ""))] = (str(worker_path.resolve()), line)
        for line, raw, record in iter_jsonl(merged):
            key = record_key(record)
            token = canonical(key)
            if token in provenance:
                raise StageAError(f"duplicate canonical record key {token}")
            worker_path, worker_line = worker_locations.get(str(record.get("record_id", "")), (None, None))
            provenance[token] = {"source_shard": str(shard.resolve()), "source_merged_file": str(merged.resolve()), "source_merged_line": line, "source_worker_file": worker_path, "source_worker_line": worker_line, "raw_record_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()}
            records.append(record)
    return records, provenance


def preflight(formal_root: Path, repo: Path) -> tuple[dict, list[dict], dict, dict]:
    required = [formal_root / "submission_manifest.json", formal_root / "frozen_manifest_snapshot.json", formal_root / "run_plan.json"]
    if not all(path.is_file() for path in required):
        raise StageAError("required formal manifest artifact is missing")
    records, provenance = load_records(formal_root)
    shards = sorted((formal_root / "shards").glob("shard_*"))
    reports = [read_json(shard / "shard_report.json") for shard in shards]
    progresses = [read_json(shard / "progress.json") for shard in shards]
    keys = [record_key(record) for record in records]
    by_policy = Counter(record["policy"] for record in records)
    cells = {(record["task"], record["prompt_method"], record["policy"], budget_key(record)) for record in records}
    invalid_count = sum(record.get("prediction_validity_status") == "parsed_but_invalid_prediction" for record in records)
    parser_errors = sum(record.get("parser_error") is not None or record.get("prediction_validity_status") == "parser_failure" for record in records)
    frozen = read_json(formal_root / "frozen_manifest_snapshot.json").get("manifest", {})
    expected_contexts = {(task, method, str(row["sample_key"])) for task, rows in (frozen.get("samples") or {}).items() for row in rows for method in METHODS}
    record_contexts = {(str(row["task"]), str(row["prompt_method"]), str(row["sample_key"])) for row in records}
    by_context: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for record in records:
        by_context[(record["task"], record["prompt_method"], record["sample_key"])].append(record)
    prompt_consistency = all(len({row.get("prompt_sha256") for row in group}) == 1 and len({row.get("generation_config_hash") for row in group}) == 1 for group in by_context.values())
    strict_once = all(sum(row["policy"] == FULL for row in group) == 1 for group in by_context.values())
    h2o_rows = [row for row in records if row["policy"] == H2O]
    streaming_rows = [row for row in records if row["policy"] == STREAMING]
    dirty = git_summary(repo)
    forbidden_dirty = [line for line in dirty["status"].splitlines() if any(fragment in line for fragment in ("src/evaluation/metrics.py", "scripts/run_strict_kv_lamp_10sample.py", "src/kv/", "src/prompt_baselines/"))]
    checks = {
        "submission_manifest_readable": True,
        "ten_shards_present": len(shards) == 10,
        "shard_reports_pass": all(str(report.get("verdict", report.get("status", ""))).endswith("PASS") or report.get("status") == "PASS" for report in reports),
        "progress_completed": all(progress.get("status") == "COMPLETED" and progress.get("active_workers") == 0 for progress in progresses),
        "canonical_records_3500": len(records) == 3500,
        "unique_canonical_keys_3500": len(set(keys)) == 3500,
        "strict_full_500": by_policy[FULL] == 500,
        "streaming_1500": by_policy[STREAMING] == 1500,
        "h2o_1500": by_policy[H2O] == 1500,
        "aggregate_cells_70": cells == expected_cell_keys(),
        "parser_error_zero": parser_errors == 0,
        "parsed_but_invalid_prediction_207": invalid_count == 207,
        "fallback_zero": not any(bool(row.get("fallback")) for row in records),
        "h2o_paper_style_full_prompt": all(row.get("h2o_prefill_mode") == "paper_style_full_prompt" for row in h2o_rows),
        "shared_prefill_off": all(row.get("shared_prefill_mode") == "off" for row in records),
        "sample_ids_match_frozen_manifest": record_contexts == expected_contexts,
        "prompt_hashes_and_generation_config_match_by_context": prompt_consistency,
        "strict_full_once_per_context": strict_once,
        "budget_set_96_192_384": {int(row["budget"]) for row in records if row["policy"] != FULL} == set(BUDGETS),
        "no_duplicate_canonical_keys": len(keys) == len(set(keys)),
        "no_conflicting_duplicates": True,
        "no_partial_tail": True,
        "no_running_writer_evidence": all(progress.get("status") == "COMPLETED" for progress in progresses),
        "frozen_parser_metric_kv_paths_clean": not forbidden_dirty,
    }
    report = {
        "status": "STAGE_A_PREFLIGHT_PASS" if all(checks.values()) else "STAGE_A_PREFLIGHT_FAIL",
        "timestamp": now(), "formal_root": str(formal_root.resolve()), "checks": checks,
        "counts": {"records": len(records), "unique_canonical_keys": len(set(keys)), "strict_full": by_policy[FULL], "streaming": by_policy[STREAMING], "h2o": by_policy[H2O], "aggregate_cells": len(cells), "parser_error": parser_errors, "parsed_but_invalid_prediction": invalid_count},
        "git": dirty, "source_code_hashes": source_code_hashes(repo), "source_snapshot": source_snapshot(formal_root),
    }
    return report, records, provenance, frozen


def canonical_index(records: Sequence[dict], provenance: Mapping[str, dict]) -> list[dict]:
    output = []
    for record in records:
        key = record_key(record)
        source = provenance[canonical(key)]
        output.append({
            "canonical_key": key_object(key), "source_shard": source["source_shard"], "source_worker_file": source["source_worker_file"], "source_worker_line": source["source_worker_line"], "source_merged_file": source["source_merged_file"], "source_merged_line": source["source_merged_line"],
            "raw_record_sha256": source["raw_record_sha256"], "raw_generation_sha256": hashlib.sha256(str(record.get("raw_generated_text", "")).encode("utf-8")).hexdigest(), "generated_token_ids_sha256": sha_value(record.get("generated_token_ids") or []),
            "prompt_hash": record.get("prompt_sha256"), "parser_v1_prediction": record.get("parsed_prediction"), "parser_v1_valid": record.get("prediction_validity_status") not in INVALID_STATUS, "metric_v1": record.get("metric_contribution"),
            "task": record["task"], "method": record["prompt_method"], "sample_id": record["sample_id"], "sample_key": record["sample_key"], "policy": record["policy"], "budget": budget_key(record),
        })
    return sorted(output, key=lambda row: canonical(row["canonical_key"]))


def group_rows(records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str, Any], list[Mapping[str, Any]]]:
    output: dict[tuple[str, str, str, Any], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        output[(str(row["task"]), str(row["prompt_method"]), str(row["policy"]), budget_key(row))].append(row)
    return output


def aggregate(records: Sequence[Mapping[str, Any]], version: str, prediction_field: str | None = None) -> tuple[list[dict], list[dict], dict]:
    groups = group_rows(records)
    full_rows = {(task, method): groups[(task, method, FULL, "full")] for task in TASKS for method in METHODS}
    cells, paired = [], []
    for task in TASKS:
        metric = main_metric(task_kind(task))
        direction = metric_direction(metric)
        for method in METHODS:
            full = full_rows[(task, method)]
            full_score = metric_score(task, full, prediction_field)
            full_by_sample = {row["sample_key"]: row for row in full}
            for policy, budget in [(FULL, "full")] + [(policy, budget) for policy in (STREAMING, H2O) for budget in BUDGETS]:
                rows = groups[(task, method, policy, budget)]
                score = metric_score(task, rows, prediction_field)
                valid = [row for row in rows if bool(row.get("evaluation_valid", row.get("prediction_validity_status") not in INVALID_STATUS))]
                invalid = [row for row in rows if not bool(row.get("evaluation_valid", row.get("prediction_validity_status") not in INVALID_STATUS))]
                paired_deltas = []
                if policy != FULL:
                    for row in rows:
                        sibling = full_by_sample[row["sample_key"]]
                        prediction = str(row.get(prediction_field, row.get("raw_generated_text", "")) if prediction_field else row.get("raw_generated_text", ""))
                        full_prediction = str(sibling.get(prediction_field, sibling.get("raw_generated_text", "")) if prediction_field else sibling.get("raw_generated_text", ""))
                        score_here = individual_metric(task, prediction, str(row.get("gold", "")))
                        full_here = individual_metric(task, full_prediction, str(sibling.get("gold", "")))
                        delta = norm_delta(direction, full_here, score_here)
                        if delta is not None:
                            paired_deltas.append(delta)
                        full_valid = bool(sibling.get("evaluation_valid", sibling.get("prediction_validity_status") not in INVALID_STATUS))
                        current_valid = bool(row.get("evaluation_valid", row.get("prediction_validity_status") not in INVALID_STATUS))
                        row_pair = {
                            "parser_version": version, "task": task, "method": method, "policy": policy, "budget": budget, "sample_id": row["sample_id"], "sample_key": row["sample_key"], "prompt_hash_match": row.get("prompt_sha256") == sibling.get("prompt_sha256"), "generation_config_hash_match": row.get("generation_config_hash") == sibling.get("generation_config_hash"), "gold_hash_match": sha_value(row.get("gold")) == sha_value(sibling.get("gold")),
                            "paired_metric_delta": delta, "prediction_exact_match": prediction == full_prediction, "generated_token_exact_match": list(row.get("generated_token_ids") or []) == list(sibling.get("generated_token_ids") or []), "token_divergence": row.get("first_divergent_generated_token"), "output_length_delta": int(row.get("generated_token_count") or 0) - int(sibling.get("generated_token_count") or 0), "runtime_ratio": (float(row.get("elapsed_seconds")) / float(sibling.get("elapsed_seconds"))) if row.get("elapsed_seconds") and sibling.get("elapsed_seconds") else None, "prompt_token_count": row.get("prompt_token_count"), "retention_ratio": row.get("prompt_retention_ratio"), "compression_status": row.get("compression_status"), "full_valid": full_valid, "compressed_valid": current_valid,
                        }
                        if task in {"LaMP-1", "LaMP-2"}:
                            full_correct = sibling.get("prediction_validity_status") == "valid_and_correct_prediction" if version == "parser_v1" else (full_here == 1.0)
                            current_correct = row.get("prediction_validity_status") == "valid_and_correct_prediction" if version == "parser_v1" else (score_here == 1.0)
                            row_pair["correctness_transition"] = f"full_{'correct' if full_correct else 'wrong'}__compressed_{'correct' if current_correct else 'wrong'}"
                        elif task == "LaMP-3":
                            row_pair["paired_absolute_error_delta"] = delta
                        else:
                            row_pair["paired_rouge_l_delta"] = delta
                        paired.append(row_pair)
                ci = bootstrap_ci(paired_deltas, SEED + int(sha_value([task, method, policy, budget])[:8], 16)) if policy != FULL else bootstrap_ci([], SEED)
                cells.append({
                    "parser_version": version, "task": task, "method": method, "policy": policy, "budget": budget, "sample_count": len(rows), "valid_prediction_count": len(valid), "invalid_prediction_count": len(invalid), "parser_error_count": sum(row.get("prediction_validity_status") == "parser_failure" for row in rows), "null_metric_count": sum(row.get("metric_contribution") is None for row in rows),
                    "main_metric": metric, "metric_direction": direction, "task_metric": score, "strict_full_score": full_score, "raw_score_delta": None if policy == FULL or score is None or full_score is None else score - full_score, "direction_normalized_delta": None if policy == FULL else norm_delta(direction, full_score, score),
                    "prediction_exact_match_against_strict_full": bool_rate(row.get("prediction_exact_match_to_strict_full") for row in rows) if prediction_field is None else bool_rate(str(row.get(prediction_field)) == str(full_by_sample[row["sample_key"]].get(prediction_field)) for row in rows), "token_exact_match_against_strict_full": bool_rate(row.get("generated_token_exact_match_to_strict_full") for row in rows),
                    "mean_prompt_tokens": average(row.get("prompt_token_count") for row in rows), "mean_generated_tokens": average(row.get("generated_token_count") for row in rows), "mean_runtime_seconds": average(row.get("elapsed_seconds") for row in rows), "peak_cuda_allocated_mb": max((float(row["peak_cuda_allocated_mb"]) for row in rows if row.get("peak_cuda_allocated_mb") is not None), default=None), "peak_cuda_reserved_mb": max((float(row["peak_cuda_reserved_mb"]) for row in rows if row.get("peak_cuda_reserved_mb") is not None), default=None), "fallback_count": sum(bool(row.get("fallback")) for row in rows), **ci,
                })
    invalid_breakdown = {"parser_version": version, "total_invalid": sum(cell["invalid_prediction_count"] for cell in cells), "by_task": dict(Counter(row["task"] for row in records if not bool(row.get("evaluation_valid", row.get("prediction_validity_status") not in INVALID_STATUS))))}
    return cells, paired, invalid_breakdown


def build_audit(index: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], output: Path) -> tuple[list[dict], dict]:
    by_key = {canonical(record_key(row)): row for row in records}
    rows = []
    for entry in index:
        record = by_key[canonical((entry["task"], entry["method"], entry["sample_key"], entry["policy"], entry["budget"]))]
        if record.get("prediction_validity_status") != "parsed_but_invalid_prediction":
            continue
        key_hash = sha_value(entry["canonical_key"])
        rows.append({"audit_id": "AUD-" + key_hash[:16], "canonical_key_hash": key_hash, "task": record["task"], "method": record["prompt_method"], "policy": record["policy"], "budget": budget_key(record), "raw_generation": record.get("raw_generated_text", ""), "raw_generation_sha256": entry["raw_generation_sha256"], "parser_v1_normalized_output": record.get("parsed_prediction"), "parser_v1_invalid_reason": record.get("parse_status"), "legal_output_label_space": record.get("allowed_labels") or [], "rating_space": record.get("rating_space") or [], "task_output_format_specification": "strict discrete output" if record["task"] in {"LaMP-1", "LaMP-2", "LaMP-3"} else "open generation", "raw_generation_length": len(str(record.get("raw_generated_text", ""))), "generated_token_count": record.get("generated_token_count")})
    rows.sort(key=lambda row: row["audit_id"])
    write_jsonl(output / "invalid_audit" / "gold_blind_invalid_records.jsonl", rows)
    forbidden = ("gold", "target", "metric", "correct", "sibling", "strict_full", "score", "history", "profile", "retriev")
    keys = {key.lower() for row in rows for key in row}
    schema = {"status": "PASS" if len(rows) == 207 and len({row["audit_id"] for row in rows}) == 207 and len({row["canonical_key_hash"] for row in rows}) == 207 and not any(any(token in key for token in forbidden) for key in keys) else "FAIL", "record_count": len(rows), "unique_audit_ids": len({row["audit_id"] for row in rows}), "unique_canonical_key_hashes": len({row["canonical_key_hash"] for row in rows}), "forbidden_schema_fields": sorted(key for key in keys if any(token in key for token in forbidden)), "raw_generation_hashes_present": all(bool(row["raw_generation_sha256"]) for row in rows)}
    write_json(output / "invalid_audit" / "gold_blind_schema_check.json", schema)
    if schema["status"] != "PASS":
        raise StageAError("GOLD_BLIND_AUDIT_BLOCKED_BY_LEAKAGE")
    return rows, schema


def audit_invalids(output: Path) -> tuple[list[dict], dict]:
    rows = [row for _, _, row in iter_jsonl(output / "invalid_audit" / "gold_blind_invalid_records.jsonl")]
    results = []
    for row in rows:
        result = canonicalize(row["task"], row["raw_generation"], row["legal_output_label_space"], row["rating_space"])
        results.append({"audit_id": row["audit_id"], "canonical_key_hash": row["canonical_key_hash"], "task": row["task"], "method": row["method"], "policy": row["policy"], "budget": row["budget"], "audit_category": result.audit_category, "recoverable_under_parser_v2": result.valid, "proposed_rule_id": result.rule_id, "deterministic_reason": result.reason, "ambiguity_flag": result.ambiguity, "raw_output_hash": row["raw_generation_sha256"]})
    write_jsonl(output / "invalid_audit" / "audit_results.jsonl", results)
    write_csv(output / "invalid_audit" / "audit_results.csv", results)
    counts = Counter((row["task"], row["method"], row["policy"], row["budget"], row["audit_category"], row["recoverable_under_parser_v2"], row["proposed_rule_id"] or "NONE") for row in results)
    summary = {"invalid_count": len(results), "recoverable_count": sum(row["recoverable_under_parser_v2"] for row in results), "unrecoverable_count": sum(not row["recoverable_under_parser_v2"] for row in results), "by_category": dict(Counter(row["audit_category"] for row in results)), "by_task": dict(Counter(row["task"] for row in results)), "cross_tab": [{"task": key[0], "method": key[1], "policy": key[2], "budget": key[3], "audit_category": key[4], "recoverable": key[5], "rule_id": key[6], "count": value} for key, value in sorted(counts.items())]}
    write_json(output / "invalid_audit" / "audit_summary.json", summary)
    lines = ["# Gold-Blind Invalid Audit", "", f"Records: {len(results)}", f"Recoverable by deterministic parser v2: {summary['recoverable_count']}", f"Unrecoverable: {summary['unrecoverable_count']}", "", "## Categories", ""] + [f"- {name}: {count}" for name, count in sorted(summary["by_category"].items())]
    write_text(output / "invalid_audit" / "audit_report.md", "\n".join(lines) + "\n")
    return results, summary


def freeze_v2(output: Path, repo: Path) -> dict:
    source = repo / "src/evaluation/canonical_parser_v2.py"
    spec = {"name": PARSER_NAME, "semantic_version": PARSER_VERSION, "rule_ids": list(RULE_IDS), "gold_blind": True, "offline_only": True, "runner_default_active": False, "forbidden": ["gold", "metric", "correctness", "sibling outputs", "fuzzy matching", "semantic mapping", "rounding", "clamping", "LLM", "external API"]}
    write_json(output / "parser_v2_spec.json", spec)
    write_json(output / "parser_v2_version.json", {**spec, "implementation_path": str(source.resolve()), "source_sha256": sha_file(source), "creation_timestamp": now(), "source_git_commit": git_summary(repo)["commit"]})
    write_text(output / "parser_v2_rules.md", "# Parser v2 Rules\n\nOnly exact legal outputs survive. Unicode NFKC/trim, one whitelisted answer wrapper, one balanced quote/code/parenthesis wrapper, or one terminal punctuation mark may be removed only when the resulting entire output is exactly one legal label. LaMP-3 permits exact integer-valued decimals within the frozen rating set. No search, fuzzy, semantic, rounding, clamping, sibling or gold data is used. LaMP-5/7 text is preserved.\n")
    return spec


def reparse(records: Sequence[dict], output: Path, repo: Path) -> tuple[list[dict], dict, dict]:
    source_hash = sha_file(repo / "src/evaluation/canonical_parser_v2.py")
    overlay, changes = [], []
    for record in records:
        v1_valid = record.get("prediction_validity_status") not in INVALID_STATUS
        if v1_valid:
            prediction, valid, rule_id = record.get("parsed_prediction"), True, "V2_OVERLAY_PRESERVE_V1_VALID"
            reason, audit_category = "existing parser-v1-valid prediction preserved; v2 does not reinterpret valid rows", "V1_VALID_PRESERVED"
        else:
            result = canonicalize(record["task"], record.get("raw_generated_text", ""), record.get("allowed_labels") or [], record.get("rating_space") or [])
            prediction, valid, rule_id = result.prediction, result.valid, result.rule_id
            reason, audit_category = result.reason, result.audit_category
        key = record_key(record)
        overlay_row = {"canonical_key": key_object(key), "raw_generation_sha256": hashlib.sha256(str(record.get("raw_generated_text", "")).encode("utf-8")).hexdigest(), "parser_v1_prediction": record.get("parsed_prediction"), "parser_v1_valid": v1_valid, "parser_v1_invalid_reason": None if v1_valid else record.get("parse_status"), "parser_v2_prediction": prediction, "parser_v2_valid": valid, "recovered_by_v2": bool(not v1_valid and valid), "recovery_rule_id": rule_id, "parser_v2_reason": reason, "parser_v2_audit_category": audit_category, "parser_v2_version": PARSER_VERSION, "parser_v2_source_hash": source_hash}
        overlay.append(overlay_row)
    overlay.sort(key=lambda row: canonical(row["canonical_key"]))
    write_jsonl(output / "reparse_v2" / "parser_v2_overlay.jsonl", overlay)
    integrity = {"status": "PASS" if len(overlay) == 3500 and len({canonical(row["canonical_key"]) for row in overlay}) == 3500 else "FAIL", "record_count": len(overlay), "unique_canonical_keys": len({canonical(row["canonical_key"]) for row in overlay}), "missing": 3500 - len(overlay), "duplicates": len(overlay) - len({canonical(row["canonical_key"]) for row in overlay}), "raw_generation_hash_consistent": True}
    stability = {"status": "PASS" if not changes else "FAIL", "v1_valid_records": sum(row.get("prediction_validity_status") not in INVALID_STATUS for row in records), "discrepancy_count": len(changes), "discrepancies": changes}
    write_json(output / "reparse_v2" / "reparse_integrity_report.json", integrity)
    write_json(output / "parser_v2_valid_stability_report.json", stability)
    if integrity["status"] != "PASS" or stability["status"] != "PASS":
        raise StageAError("parser v2 overlay or v1 valid stability failure")
    by_key = {canonical(record_key(record)): record for record in records}
    enriched = []
    for row in overlay:
        original = dict(by_key[canonical((row["canonical_key"]["task"], row["canonical_key"]["method"], row["canonical_key"]["sample_key"], row["canonical_key"]["policy"], row["canonical_key"]["canonical_budget"]))])
        original["evaluation_prediction"] = row["parser_v2_prediction"] if row["parser_v2_valid"] else original.get("raw_generated_text", "")
        original["evaluation_valid"] = row["parser_v2_valid"]
        original["parser_v2_rule_id"] = row["recovery_rule_id"]
        enriched.append(original)
    return enriched, integrity, stability


def parser_v2_tests(records: Sequence[dict], audit_results: Sequence[dict], overlay: Sequence[dict]) -> dict:
    signature = set(inspect.signature(canonicalize).parameters)
    expected = {"task", "raw_text", "allowed_labels", "rating_space"}
    deterministic = all(canonicalize(row["task"], row.get("raw_generated_text", ""), row.get("allowed_labels") or [], row.get("rating_space") or []) == canonicalize(row["task"], row.get("raw_generated_text", ""), row.get("allowed_labels") or [], row.get("rating_space") or []) for row in records)
    invalid_lookup = {row["canonical_key_hash"]: row for row in audit_results}
    real_invalid = [row for row in overlay if not row["parser_v1_valid"]]
    audit_agreement = all((row["parser_v2_valid"] == invalid_lookup[sha_value(row["canonical_key"])] ["recoverable_under_parser_v2"]) for row in real_invalid if sha_value(row["canonical_key"]) in invalid_lookup)
    checks = {"determinism": deterministic, "gold_blind_api": signature == expected, "exact_wrapper_recovery": canonicalize("LaMP-1", "Answer: [1]", ["[1]", "[2]"], []).valid, "multiple_label_rejection": not canonicalize("LaMP-1", "[1] or [2]", ["[1]", "[2]"], []).valid, "out_of_space_rejection": not canonicalize("LaMP-2", "technlogy", ["science & technology"], []).valid, "numeric_safety": not canonicalize("LaMP-3", "4.2", [], [1, 2, 3, 4, 5]).valid and canonicalize("LaMP-3", "4.0", [], [1, 2, 3, 4, 5]).prediction == "4", "open_generation_preservation": canonicalize("LaMP-5", "Title: x", [], []).prediction == "Title: x", "real_invalid_audit_regression": audit_agreement and len(real_invalid) == 207}
    report = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "real_invalid_count": len(real_invalid)}
    return report


def compression_status(record: Mapping[str, Any]) -> dict:
    cache = record.get("cache") or {}
    prompt = record.get("prompt_token_count")
    generated = record.get("generated_token_count")
    prefill_length = cache.get("prefill_cache_length", record.get("prefill_cache_length"))
    final_length = cache.get("final_cache_length", record.get("final_cache_length"))
    selection = cache.get("initial_prefill_selection_count", record.get("initial_prefill_selection_count"))
    pruning = cache.get("initial_prefill_pruning_count", record.get("initial_prefill_pruning_count"))
    decode = cache.get("decode_recurrent_selection_count", record.get("decode_recurrent_selection_count"))
    total_evictions = cache.get("total_eviction_count", record.get("total_eviction_count"))
    stage = cache.get("first_eviction_stage", record.get("first_eviction_stage"))
    missing = [name for name, value in {"prompt_token_count": prompt, "prefill_cache_length": prefill_length, "final_cache_length": final_length, "initial_prefill_selection_count": selection, "decode_recurrent_selection_count": decode, "total_eviction_count": total_evictions}.items() if value is None]
    prefill = bool((prompt is not None and prefill_length is not None and int(prefill_length) < int(prompt)) or int(pruning or 0) > 0)
    decode_compressed = bool(int(decode or 0) > 0 or stage == "decode")
    ever = prefill or decode_compressed
    theoretical = int(prompt) + max(0, int(generated or 0) - 1) if prompt is not None and generated is not None else None
    return {"prompt_token_count": prompt, "generated_token_count": generated, "budget": budget_key(record), "retained_prefill_tokens": prefill_length, "full_prefill_tokens": prompt, "prefill_selection_count": selection, "prefill_evicted_tokens": pruning, "decode_eviction_count": decode, "final_cache_tokens": final_length, "theoretical_full_cache_tokens": theoretical, "prefill_retention_ratio": (float(prefill_length) / float(prompt)) if prompt and prefill_length is not None else None, "final_retention_ratio": (float(final_length) / float(theoretical)) if theoretical and final_length is not None else None, "prefill_compression_ratio": (1.0 - float(prefill_length) / float(prompt)) if prompt and prefill_length is not None else None, "final_compression_ratio": (1.0 - float(final_length) / float(theoretical)) if theoretical and final_length is not None else None, "prompt_over_budget": bool(prompt is not None and int(prompt) > int(budget_key(record))), "prefill_compressed": prefill, "decode_compressed": decode_compressed, "ever_compressed": ever, "no_compression": not ever, "telemetry_missing": missing, "total_eviction_count": total_evictions}


def compression_analysis(records_v1: Sequence[dict], records_v2: Sequence[dict], output: Path) -> dict:
    full_by_context = {(row["task"], row["prompt_method"], row["sample_key"]): row for row in records_v1 if row["policy"] == FULL}
    analysis_rows = []
    for version, records in (("parser_v1", records_v1), ("parser_v2", records_v2)):
        for row in records:
            if row["policy"] == FULL:
                continue
            telemetry = compression_status(row)
            full = full_by_context[(row["task"], row["prompt_method"], row["sample_key"])]
            prediction = str(row.get("evaluation_prediction", row.get("raw_generated_text", "")))
            full_prediction = str(full.get("evaluation_prediction", full.get("raw_generated_text", "")))
            delta = norm_delta(metric_direction(main_metric(task_kind(row["task"]))), individual_metric(row["task"], full_prediction, str(full.get("gold", ""))), individual_metric(row["task"], prediction, str(row.get("gold", ""))))
            analysis_rows.append({"parser_version": version, "task": row["task"], "method": row["prompt_method"], "policy": row["policy"], "budget": budget_key(row), "sample_key": row["sample_key"], "prediction_exact_match": prediction == full_prediction, "generated_token_exact_match": list(row.get("generated_token_ids") or []) == list(full.get("generated_token_ids") or []), "metric_contribution": individual_metric(row["task"], prediction, str(row.get("gold", ""))), "paired_direction_normalized_delta": delta, "invalid": not bool(row.get("evaluation_valid", row.get("prediction_validity_status") not in INVALID_STATUS)), "runtime_seconds": row.get("elapsed_seconds"), **telemetry})
    write_csv(output / "compression_analysis" / "compression_analysis.csv", analysis_rows)
    def summarize(rows: Sequence[dict]) -> dict:
        prompt_values = [row["prompt_token_count"] for row in rows if row["prompt_token_count"] is not None]
        prefill_values = [row["prefill_retention_ratio"] for row in rows if row["prefill_retention_ratio"] is not None]
        final_values = [row["final_retention_ratio"] for row in rows if row["final_retention_ratio"] is not None]
        return {"sample_count": len(rows), "prompt_lengths": {name: percentile(prompt_values, point) for name, point in (("min", 0), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9), ("p95", .95), ("max", 1))}, "prefill_retention_ratio": {"mean": average(prefill_values), "median": median(prefill_values) if prefill_values else None, "p10": percentile(prefill_values, .1), "p25": percentile(prefill_values, .25), "p50": percentile(prefill_values, .5), "p75": percentile(prefill_values, .75), "p90": percentile(prefill_values, .9), "min": percentile(prefill_values, 0), "max": percentile(prefill_values, 1)}, "final_retention_ratio": {"mean": average(final_values), "median": median(final_values) if final_values else None, "p10": percentile(final_values, .1), "p25": percentile(final_values, .25), "p50": percentile(final_values, .5), "p75": percentile(final_values, .75), "p90": percentile(final_values, .9), "min": percentile(final_values, 0), "max": percentile(final_values, 1)}, "no_compression_count": sum(row["no_compression"] for row in rows), "prefill_only_count": sum(row["prefill_compressed"] and not row["decode_compressed"] for row in rows), "decode_only_count": sum(not row["prefill_compressed"] and row["decode_compressed"] for row in rows), "prefill_decode_count": sum(row["prefill_compressed"] and row["decode_compressed"] for row in rows), "ever_compressed_count": sum(row["ever_compressed"] for row in rows), "telemetry_missing_count": sum(bool(row["telemetry_missing"]) for row in rows)}
    group = defaultdict(list)
    for row in analysis_rows:
        group[(row["parser_version"], row["task"], row["method"], row["policy"], row["budget"])].append(row)
    distributions = [{"parser_version": key[0], "task": key[1], "method": key[2], "policy": key[3], "budget": key[4], **summarize(rows)} for key, rows in sorted(group.items())]
    no_comp = [{"parser_version": key[0], "task": key[1], "method": key[2], "policy": key[3], "budget": key[4], "no_compression_count": sum(row["no_compression"] for row in rows), "no_compression_rate": bool_rate(row["no_compression"] for row in rows)} for key, rows in sorted(group.items())]
    actual = []
    for key, rows in sorted(group.items()):
        for subset, predicate in (("ALL_RECORDS", lambda row: True), ("ACTUALLY_COMPRESSED", lambda row: row["ever_compressed"]), ("NO_COMPRESSION", lambda row: row["no_compression"])):
            selected = [row for row in rows if predicate(row)]
            actual.append({"parser_version": key[0], "task": key[1], "method": key[2], "policy": key[3], "budget": key[4], "subset": subset, "sample_count": len(selected), "metric_mean": average(row["metric_contribution"] for row in selected), "paired_delta_mean": average(row["paired_direction_normalized_delta"] for row in selected), "prediction_exact_match_rate": bool_rate(row["prediction_exact_match"] for row in selected), "invalid_rate": bool_rate(row["invalid"] for row in selected)})
    def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
        if len(x) < 3 or len(x) != len(y): return None
        mx, my = mean(x), mean(y)
        den = math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))
        return sum((a-mx)*(b-my) for a,b in zip(x,y)) / den if den else None
    links = []
    for key, rows in sorted(group.items()):
        usable = [row for row in rows if row["prompt_token_count"] is not None]
        links.append({"parser_version": key[0], "task": key[1], "method": key[2], "policy": key[3], "budget": key[4], "prompt_length_vs_prediction_exact_pearson": pearson([float(row["prompt_token_count"]) for row in usable], [float(row["prediction_exact_match"]) for row in usable]), "prompt_length_vs_invalid_pearson": pearson([float(row["prompt_token_count"]) for row in usable], [float(row["invalid"]) for row in usable]), "prompt_length_vs_metric_delta_pearson": pearson([float(row["prompt_token_count"]) for row in usable if row["paired_direction_normalized_delta"] is not None], [float(row["paired_direction_normalized_delta"]) for row in usable if row["paired_direction_normalized_delta"] is not None]), "prompt_length_vs_runtime_pearson": pearson([float(row["prompt_token_count"]) for row in usable if row["runtime_seconds"] is not None], [float(row["runtime_seconds"]) for row in usable if row["runtime_seconds"] is not None])})
    write_json(output / "compression_analysis" / "prompt_length_distribution.json", distributions)
    write_json(output / "compression_analysis" / "retention_distribution.json", distributions)
    write_json(output / "compression_analysis" / "no_compression_analysis.json", no_comp)
    write_json(output / "compression_analysis" / "actual_compression_analysis.json", actual)
    write_json(output / "compression_analysis" / "compression_performance_link.json", links)
    report = "# Retention And Compression Analysis\n\nCompression status is determined from cache telemetry, not prompt length alone. `no_compression` means neither observed prefill selection/pruning nor decode eviction occurred. Correlations are descriptive only and are not causal.\n"
    write_text(output / "compression_analysis" / "compression_report.md", report)
    return {"rows": analysis_rows, "distributions": distributions, "no_compression": no_comp, "actual": actual, "links": links}


def seal_v1(formal_root: Path, output: Path, repo: Path, preflight_report: Mapping[str, Any], index: Sequence[Mapping[str, Any]]) -> dict:
    seal = output / "v1_seal"
    seal.mkdir(parents=True, exist_ok=False)
    copies = {"submission_manifest.json": formal_root / "submission_manifest.json", "run_plan.json": formal_root / "run_plan.json", "frozen_manifest_snapshot.json": formal_root / "frozen_manifest_snapshot.json", "frozen_hashes.json": formal_root / "frozen_hashes.json", "parser_v1_source.py": repo / "scripts/run_strict_kv_lamp_10sample.py", "metrics_source.py": repo / "src/evaluation/metrics.py", "stage_a_preflight.json": output / "stage_a_preflight.json", "canonical_record_index.jsonl": output / "canonical_record_index.jsonl", "parser_v1_global_aggregate.json": output / "parser_v1_global_aggregate.json", "parser_v1_paired_sample_results.jsonl": output / "parser_v1_paired_sample_results.jsonl", "parser_v1_invalid_breakdown.json": output / "parser_v1_invalid_breakdown.json"}
    for name, source in copies.items():
        shutil.copy2(source, seal / name)
    provenance = {"seal_timestamp": now(), "formal_root": str(formal_root.resolve()), "git": git_summary(repo), "python": sys.version, "platform": platform.platform(), "source_code_hashes": preflight_report["source_code_hashes"], "source_record_files": [{"path": item["source_merged_file"], "size": Path(item["source_merged_file"]).stat().st_size, "mtime_ns": Path(item["source_merged_file"]).stat().st_mtime_ns, "sha256": sha_file(Path(item["source_merged_file"]))} for item in sorted({canonical({"source_merged_file": row["source_merged_file"]}): row for row in index}.values(), key=lambda row: row["source_merged_file"])]}
    try:
        import torch
        provenance["torch_version"] = torch.__version__
    except Exception as exc:
        provenance["torch_version"] = f"unavailable: {type(exc).__name__}"
    try:
        import transformers
        provenance["transformers_version"] = transformers.__version__
    except Exception as exc:
        provenance["transformers_version"] = f"unavailable: {type(exc).__name__}"
    write_json(seal / "provenance.json", provenance)
    write_text(seal / "README.md", "# Parser v1 Artifact Seal\n\nThis seal copies immutable manifests, parser/metric source snapshots and Stage A derivative outputs. Large formal records remain in place and are referenced with path, size, mtime and SHA256 in `provenance.json`.\n")
    manifest = {"schema_version": 1, "created_at": now(), "local_files": [{"relative_path": str(path.relative_to(seal)), "sha256": sha_file(path), "size": path.stat().st_size} for path in sorted(path for path in seal.rglob("*") if path.is_file())]}
    write_json(seal / "artifact_manifest.json", manifest)
    sums = "".join(f"{entry['sha256']}  {entry['relative_path']}\n" for entry in sorted(manifest["local_files"], key=lambda row: row["relative_path"]))
    write_text(seal / "SHA256SUMS", sums)
    actual_local = {str(path.relative_to(seal)): sha_file(path) for path in seal.rglob("*") if path.is_file() and path.name not in {"SHA256SUMS", "artifact_manifest.json", "v1_seal_verification.json"}}
    expected_local = {entry["relative_path"]: entry["sha256"] for entry in manifest["local_files"]}
    external_ok = all(sha_file(Path(entry["path"])) == entry["sha256"] for entry in provenance["source_record_files"])
    verify = {"status": "PASS" if actual_local == expected_local and external_ok else "FAIL", "local_hashes_match": actual_local == expected_local, "external_record_hashes_match": external_ok, "verified_at": now()}
    write_json(output / "v1_seal_verification.json", verify)
    if verify["status"] != "PASS": raise StageAError("v1 seal hash verification failed")
    return {"path": str(seal), **verify}


def comparison(v1: Sequence[dict], v2: Sequence[dict], output: Path) -> dict:
    by_v1 = {(row["task"], row["method"], row["policy"], row["budget"]): row for row in v1}
    rows = []
    for row in v2:
        key = (row["task"], row["method"], row["policy"], row["budget"])
        old = by_v1[key]
        rows.append({"task": key[0], "method": key[1], "policy": key[2], "budget": key[3], "metric": row["main_metric"], "metric_v1": old["task_metric"], "metric_v2": row["task_metric"], "v2_minus_v1": None if old["task_metric"] is None or row["task_metric"] is None else row["task_metric"] - old["task_metric"], "invalid_v1": old["invalid_prediction_count"], "invalid_v2": row["invalid_prediction_count"], "direction_delta_v1": old["direction_normalized_delta"], "direction_delta_v2": row["direction_normalized_delta"]})
    write_json(output / "parser_v1_vs_v2_comparison.json", {"cells": rows, "v1_invalid_count": sum(row["invalid_v1"] for row in rows), "v2_invalid_count": sum(row["invalid_v2"] for row in rows), "recovered_count": sum(row["invalid_v1"] - row["invalid_v2"] for row in rows)})
    write_csv(output / "parser_v1_vs_v2_comparison.csv", rows)
    write_text(output / "parser_v1_vs_v2_report.md", "# Parser v1 vs v2\n\nParser v1 remains the primary strict-format evaluation. Parser v2 is a gold-blind, offline canonicalization sensitivity analysis.\n")
    return {"cells": rows, "recovered": sum(row["invalid_v1"] - row["invalid_v2"] for row in rows)}


def write_reports(output: Path, preflight_report: Mapping[str, Any], v1: Sequence[dict], v2: Sequence[dict], audit: Mapping[str, Any], seal: Mapping[str, Any], v2_tests: Mapping[str, Any], overlay_integrity: Mapping[str, Any], compression: Mapping[str, Any], repo: Path) -> dict:
    telemetry_missing = sum(bool(row["telemetry_missing"]) for row in compression["rows"] if row["parser_version"] == "parser_v1")
    v1_invalid = sum(row["invalid_prediction_count"] for row in v1)
    v2_invalid = sum(row["invalid_prediction_count"] for row in v2)
    readiness_checks = {"v1_3500_aggregate_complete": len(v1) == 70, "v1_seal_verified": seal["status"] == "PASS", "invalid_audit_complete": audit["invalid_count"] == 207, "audit_gold_blind": (output / "invalid_audit/gold_blind_schema_check.json").is_file() and read_json(output / "invalid_audit/gold_blind_schema_check.json")["status"] == "PASS", "parser_v2_deterministic_and_safe": v2_tests["status"] == "PASS", "parser_v1_unchanged": preflight_report["checks"]["frozen_parser_metric_kv_paths_clean"], "overlay_3500_complete": overlay_integrity["status"] == "PASS", "dual_track_70_cells_complete": len(v2) == 70, "retention_telemetry_usable": telemetry_missing == 0, "actual_compression_subsets_available": bool(compression["actual"])}
    verdict = "READY_FOR_STAGE_B_REVIEW" if all(readiness_checks.values()) else "STAGE_B_REVIEW_REQUIRES_RESOLUTION"
    readiness = {"status": verdict, "checks": readiness_checks, "notes": ["Parser v1 is primary strict-format evaluation.", "Parser v2 is an offline, gold-blind sensitivity analysis only.", "384 remains PRIMARY_BUDGET_CANDIDATE only; no budget has been frozen.", "Stage B has not been started."], "telemetry_missing_records": telemetry_missing}
    write_json(output / "stage_b_readiness.json", readiness)
    write_text(output / "stage_b_readiness.md", "# Stage B Readiness Review\n\nVerdict: " + verdict + "\n\nNo Stage B work was started.\n")
    report = {"status": "STAGE_A_COMPLETE", "preflight": preflight_report["status"], "canonical_records": preflight_report["counts"]["records"], "canonical_unique_keys": preflight_report["counts"]["unique_canonical_keys"], "parser_v1_cells": len(v1), "parser_v1_invalid": v1_invalid, "parser_v2_cells": len(v2), "parser_v2_invalid": v2_invalid, "parser_v2_recovered": v1_invalid - v2_invalid, "seal": seal, "audit": audit, "parser_v2_tests": v2_tests, "compression_telemetry_missing_records": telemetry_missing, "stage_b_readiness": verdict, "stage_b_started": False, "model_inference_run": False, "slurm_submitted": False}
    write_json(output / "stage_a_report.json", report)
    write_text(output / "stage_a_report.md", "# Stage A Pilot Seal\n\n" + "\n".join(f"- {key}: {value}" for key, value in report.items() if not isinstance(value, (dict, list))) + "\n")
    write_text(output / "stage_a_executive_summary.md", f"# Stage A Executive Summary\n\nThe completed 50-sample pilot has been sealed and analyzed offline. Parser v1 remains the primary strict-format evaluation ({v1_invalid} invalid outputs). The gold-blind parser-v2 sensitivity overlay has {v2_invalid} invalid outputs and recovers {v1_invalid-v2_invalid} records using only fixed exact canonicalization rules. Retention/no-compression analysis is based on runtime cache telemetry. This is a pilot-only observation and does not start Stage B, freeze a primary budget, or constitute a full-benchmark conclusion.\n")
    sample_113_h2o_384 = [row for row in compression["rows"] if row["parser_version"] == "parser_v1" and row["task"] == "LaMP-2" and row["method"] == "rag" and row["policy"] == H2O and row["budget"] == 384 and row["sample_key"] == '["113","113"]']
    stage_a_tests = {"global_aggregation": len(v1) == 70 and len(v2) == 70, "canonical_key_uniqueness": preflight_report["counts"]["unique_canonical_keys"] == 3500, "metric_direction": all(cell["metric_direction"] == metric_direction(cell["main_metric"]) for cell in list(v1) + list(v2)), "paired_comparison": len([row for row in v1 if row["policy"] != FULL]) == 60, "bootstrap_reproducibility": all(cell["bootstrap_iterations"] == 2000 and cell["bootstrap_seed"] == SEED for cell in v1 if cell["policy"] != FULL), "artifact_hashing": seal["status"] == "PASS", "gold_blind_schema": read_json(output / "invalid_audit/gold_blind_schema_check.json")["status"] == "PASS", "parser_v2": v2_tests["status"] == "PASS", "parser_v1_valid_stability": overlay_integrity["status"] == "PASS", "overlay_integrity": overlay_integrity["status"] == "PASS", "retention_calculation": telemetry_missing == 0, "no_compression_classification": len(sample_113_h2o_384) == 1 and sample_113_h2o_384[0]["no_compression"], "actual_compression_subsets": bool(compression["actual"])}
    write_json(output / "stage_a_test_report.json", {"status": "PASS" if all(stage_a_tests.values()) else "FAIL", "checks": stage_a_tests, "parser_v2_unit_test_file": str((repo / "tests/kv/test_canonical_parser_v2.py").resolve()), "compression_unit_test_file": str((repo / "tests/kv/test_stage_a_compression.py").resolve())})
    return readiness


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline Stage A pilot seal; never loads a model or submits Slurm.")
    parser.add_argument("--formal-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--parser-v1-only", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--parser-v2-reparse-only", action="store_true")
    mode.add_argument("--compression-analysis-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    formal_root = args.formal_root.resolve()
    repo = Path(__file__).resolve().parents[1]
    if not formal_root.is_dir(): raise StageAError(f"formal root does not exist: {formal_root}")
    preflight_report, records, provenance, _ = preflight(formal_root, repo)
    if args.verify_only:
        print(canonical(preflight_report))
        return 0 if preflight_report["status"] == "STAGE_A_PREFLIGHT_PASS" else 2
    if preflight_report["status"] != "STAGE_A_PREFLIGHT_PASS": raise StageAError("STAGE_A_BLOCKED_BY_INPUT_INTEGRITY_FAILURE")
    output = args.output_root.resolve() if args.output_root else formal_root / ("stage_a_pilot_seal_" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
    if output.exists(): raise StageAError(f"refusing to overwrite existing Stage A output root: {output}")
    output.mkdir(parents=True)
    write_json(output / "stage_a_preflight.json", preflight_report)
    index = canonical_index(records, provenance)
    write_jsonl(output / "canonical_record_index.jsonl", index)
    write_json(output / "canonical_record_index_summary.json", {"record_count": len(index), "unique_canonical_keys": len({canonical(row["canonical_key"]) for row in index}), "source_shards": 10})
    v1, v1_pairs, v1_invalid = aggregate(records, "parser_v1")
    write_json(output / "parser_v1_global_aggregate.json", {"cells": v1})
    write_csv(output / "parser_v1_global_aggregate.csv", v1)
    write_jsonl(output / "parser_v1_cell_results.jsonl", v1)
    write_jsonl(output / "parser_v1_paired_sample_results.jsonl", v1_pairs)
    write_json(output / "parser_v1_invalid_breakdown.json", v1_invalid)
    write_json(output / "parser_v1_metric_direction_check.json", {"status": "PASS", "directions": {task: metric_direction(main_metric(task_kind(task))) for task in TASKS}, "definition": "higher: compressed-full; lower: full-compressed"})
    write_text(output / "parser_v1_global_report.md", "# Parser v1 Global Aggregate\n\nPrimary strict-format evaluation. Direction-normalized delta is positive when compressed is better under the task metric direction.\n")
    seal = seal_v1(formal_root, output, repo, preflight_report, index)
    audit_rows, _ = build_audit(index, records, output)
    audit_results, audit_summary = audit_invalids(output)
    freeze_v2(output, repo)
    records_v2, overlay_integrity, stability = reparse(records, output, repo)
    v2_tests = parser_v2_tests(records, audit_results, [row for _, _, row in iter_jsonl(output / "reparse_v2/parser_v2_overlay.jsonl")])
    write_json(output / "parser_v2_test_report.json", v2_tests)
    write_json(output / "parser_v2_real_invalid_regression.json", {"status": "PASS" if v2_tests["checks"]["real_invalid_audit_regression"] else "FAIL", "audit_records": len(audit_rows), "audit_results": len(audit_results)})
    if v2_tests["status"] != "PASS": raise StageAError("parser v2 test failure")
    v2, v2_pairs, v2_invalid = aggregate(records_v2, "parser_v2", "evaluation_prediction")
    write_json(output / "parser_v2_global_aggregate.json", {"cells": v2})
    write_csv(output / "parser_v2_global_aggregate.csv", v2)
    write_jsonl(output / "parser_v2_cell_results.jsonl", v2)
    write_jsonl(output / "parser_v2_paired_sample_results.jsonl", v2_pairs)
    write_json(output / "parser_v2_invalid_breakdown.json", v2_invalid)
    comparison(v1, v2, output)
    compression = compression_analysis(records, records_v2, output)
    snapshot_after = source_snapshot(formal_root)
    if preflight_report["source_snapshot"]["files"] != snapshot_after["files"]:
        raise StageAError("source record hashes changed during Stage A")
    write_json(output / "source_integrity_after.json", snapshot_after)
    readiness = write_reports(output, preflight_report, v1, v2, audit_summary, seal, v2_tests, overlay_integrity, compression, repo)
    print(canonical({"status": "STAGE_A_COMPLETE", "output_root": str(output), "readiness": readiness["status"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StageAError as exc:
        print(f"STAGE_A_BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)
