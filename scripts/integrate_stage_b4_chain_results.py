#!/usr/bin/env python3
"""Stream and integrate completed Stage B.4 chain results read-only.

The chain runner and shard validators are the execution gate.  This utility
independently scans the durable records to produce an auditable, quality-aware
summary without copying or modifying the source records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage_b3.postrun_validator_v2 import (
    PAIRED_FIELDS,
    _streaming_violations,
    _h2o_telemetry_counts,
    validate_h2o_record,
)
from src.stage_b4.runtime_contract import EXPECTED_POLICIES


EXPECTED_LU = 40208
EXPECTED_RECORDS = 120624
EXPECTED_SHARDS = 57
POLICY_NAMES = tuple(EXPECTED_POLICIES)
QUALITY_STATUSES = (
    "valid_and_correct_prediction",
    "valid_but_incorrect_prediction",
    "valid_open_generation",
    "parsed_but_invalid_prediction",
)
TASK_METRICS = {
    "LaMP-1": ("accuracy", "higher_is_better"),
    "LaMP-2": ("accuracy", "higher_is_better"),
    "LaMP-3": ("mae", "lower_is_better"),
    "LaMP-5": ("rouge_l", "higher_is_better"),
    "LaMP-7": ("rouge_l", "higher_is_better"),
}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return float(values[0])
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p75": None, "p90": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "median": _percentile(values, 0.50),
        "p75": _percentile(values, 0.75),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "max": float(max(values)),
    }


class Accumulator:
    def __init__(self) -> None:
        self.count = 0
        self.runtime: list[float] = []
        self.prompt_tokens: list[float] = []
        self.generated_tokens: list[float] = []
        self.peak_cuda_allocated_mb: list[float] = []
        self.peak_cuda_reserved_mb: list[float] = []
        self.metric_values: list[float] = []
        self.quality = Counter()
        self.compression = Counter()
        self.invalid = 0
        self.parser_errors = 0
        self.fallback = 0

    def add(self, row: Mapping[str, Any]) -> None:
        self.count += 1
        runtime = _num(row.get("policy_total_seconds"))
        if runtime is None:
            stats = row.get("runtime_stats")
            runtime = _num(stats.get("latency_seconds")) if isinstance(stats, Mapping) else None
        if runtime is not None:
            self.runtime.append(runtime)
        for field, dest in (("prompt_token_count", self.prompt_tokens), ("generated_token_count", self.generated_tokens)):
            value = _num(row.get(field))
            if value is not None:
                dest.append(value)
        stats = row.get("runtime_stats")
        if isinstance(stats, Mapping):
            for field, dest in (
                ("peak_cuda_allocated_mb", self.peak_cuda_allocated_mb),
                ("peak_cuda_reserved_mb", self.peak_cuda_reserved_mb),
            ):
                value = _num(stats.get(field))
                if value is not None:
                    dest.append(value)
        metric = _num(row.get("metric_contribution"))
        if metric is not None:
            self.metric_values.append(metric)
        status = str(row.get("prediction_validity_status", "missing"))
        self.quality[status] += 1
        if status == "parsed_but_invalid_prediction":
            self.invalid += 1
        if row.get("parser_execution_status") != "PASS":
            self.parser_errors += 1
        if bool(row.get("fallback")):
            self.fallback += 1
        checks = row.get("policy_checks")
        compression = checks.get("compression_triggered") if isinstance(checks, Mapping) else None
        self.compression["actually_compressed" if compression is True else "no_compression" if compression is False else "unknown"] += 1

    def render(self) -> dict[str, Any]:
        metric = {
            "count": len(self.metric_values),
            "mean": float(statistics.fmean(self.metric_values)) if self.metric_values else None,
            "sum": float(sum(self.metric_values)) if self.metric_values else None,
        }
        return {
            "count": self.count,
            "runtime_seconds": _stats(self.runtime),
            "prompt_tokens": _stats(self.prompt_tokens),
            "generated_tokens": _stats(self.generated_tokens),
            "peak_cuda_allocated_mb": _stats(self.peak_cuda_allocated_mb),
            "peak_cuda_reserved_mb": _stats(self.peak_cuda_reserved_mb),
            "metric_contribution": metric,
            "quality": dict(self.quality),
            "actually_compressed": int(self.compression["actually_compressed"]),
            "no_compression": int(self.compression["no_compression"]),
            "unknown_compression": int(self.compression["unknown"]),
            "parsed_but_invalid_prediction_count": self.invalid,
            "parser_execution_error_count": self.parser_errors,
            "fallback_count": self.fallback,
        }


def _key_text(parts: Iterable[Any]) -> str:
    return "|".join(str(part) for part in parts)


def _paired_value(row: Mapping[str, Any], field: str) -> Any:
    aliases = {
        "prompt_text_sha256": "prompt_sha256",
        "generation_config_sha256": "generation_config_hash",
    }
    return row.get(aliases.get(field, field)) if field not in ("prompt_text_sha256", "generation_config_sha256") else (row.get(field) or row.get(aliases[field]))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_pairwise(rows: list[dict[str, Any]], pairwise: dict[str, Any]) -> None:
    if len(rows) != 3:
        return
    by_policy = {str(row.get("policy_name")): row for row in rows}
    if set(by_policy) != set(POLICY_NAMES):
        return
    pairwise["logical_unit_count"] += 1
    for policy in POLICY_NAMES:
        row = by_policy[policy]
        pairwise["quality_by_policy"][policy][str(row.get("prediction_validity_status", "missing"))] += 1
        if policy != POLICY_NAMES[0]:
            pairwise["strict_full_token_exact_match"][policy][str(row.get("strict_full_generated_token_exact_match"))] += 1
    for policy in POLICY_NAMES[1:]:
        compressed = _num((by_policy[policy].get("policy_checks") or {}).get("compression_triggered"))
        pairwise["compression_by_policy"][policy][str((by_policy[policy].get("policy_checks") or {}).get("compression_triggered"))] += 1
        strict_runtime = _num(by_policy[POLICY_NAMES[0]].get("policy_total_seconds"))
        policy_runtime = _num(by_policy[policy].get("policy_total_seconds"))
        if strict_runtime is not None and policy_runtime is not None and strict_runtime > 0:
            pairwise["runtime_ratio"][policy].append(policy_runtime / strict_runtime)
        strict_metric = _num(by_policy[POLICY_NAMES[0]].get("metric_contribution"))
        policy_metric = _num(by_policy[policy].get("metric_contribution"))
        if strict_metric is not None and policy_metric is not None:
            pairwise["metric_delta"][policy].append(policy_metric - strict_metric)
        pairwise["quality_transitions"][policy][_key_text((
            by_policy[POLICY_NAMES[0]].get("prediction_validity_status"),
            by_policy[policy].get("prediction_validity_status"),
        ))] += 1


def _check_group(rows: list[dict[str, Any]], paired: Counter, strict_missing: list[str], strict_duplicate: list[str], worker_cross: list[str], pairwise: dict[str, Any]) -> None:
    if not rows:
        return
    _update_pairwise(rows, pairwise)
    logical_id = str(rows[0].get("logical_unit_id", ""))
    if len(rows) != 3:
        paired["condition_group_size"] += 1
        return
    strict = [row for row in rows if row.get("policy_name") == POLICY_NAMES[0]]
    if not strict:
        strict_missing.append(logical_id)
    elif len(strict) > 1:
        strict_duplicate.append(logical_id)
    if len({row.get("worker_id") for row in rows}) != 1:
        worker_cross.append(logical_id)
    for field in PAIRED_FIELDS:
        values = {json.dumps(_paired_value(row, field), sort_keys=True, default=str) for row in rows}
        if len(values) != 1:
            paired[field] += 1
    if len(strict) == 1:
        strict_key = str(strict[0].get("execution_key"))
        if any(row.get("strict_full_reference_key") != strict_key for row in rows):
            paired["strict_full_reference_key"] += 1


def integrate(full_root: Path, chain_root: Path) -> dict[str, Any]:
    full_root = full_root.resolve()
    chain_root = chain_root.resolve()
    output_dir = chain_root / "reports" / "full_data_integration"
    output_dir.mkdir(parents=True, exist_ok=True)

    by_policy: dict[str, Accumulator] = defaultdict(Accumulator)
    by_task: dict[str, Accumulator] = defaultdict(Accumulator)
    by_method: dict[str, Accumulator] = defaultdict(Accumulator)
    by_task_method: dict[str, Accumulator] = defaultdict(Accumulator)
    by_policy_task: dict[str, Accumulator] = defaultdict(Accumulator)
    by_policy_method: dict[str, Accumulator] = defaultdict(Accumulator)
    by_policy_task_method: dict[str, Accumulator] = defaultdict(Accumulator)
    by_worker: dict[str, Accumulator] = defaultdict(Accumulator)
    by_compression: dict[str, Accumulator] = defaultdict(Accumulator)
    by_prompt_regime: dict[str, Accumulator] = defaultdict(Accumulator)
    execution_keys: set[str] = set()
    logical_units: set[str] = set()
    policy_counts = Counter()
    task_counts = Counter()
    method_counts = Counter()
    duplicate_execution_keys = 0
    unknown_execution_keys = 0
    missing_execution_keys = 0
    completed_failure_count = 0
    paired_mismatches = Counter()
    strict_missing: list[str] = []
    strict_duplicate: list[str] = []
    worker_cross: list[str] = []
    streaming_failures = Counter()
    h2o_failures = Counter()
    h2o_telemetry = Counter()
    pairwise: dict[str, Any] = {
        "logical_unit_count": 0,
        "quality_by_policy": {policy: Counter() for policy in POLICY_NAMES},
        "strict_full_token_exact_match": {policy: Counter() for policy in POLICY_NAMES[1:]},
        "compression_by_policy": {policy: Counter() for policy in POLICY_NAMES[1:]},
        "runtime_ratio": {policy: [] for policy in POLICY_NAMES[1:]},
        "metric_delta": {policy: [] for policy in POLICY_NAMES[1:]},
        "quality_transitions": {policy: Counter() for policy in POLICY_NAMES[1:]},
    }
    shard_rows: list[dict[str, Any]] = []
    records_file_hashes: list[dict[str, Any]] = []
    total_expected = 0
    total_records = 0

    for shard_id in range(EXPECTED_SHARDS):
        shard_root = full_root / "shards" / f"shard_{shard_id:03d}"
        manifest_path = shard_root / "runtime_contract" / "runtime_condition_manifest.jsonl"
        record_path = shard_root / "records" / "records.jsonl"
        expected: dict[str, dict[str, Any]] = {}
        with manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    expected[str(row.get("execution_key", ""))] = row
        total_expected += len(expected)
        shard_count = 0
        shard_unknown = 0
        shard_duplicates = 0
        shard_missing = 0
        shard_digest = hashlib.sha256()
        previous_logical = None
        current_group: list[dict[str, Any]] = []
        closed_logical: set[str] = set()
        with record_path.open("rb") as handle:
            for raw in handle:
                if not raw.endswith(b"\n"):
                    raise RuntimeError(f"incomplete JSONL tail: {record_path}")
                shard_digest.update(raw)
                row = json.loads(raw.decode("utf-8"))
                shard_count += 1
                total_records += 1
                execution_key = str(row.get("execution_key", ""))
                if execution_key in execution_keys:
                    duplicate_execution_keys += 1
                    shard_duplicates += 1
                execution_keys.add(execution_key)
                condition = expected.get(execution_key)
                if condition is None:
                    unknown_execution_keys += 1
                    shard_unknown += 1
                else:
                    for field in PAIRED_FIELDS:
                        if _paired_value(row, field) != _paired_value(condition, field):
                            paired_mismatches[field] += 1
                logical_id = str(row.get("logical_unit_id", ""))
                logical_units.add(logical_id)
                if previous_logical is not None and logical_id != previous_logical:
                    _check_group(current_group, paired_mismatches, strict_missing, strict_duplicate, worker_cross, pairwise)
                    closed_logical.add(previous_logical)
                    current_group = []
                if logical_id in closed_logical:
                    paired_mismatches["noncontiguous_logical_unit"] += 1
                current_group.append(row)
                previous_logical = logical_id
                policy = str(row.get("policy_name", ""))
                task = str(row.get("task", ""))
                method = str(row.get("method", ""))
                policy_counts[policy] += 1
                task_counts[task] += 1
                method_counts[method] += 1
                for accumulator in (
                    by_policy[policy], by_task[task], by_method[method],
                    by_task_method[_key_text((task, method))],
                    by_policy_task[_key_text((policy, task))],
                    by_policy_method[_key_text((policy, method))],
                    by_policy_task_method[_key_text((policy, task, method))],
                    by_worker[str(row.get("worker_id", "unknown"))],
                ):
                    accumulator.add(row)
                checks = row.get("policy_checks")
                compression = checks.get("compression_triggered") if isinstance(checks, Mapping) else None
                compression_group = "actual_compression" if compression is True else "no_compression" if compression is False else "unknown_compression"
                by_compression[_key_text((policy, compression_group))].add(row)
                prompt_tokens = _num(row.get("prompt_token_count"))
                regime = "prompt_tokens_le_384" if prompt_tokens is not None and prompt_tokens <= 384 else "prompt_tokens_gt_384" if prompt_tokens is not None else "prompt_tokens_unknown"
                by_prompt_regime[regime].add(row)
                if row.get("completion_status") != "completed_success" or row.get("parser_execution_status") != "PASS" or bool(row.get("fallback")):
                    completed_failure_count += 1
                if policy == "streamingllm_strict_candidate":
                    streaming_failures.update(_streaming_violations(row))
                elif policy == "h2o_strict_candidate":
                    h2o_failures.update(validate_h2o_record(row))
                    telemetry = _h2o_telemetry_counts([row])
                    h2o_telemetry.update(telemetry)
        _check_group(current_group, paired_mismatches, strict_missing, strict_duplicate, worker_cross, pairwise)
        shard_missing = len(set(expected) - {key for key in execution_keys if key in expected})
        progress_path = shard_root / "progress" / "global_progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
        heartbeats = []
        for worker_id in (0, 1):
            heartbeat_path = shard_root / "heartbeat" / f"worker_{worker_id}.json"
            heartbeats.append(json.loads(heartbeat_path.read_text()) if heartbeat_path.is_file() else {})
        shard_rows.append({
            "shard_id": shard_id,
            "expected_record_count": len(expected),
            "actual_record_count": shard_count,
            "missing_record_count": shard_missing,
            "unknown_record_count": shard_unknown,
            "duplicate_record_count": shard_duplicates,
            "records_sha256": shard_digest.hexdigest(),
            "progress_status": progress.get("status"),
            "active_workers": progress.get("active_workers"),
            "failure_count": progress.get("failure_count", 0),
            "elapsed_seconds": progress.get("elapsed_seconds"),
            "heartbeat_statuses": [row.get("status") for row in heartbeats],
        })
        records_file_hashes.append({"path": str(record_path), "sha256": shard_digest.hexdigest(), "size": record_path.stat().st_size})

    # Per-worker runtime files carry the durable ownership and device binding.
    worker_runtime = []
    for path in sorted(full_root.glob("shards/shard_*/workers/worker_*/worker_runtime.json")):
        worker_runtime.append(json.loads(path.read_text()))

    chain_complete_path = chain_root / "control" / "CHAIN_COMPLETE.json"
    chain_complete = json.loads(chain_complete_path.read_text()) if chain_complete_path.is_file() else {}
    chain_state_path = chain_root / "control" / "chain_state.json"
    chain_state = json.loads(chain_state_path.read_text()) if chain_state_path.is_file() else {}
    chain_audit_path = chain_root / "reports" / "chain_audit.json"
    chain_audit = json.loads(chain_audit_path.read_text()) if chain_audit_path.is_file() else {}
    stop_path = full_root / "control" / "GLOBAL_STOP.json"
    stop_sentinel = json.loads(stop_path.read_text()) if stop_path.is_file() else None

    def render_groups(groups: Mapping[str, Accumulator]) -> dict[str, Any]:
        return {key: value.render() for key, value in sorted(groups.items())}

    pairwise_rendered = {
        "logical_unit_count": pairwise["logical_unit_count"],
        "quality_by_policy": {policy: dict(counter) for policy, counter in pairwise["quality_by_policy"].items()},
        "strict_full_token_exact_match": {policy: dict(counter) for policy, counter in pairwise["strict_full_token_exact_match"].items()},
        "compression_by_policy": {policy: dict(counter) for policy, counter in pairwise["compression_by_policy"].items()},
        "runtime_ratio_to_strict_full": {policy: _stats(values) for policy, values in pairwise["runtime_ratio"].items()},
        "metric_delta_vs_strict_full": {policy: _stats(values) for policy, values in pairwise["metric_delta"].items()},
        "quality_transition_strict_full_to_policy": {policy: dict(counter) for policy, counter in pairwise["quality_transitions"].items()},
        "interpretation": "Metric deltas are computed only where both sibling metric_contribution values are numeric; metrics remain task-specific.",
    }
    actual_wall_hours = sum(float(row.get("elapsed_seconds") or 0.0) for row in shard_rows) / 3600.0
    busy_gpu_hours = sum(sum(acc.runtime) for acc in by_policy.values()) / 3600.0
    actual_shard_hours = [float(row.get("elapsed_seconds") or 0.0) / 3600.0 for row in shard_rows]
    resource_actuals = {
        "active_shard_wall_hours_sum": actual_wall_hours,
        "allocated_gpu_hours": actual_wall_hours * 2.0,
        "record_busy_gpu_hours": busy_gpu_hours,
        "record_busy_to_allocated_gpu_utilization": busy_gpu_hours / (actual_wall_hours * 2.0),
        "shard_wall_hours": _stats(actual_shard_hours),
        "by_policy_busy_gpu_hours": {policy: sum(acc.runtime) / 3600.0 for policy, acc in sorted(by_policy.items())},
        "note": "Active wall time sums durable per-shard elapsed_seconds. Calendar gaps between chain jobs are excluded.",
    }
    task_metric_summary = {}
    for task, (metric, direction) in TASK_METRICS.items():
        strict = by_policy_task[_key_text((POLICY_NAMES[0], task))].render()
        strict_mean = strict["metric_contribution"]["mean"]
        policies = {}
        for policy in POLICY_NAMES:
            rendered = by_policy_task[_key_text((policy, task))].render()
            mean = rendered["metric_contribution"]["mean"]
            raw_delta = mean - strict_mean if mean is not None and strict_mean is not None else None
            direction_adjusted = (-raw_delta if direction == "lower_is_better" else raw_delta) if raw_delta is not None else None
            policies[policy] = {
                "record_count": rendered["count"],
                "metric_count": rendered["metric_contribution"]["count"],
                "metric_mean": mean,
                "raw_delta_vs_strict_full": raw_delta,
                "direction_adjusted_improvement_vs_strict_full": direction_adjusted,
                "parsed_but_invalid_prediction_count": rendered["parsed_but_invalid_prediction_count"],
                "full_metric_coverage": rendered["metric_contribution"]["count"] == rendered["count"],
            }
        task_metric_summary[task] = {"metric": metric, "direction": direction, "policies": policies}

    checks = {
        "chain_complete": chain_complete.get("status") == "CHAIN_COMPLETE" and chain_complete.get("final_index") == 56,
        "chain_state_complete": chain_state.get("current_status") == "CHAIN_COMPLETE" and len(chain_state.get("completed_shard_indices", [])) == EXPECTED_SHARDS,
        "chain_audit_pass": chain_audit.get("status") == "PASS",
        "record_count": total_records == EXPECTED_RECORDS,
        "expected_manifest_count": total_expected == EXPECTED_RECORDS,
        "policy_counts": all(policy_counts.get(policy, 0) == EXPECTED_LU for policy in POLICY_NAMES) and len(policy_counts) == len(POLICY_NAMES),
        "logical_unit_count": len(logical_units) == EXPECTED_LU,
        "execution_key_uniqueness": duplicate_execution_keys == 0 and unknown_execution_keys == 0,
        "missing_records": all(row["missing_record_count"] == 0 for row in shard_rows),
        "record_completion": completed_failure_count == 0,
        "paired_alignment": not paired_mismatches,
        "strict_full_reference": not strict_missing and not strict_duplicate,
        "worker_partition": not worker_cross,
        "streamingllm_invariants": not streaming_failures,
        "h2o_invariants": not h2o_failures,
        "durability": all(row["progress_status"] == "COMPLETED" and row["active_workers"] == 0 and row["failure_count"] == 0 and row["heartbeat_statuses"] == ["COMPLETED", "COMPLETED"] for row in shard_rows),
        "global_stop_absent": stop_sentinel is None,
    }
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "full_data_root": str(full_root),
        "chain_root": str(chain_root),
        "chain_completion": chain_complete,
        "chain_state": chain_state,
        "chain_audit": chain_audit,
        "global_stop": stop_sentinel,
        "checks": {name: "PASS" if passed else "FAIL" for name, passed in checks.items()},
        "status": "PASS" if all(checks.values()) else "FAIL",
        "expected_logical_units": EXPECTED_LU,
        "actual_logical_units": len(logical_units),
        "expected_total_records": EXPECTED_RECORDS,
        "actual_total_records": total_records,
        "expected_manifest_records": total_expected,
        "policy_counts": dict(policy_counts),
        "task_counts": dict(task_counts),
        "method_counts": dict(method_counts),
        "duplicate_execution_key_count": duplicate_execution_keys,
        "unknown_execution_key_count": unknown_execution_keys,
        "missing_record_count": sum(row["missing_record_count"] for row in shard_rows),
        "completed_or_infrastructure_failure_count": completed_failure_count,
        "parser_execution_error_count": sum(acc.parser_errors for acc in by_policy.values()),
        "fallback_count": sum(acc.fallback for acc in by_policy.values()),
        "parsed_but_invalid_prediction_count": sum(acc.invalid for acc in by_policy.values()),
        "paired_input_mismatches": dict(paired_mismatches),
        "strict_full_missing_logical_units": strict_missing,
        "strict_full_duplicate_logical_units": strict_duplicate,
        "cross_worker_logical_units": worker_cross,
        "streamingllm_invariant_failures": dict(streaming_failures),
        "h2o_invariant_failures": dict(h2o_failures),
        "h2o_telemetry": dict(h2o_telemetry),
        "resource_actuals": resource_actuals,
        "task_metric_summary": task_metric_summary,
        "by_policy": render_groups(by_policy),
        "by_task": render_groups(by_task),
        "by_method": render_groups(by_method),
        "by_task_method": render_groups(by_task_method),
        "by_policy_task": render_groups(by_policy_task),
        "by_policy_method": render_groups(by_policy_method),
        "by_policy_task_method": render_groups(by_policy_task_method),
        "by_worker": render_groups(by_worker),
        "by_policy_compression": render_groups(by_compression),
        "by_prompt_token_regime": render_groups(by_prompt_regime),
        "pairwise_comparison": pairwise_rendered,
        "shards": shard_rows,
        "worker_runtime_bindings": worker_runtime,
        "records_file_hashes": records_file_hashes,
    }
    json_path = output_dir / "full_data_integration_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "full_data_record_hashes.json").write_text(json.dumps(records_file_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "full_data_shard_summary.json").write_text(json.dumps(shard_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "full_data_quality_by_policy_task_method.json").write_text(json.dumps(render_groups(by_policy_task_method), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "full_data_pairwise_comparison.json").write_text(json.dumps(pairwise_rendered, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Stage B.4 Full-Data Chain Integration",
        "",
        f"Status: **{summary['status']}**",
        f"Generated: `{summary['generated_at_utc']}`",
        "",
        "## Execution and integrity",
        "",
        f"- Chain: `{chain_complete.get('status')}`, final index `{chain_complete.get('final_index')}`, final Job `{chain_complete.get('final_job_id')}`.",
        f"- Records: `{total_records}` / `{EXPECTED_RECORDS}`; logical units: `{len(logical_units)}` / `{EXPECTED_LU}`.",
        f"- Policy counts: `{dict(policy_counts)}`.",
        f"- Missing records: `{sum(row['missing_record_count'] for row in shard_rows)}`; duplicate execution keys: `{duplicate_execution_keys}`; unknown keys: `{unknown_execution_keys}`.",
        f"- Parser execution errors: `{summary['parser_execution_error_count']}`; fallback: `{summary['fallback_count']}`; infrastructure/completion failures: `{completed_failure_count}`.",
        f"- Parsed-but-invalid predictions: `{summary['parsed_but_invalid_prediction_count']}` (quality counter only; not an infrastructure failure).",
        f"- Paired-field mismatches: `{dict(paired_mismatches)}`; cross-worker logical units: `{len(worker_cross)}`.",
        f"- StreamingLLM invariant failures: `{dict(streaming_failures)}`; H2O invariant failures: `{dict(h2o_failures)}`.",
        f"- H2O telemetry: `{dict(h2o_telemetry)}`.",
        "",
        "## Runtime overview",
        "",
    ]
    for policy, acc in sorted(by_policy.items()):
        stats = acc.render()
        runtime = stats["runtime_seconds"]
        lines.append(f"- `{policy}`: n={stats['count']}, mean={runtime['mean']:.3f}s, median={runtime['median']:.3f}s, p95={runtime['p95']:.3f}s, max={runtime['max']:.3f}s, invalid={stats['parsed_but_invalid_prediction_count']}, actual_compression={stats['actually_compressed']}, no_compression={stats['no_compression']}.")
    lines += [
        "",
        f"Active shard wall-hours sum to `{actual_wall_hours:.3f}`; allocated GPU-hours are `{actual_wall_hours * 2.0:.3f}` and per-record busy GPU-hours are `{busy_gpu_hours:.3f}` (busy/allocated `{resource_actuals['record_busy_to_allocated_gpu_utilization']:.2%}`). Actual shard wall time: median `{resource_actuals['shard_wall_hours']['median']:.3f}h`, p95 `{resource_actuals['shard_wall_hours']['p95']:.3f}h`, max `{resource_actuals['shard_wall_hours']['max']:.3f}h`.",
        "",
        "## Task metrics",
        "",
        "| Task | Metric | Strict full | StreamingLLM-384 | H2O-384 | Invalid (strict/stream/H2O) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for task in TASK_METRICS:
        item = task_metric_summary[task]
        policies = item["policies"]
        strict = policies[POLICY_NAMES[0]]
        streaming = policies[POLICY_NAMES[1]]
        h2o = policies[POLICY_NAMES[2]]
        lines.append(
            f"| {task} | {item['metric']} ({item['direction']}) | {strict['metric_mean']:.6f} | "
            f"{streaming['metric_mean']:.6f} | {h2o['metric_mean']:.6f} | "
            f"{strict['parsed_but_invalid_prediction_count']}/{streaming['parsed_but_invalid_prediction_count']}/{h2o['parsed_but_invalid_prediction_count']} |"
        )
    lines += [
        "",
        "## Quality interpretation",
        "",
        "Metric contributions remain task-specific (`accuracy`, `mae`, and `rouge_l`) and are reported in JSON by policy/task/method. Parsed-but-invalid predictions are retained as quality outcomes; no prediction, gold reference, parser, or metric was rewritten.",
        "",
        "## Source immutability",
        "",
        "The integration pass only read the full-data root and wrote reports under the chain correction root. The per-shard record SHA-256 manifest is stored in `full_data_record_hashes.json`.",
        "",
    ]
    (output_dir / "full_data_integration_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-root", required=True, type=Path)
    parser.add_argument("--chain-root", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = integrate(args.full_data_root, args.chain_root)
    print(json.dumps({"status": summary["status"], "report": str(args.chain_root.resolve() / "reports/full_data_integration/full_data_integration_summary.json"), "actual_total_records": summary["actual_total_records"], "actual_logical_units": summary["actual_logical_units"]}, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
