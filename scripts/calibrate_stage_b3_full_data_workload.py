#!/usr/bin/env python3
"""Calibrate a planning-only Stage B.3 full-data workload from Job 4967."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Iterable, Mapping


POLICIES = ("full_kv_strict_backend", "streamingllm_strict_candidate", "h2o_strict_candidate")
TASK_FAMILIES = {
    "LaMP-1": "classification",
    "LaMP-2": "classification",
    "LaMP-3": "rating_regression",
    "LaMP-5": "open_generation",
    "LaMP-7": "open_generation",
}
TARGET_SHARD_WALL_SECONDS = 12 * 3600
MIN_TARGET_SHARD_WALL_SECONDS = 6 * 3600
MAX_WORKER_IMBALANCE_RATIO = 1.25
HARD_MAX_SHARD_WALL_SECONDS = 24 * 3600


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"non-object JSONL value: {path}:{line_number}")
                rows.append(value)
    return rows


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def percentile(values: Iterable[float], value: float) -> float:
    ordered = sorted(float(item) for item in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * value
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summary(values: Iterable[float]) -> dict:
    ordered = sorted(float(item) for item in values)
    return {
        "count": len(ordered),
        "mean_seconds": statistics.fmean(ordered) if ordered else 0.0,
        "median_seconds": percentile(ordered, 0.50),
        "p75_seconds": percentile(ordered, 0.75),
        "p90_seconds": percentile(ordered, 0.90),
        "p95_seconds": percentile(ordered, 0.95),
        "max_seconds": max(ordered) if ordered else 0.0,
    }


def regime(tokens: int) -> str:
    if tokens <= 384:
        return "short_le_384"
    if tokens <= 1026:
        return "central_385_to_1026"
    if tokens <= 1370:
        return "long_1027_to_1370"
    return "tail_gt_1370"


def actual_compression(row: Mapping[str, object]) -> bool | None:
    checks = row.get("policy_checks")
    if not isinstance(checks, Mapping):
        return None
    value = checks.get("compression_triggered")
    return value if type(value) is bool else None


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    x_delta = [item - x_mean for item in xs]
    y_delta = [item - y_mean for item in ys]
    denom = (sum(item * item for item in x_delta) * sum(item * item for item in y_delta)) ** 0.5
    return None if denom == 0 else sum(a * b for a, b in zip(x_delta, y_delta)) / denom


def _group_stats(records: list[dict], keys: tuple[str, ...]) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in records:
        group = "|".join(str(row.get(key, "")) for key in keys)
        groups[group].append(float(row["policy_total_seconds"]))
    return {group: summary(values) for group, values in sorted(groups.items())}


def timing_summary(records: list[dict], slurm_elapsed_seconds: float) -> dict:
    by_policy = _group_stats(records, ("policy_name",))
    by_task = _group_stats(records, ("task",))
    by_method = _group_stats(records, ("method",))
    by_policy_task = _group_stats(records, ("policy_name", "task"))
    by_policy_method = _group_stats(records, ("policy_name", "method"))
    by_policy_task_method = _group_stats(records, ("policy_name", "task", "method"))
    by_family = defaultdict(list)
    by_policy_compression = defaultdict(list)
    by_policy_regime = defaultdict(list)
    token_runtime = defaultdict(lambda: {"tokens": [], "seconds": []})
    worker_seconds = defaultdict(float)
    worker_records = Counter()
    for row in records:
        task_family = TASK_FAMILIES.get(str(row["task"]), "open_generation")
        by_family[task_family].append(float(row["policy_total_seconds"]))
        policy = str(row["policy_name"])
        compression = actual_compression(row)
        label = "not_applicable" if policy == "full_kv_strict_backend" else {True: "actually_compressed", False: "no_compression", None: "unknown"}[compression]
        by_policy_compression[f"{policy}|{label}"].append(float(row["policy_total_seconds"]))
        prompt_regime = regime(int(row["prompt_token_count"]))
        by_policy_regime[f"{policy}|{prompt_regime}"].append(float(row["policy_total_seconds"]))
        token_runtime[policy]["tokens"].append(float(row["prompt_token_count"]))
        token_runtime[policy]["seconds"].append(float(row["policy_total_seconds"]))
        worker = int(row["worker_id"])
        worker_seconds[worker] += float(row["policy_total_seconds"])
        worker_records[worker] += 1
    max_worker_seconds = max(worker_seconds.values())
    startup_seconds = max(0.0, slurm_elapsed_seconds - max_worker_seconds)
    return {
        "record_count": len(records),
        "slurm_elapsed_seconds": slurm_elapsed_seconds,
        "by_policy": by_policy,
        "by_task": by_task,
        "by_method": by_method,
        "by_policy_task": by_policy_task,
        "by_policy_method": by_policy_method,
        "by_policy_task_method": by_policy_task_method,
        "by_generation_family": {key: summary(values) for key, values in sorted(by_family.items())},
        "by_policy_actual_compression": {key: summary(values) for key, values in sorted(by_policy_compression.items())},
        "by_policy_prompt_regime": {key: summary(values) for key, values in sorted(by_policy_regime.items())},
        "prompt_token_runtime_pearson": {key: pearson(value["tokens"], value["seconds"]) for key, value in sorted(token_runtime.items())},
        "worker": {
            "record_seconds": {str(key): value for key, value in sorted(worker_seconds.items())},
            "record_counts": {str(key): value for key, value in sorted(worker_records.items())},
            "imbalance_ratio": max_worker_seconds / min(worker_seconds.values()),
            "slurm_startup_or_unattributed_seconds": startup_seconds,
            "startup_definition": "Slurm elapsed seconds minus the larger worker's summed record policy_total_seconds",
        },
    }


def _add_group(groups: dict, key: tuple, runtime: float) -> None:
    groups.setdefault(key, []).append(runtime)


def build_prediction_groups(records: list[dict]) -> dict[str, dict[tuple, list[float]]]:
    groups: dict[str, dict[tuple, list[float]]] = {name: {} for name in (
        "policy_task_method_regime_proxy", "policy_task_method_regime", "policy_task_method",
        "policy_task_regime", "policy_task", "policy_family_regime", "policy_family", "policy",
    )}
    for row in records:
        policy = str(row["policy_name"])
        task = str(row["task"])
        method = str(row["method"])
        prompt_regime = regime(int(row["prompt_token_count"]))
        proxy = int(row["prompt_token_count"]) > 384
        runtime = float(row["policy_total_seconds"])
        family = TASK_FAMILIES.get(task, "open_generation")
        _add_group(groups["policy_task_method_regime_proxy"], (policy, task, method, prompt_regime, proxy), runtime)
        _add_group(groups["policy_task_method_regime"], (policy, task, method, prompt_regime), runtime)
        _add_group(groups["policy_task_method"], (policy, task, method), runtime)
        _add_group(groups["policy_task_regime"], (policy, task, prompt_regime), runtime)
        _add_group(groups["policy_task"], (policy, task), runtime)
        _add_group(groups["policy_family_regime"], (policy, family, prompt_regime), runtime)
        _add_group(groups["policy_family"], (policy, family), runtime)
        _add_group(groups["policy"], (policy,), runtime)
    return groups


def select_prediction(groups: dict[str, dict[tuple, list[float]]], policy: str, task: str, method: str, tokens: int) -> tuple[dict, str, int]:
    prompt_regime = regime(tokens)
    proxy = tokens > 384
    family = TASK_FAMILIES.get(task, "open_generation")
    choices = (
        ("policy_task_method_regime_proxy", (policy, task, method, prompt_regime, proxy)),
        ("policy_task_method_regime", (policy, task, method, prompt_regime)),
        ("policy_task_method", (policy, task, method)),
        ("policy_task_regime", (policy, task, prompt_regime)),
        ("policy_task", (policy, task)),
        ("policy_family_regime", (policy, family, prompt_regime)),
        ("policy_family", (policy, family)),
        ("policy", (policy,)),
    )
    for name, key in choices:
        values = groups[name].get(key)
        if values and len(values) >= 2:
            return summary(values), name, len(values)
    raise ValueError(f"no prediction group for {policy}|{task}|{method}")


def plan_shards(groups: list[dict], startup_seconds: float) -> list[dict]:
    capacity = TARGET_SHARD_WALL_SECONDS - startup_seconds
    if capacity <= 0:
        raise ValueError("startup overhead exceeds target shard duration")
    shard_count = max(1, math.ceil(sum(group["high_tail_seconds"] for group in groups) / (2.0 * capacity)))
    ordered_groups = sorted(groups, key=lambda item: (-item["high_tail_seconds"], item["logical_unit_id"]))
    while True:
        shards = [{"shard_index": index, "workers": [{"groups": [], "central_seconds": 0.0, "conservative_seconds": 0.0, "high_tail_seconds": 0.0} for _ in range(2)]} for index in range(shard_count)]
        feasible = True
        for group in ordered_groups:
            candidates = []
            for shard in shards:
                for worker_id, worker in enumerate(shard["workers"]):
                    if worker["high_tail_seconds"] + group["high_tail_seconds"] <= capacity:
                        candidates.append((worker["high_tail_seconds"], shard["shard_index"], worker_id))
            if not candidates:
                feasible = False
                break
            _, shard_index, worker_id = min(candidates)
            member = dict(group)
            member["worker_id"] = worker_id
            shards[shard_index]["workers"][worker_id]["groups"].append(member)
            for field in ("central_seconds", "conservative_seconds", "high_tail_seconds"):
                shards[shard_index]["workers"][worker_id][field] += group[field]
        if feasible:
            break
        shard_count += 1
    for shard in shards:
        _refresh_shard_estimates(shard, startup_seconds)
        for scenario in ("central", "conservative", "high_tail"):
            if shard[f"estimated_{scenario}_wall_seconds"] >= HARD_MAX_SHARD_WALL_SECONDS:
                raise ValueError(f"hard maximum exceeded by planned shard {shard['shard_index']}")
        if not MIN_TARGET_SHARD_WALL_SECONDS <= shard["estimated_high_tail_wall_seconds"] <= TARGET_SHARD_WALL_SECONDS:
            raise ValueError(f"shard outside 6-12h target band: {shard['shard_index']}")
        worker_loads = [worker["high_tail_seconds"] for worker in shard["workers"]]
        if min(worker_loads) <= 0 or max(worker_loads) / min(worker_loads) > MAX_WORKER_IMBALANCE_RATIO:
            raise ValueError(f"worker imbalance exceeds target: {shard['shard_index']}")
    return shards


def _refresh_shard_estimates(shard: dict, startup_seconds: float) -> None:
    for worker in shard["workers"]:
        for field in ("central_seconds", "conservative_seconds", "high_tail_seconds"):
            worker[field] = sum(group[field] for group in worker["groups"])
    for scenario in ("central", "conservative", "high_tail"):
        field = f"{scenario}_seconds"
        shard[f"estimated_{scenario}_wall_seconds"] = startup_seconds + max(worker[field] for worker in shard["workers"])


def markdown_timing(timing: Mapping[str, object]) -> str:
    policy = timing["by_policy"]
    lines = ["# Job 4967 Timing Summary", "", "Read-only timing extraction from completed Stage B.3 records.", "", "| Policy | Count | Mean s | Median s | P95 s | Max s |", "|---|---:|---:|---:|---:|---:|"]
    for name, stats in policy.items():
        lines.append(f"| {name} | {stats['count']} | {stats['mean_seconds']:.3f} | {stats['median_seconds']:.3f} | {stats['p95_seconds']:.3f} | {stats['max_seconds']:.3f} |")
    worker = timing["worker"]
    lines += ["", f"Slurm elapsed: {timing['slurm_elapsed_seconds']:.3f}s.", f"Worker imbalance ratio: {worker['imbalance_ratio']:.4f}.", f"Startup/unattributed overhead: {worker['slurm_startup_or_unattributed_seconds']:.3f}s.", "", "Actual compression is reported only for Job 4967 telemetry; full-universe compression is modeled as an explicitly labeled prompt-threshold proxy."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output-root", required=True)
    parser.add_argument("--full-logical-units", required=True)
    parser.add_argument("--old-estimate", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--slurm-elapsed-seconds", type=float, default=2829.0)
    args = parser.parse_args(argv)
    job_root = Path(args.job_output_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir == job_root or job_root in output_dir.parents:
        parser.error("--output-dir must be outside immutable --job-output-root")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(job_root / "records/records.jsonl")
    full_units = read_jsonl(Path(args.full_logical_units).resolve())
    old_estimate = read_json(Path(args.old_estimate).resolve())
    if len(records) != 180 or len(full_units) != 40208:
        raise ValueError(f"unexpected calibration inputs: records={len(records)}, full_units={len(full_units)}")
    if any(row.get("policy_name") not in POLICIES or type(row.get("policy_total_seconds")) not in (float, int) for row in records):
        raise ValueError("Job 4967 records lack required timing/policy data")

    timing = timing_summary(records, args.slurm_elapsed_seconds)
    prediction_groups = build_prediction_groups(records)
    planned_groups = []
    busy_by_scenario = {scenario: Counter() for scenario in ("central", "conservative", "high_tail")}
    for unit in full_units:
        logical_id = str(unit["logical_unit_id"])
        task = str(unit["task"])
        method = str(unit["method"])
        tokens = int(unit["prompt_token_count"])
        policy_predictions = {}
        for policy in POLICIES:
            stats, source, sample_count = select_prediction(prediction_groups, policy, task, method, tokens)
            central = stats["mean_seconds"]
            conservative = max(stats["p75_seconds"], central)
            high_tail = max(stats["p95_seconds"] * 1.05, conservative)
            policy_predictions[policy] = {"central_seconds": central, "conservative_seconds": conservative, "high_tail_seconds": high_tail, "source": source, "sample_count": sample_count}
            for scenario, seconds in (("central", central), ("conservative", conservative), ("high_tail", high_tail)):
                busy_by_scenario[scenario][policy] += seconds
                busy_by_scenario[scenario][f"task:{task}"] += seconds
                busy_by_scenario[scenario][f"method:{method}"] += seconds
        planned_groups.append({
            "logical_unit_id": logical_id,
            "task": task,
            "method": method,
            "generation_family": TASK_FAMILIES.get(task, "open_generation"),
            "prompt_token_count": tokens,
            "prompt_token_regime": regime(tokens),
            "expected_compression_proxy": tokens > 384,
            "policy_predictions": policy_predictions,
            "central_seconds": sum(value["central_seconds"] for value in policy_predictions.values()),
            "conservative_seconds": sum(value["conservative_seconds"] for value in policy_predictions.values()),
            "high_tail_seconds": sum(value["high_tail_seconds"] for value in policy_predictions.values()),
        })
    startup = timing["worker"]["slurm_startup_or_unattributed_seconds"]
    shards = plan_shards(planned_groups, startup)
    plan_rows = []
    for shard in shards:
        for worker in shard["workers"]:
            for group in worker["groups"]:
                row = dict(group)
                row["shard_index"] = shard["shard_index"]
                row["worker_id"] = worker["groups"][0].get("worker_id") if worker["groups"] else None
                plan_rows.append(row)
    if len(plan_rows) != len(full_units) or len({row["logical_unit_id"] for row in plan_rows}) != len(full_units):
        raise ValueError("shard plan lost or duplicated logical units")
    with (output_dir / "calibrated_shard_plan.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(plan_rows, key=lambda item: (item["shard_index"], item["worker_id"], item["logical_unit_id"])):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    scenario_totals = {}
    for scenario in ("central", "conservative", "high_tail"):
        wall_seconds = sum(shard[f"estimated_{scenario}_wall_seconds"] for shard in shards)
        scenario_totals[scenario] = {
            "busy_gpu_hours": sum(value for key, value in busy_by_scenario[scenario].items() if not key.startswith(("task:", "method:"))) / 3600.0,
            "allocated_gpu_hours": 2.0 * wall_seconds / 3600.0,
            "two_gpu_wall_hours": wall_seconds / 3600.0,
            "by_policy_busy_gpu_hours": {policy: busy_by_scenario[scenario][policy] / 3600.0 for policy in POLICIES},
            "by_task_busy_gpu_hours": {key.removeprefix("task:"): value / 3600.0 for key, value in busy_by_scenario[scenario].items() if key.startswith("task:")},
            "by_method_busy_gpu_hours": {key.removeprefix("method:"): value / 3600.0 for key, value in busy_by_scenario[scenario].items() if key.startswith("method:")},
        }
    shard_summary = {
        "schema_version": 1,
        "planning_only": True,
        "array_concurrency": 1,
        "gpus_per_slurm_task": 2,
        "independent_workers": 2,
        "logical_unit_execution_group_is_indivisible": True,
        "target_shard_wall_hours": TARGET_SHARD_WALL_SECONDS / 3600.0,
        "hard_max_shard_wall_hours": HARD_MAX_SHARD_WALL_SECONDS / 3600.0,
        "planned_shard_count": len(shards),
        "max_estimated_shard_hours": max(shard["estimated_high_tail_wall_seconds"] for shard in shards) / 3600.0,
        "p95_estimated_shard_hours": percentile([shard["estimated_high_tail_wall_seconds"] / 3600.0 for shard in shards], 0.95),
        "min_estimated_shard_hours": min(shard["estimated_high_tail_wall_seconds"] for shard in shards) / 3600.0,
        "workload_imbalance_metric": max(max(worker["high_tail_seconds"] for worker in shard["workers"]) / max(1.0, min(worker["high_tail_seconds"] for worker in shard["workers"])) for shard in shards),
        "per_shard": [{
            "shard_index": shard["shard_index"],
            "logical_unit_count": sum(len(worker["groups"]) for worker in shard["workers"]),
            "worker_logical_unit_counts": [len(worker["groups"]) for worker in shard["workers"]],
            "estimated_central_wall_hours": shard["estimated_central_wall_seconds"] / 3600.0,
            "estimated_conservative_wall_hours": shard["estimated_conservative_wall_seconds"] / 3600.0,
            "estimated_high_tail_wall_hours": shard["estimated_high_tail_wall_seconds"] / 3600.0,
        } for shard in shards],
    }
    runtime_model = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_job": "4967",
        "source_record_count": len(records),
        "full_logical_unit_count": len(full_units),
        "total_model_run_count": len(full_units) * 3,
        "method": {
            "name": "hierarchical_stratified_runtime_summary",
            "model": "policy x task x method x prompt-token-regime; deterministic fallback to lower-order strata with >=2 observed Job 4967 records",
            "compression_proxy": "For full-universe compressed policies, prompt_tokens > 384 is an expected-compression proxy only. It is not actual compression telemetry.",
            "scenarios": "central=stratum mean; conservative=max(stratum p75, mean); high_tail=max(1.05*stratum p95, conservative).",
        },
        "preflight_timing": timing,
        "scenario_totals": scenario_totals,
        "old_estimated_gpu_hours": old_estimate.get("estimated_gpu_hours"),
        "shard_plan": {key: shard_summary[key] for key in ("planned_shard_count", "max_estimated_shard_hours", "p95_estimated_shard_hours", "min_estimated_shard_hours", "workload_imbalance_metric")},
        "expected_compression_proxy_counts": {
            "logical_units_le_384": sum(int(unit["prompt_token_count"]) <= 384 for unit in full_units),
            "logical_units_gt_384": sum(int(unit["prompt_token_count"]) > 384 for unit in full_units),
            "compressed_policy_runs_using_gt_384_proxy": 2 * sum(int(unit["prompt_token_count"]) > 384 for unit in full_units),
        },
    }
    write_json(output_dir / "job4967_timing_summary.json", timing)
    (output_dir / "job4967_timing_summary.md").write_text(markdown_timing(timing), encoding="utf-8")
    write_json(output_dir / "full_data_runtime_model.json", runtime_model)
    (output_dir / "full_data_runtime_model.md").write_text(
        "# Full-Data Runtime Model\n\n"
        f"Planning-only calibrated estimate from Job 4967. Central allocated GPU-hours: {scenario_totals['central']['allocated_gpu_hours']:.3f}; conservative: {scenario_totals['conservative']['allocated_gpu_hours']:.3f}; high-tail: {scenario_totals['high_tail']['allocated_gpu_hours']:.3f}.\n\n"
        f"The plan has {len(shards)} two-GPU shards with high-tail maximum {shard_summary['max_estimated_shard_hours']:.3f} hours. No full-data job was created or submitted.\n",
        encoding="utf-8",
    )
    write_json(output_dir / "calibrated_shard_summary.json", shard_summary)
    (output_dir / "calibration_vs_old_estimate.md").write_text(
        "# Calibration vs Old Estimate\n\n"
        f"Old estimated GPU-hours: {old_estimate.get('estimated_gpu_hours')}.\n\n"
        f"New central/conservative/high-tail allocated GPU-hours: {scenario_totals['central']['allocated_gpu_hours']:.3f} / {scenario_totals['conservative']['allocated_gpu_hours']:.3f} / {scenario_totals['high_tail']['allocated_gpu_hours']:.3f}.\n\n"
        f"Old shard count: {old_estimate.get('planned_shard_count')}; calibrated shard count: {len(shards)}.\n",
        encoding="utf-8",
    )
    (output_dir / "calibration_limitations.md").write_text(
        "# Calibration Limitations\n\n"
        "Job 4967 is deterministic and stratified rather than a simple random sample. The model uses low-order stratification and deterministic fallback rather than a high-degree regression. Full-universe compression status is unknown before execution: prompt length above 384 is an expected-compression proxy, not a claim that compression will actually occur. Estimates include observed Job 4967 startup/unattributed elapsed time and two-worker packing imbalance, but cannot eliminate long-prompt or model-service variance. This planning output neither authorizes nor submits full-data work.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", "planned_shard_count": len(shards), "central_allocated_gpu_hours": scenario_totals["central"]["allocated_gpu_hours"], "high_tail_allocated_gpu_hours": scenario_totals["high_tail"]["allocated_gpu_hours"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
