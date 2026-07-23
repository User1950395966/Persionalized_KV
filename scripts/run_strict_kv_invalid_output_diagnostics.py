"""Run bounded model diagnostics for Stage C invalid outputs.

All prompts and sample identities come from immutable Stage C records. Oracle
and phase modes are diagnostic-only and are never registered as KV baselines.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from scripts.run_strict_kv_lamp_10sample import (
    _first_divergence,
    _load_strict_model,
    _metric_contribution,
    _parse_prediction_for_record,
    _prediction_validity_status,
)
from src.data.lamp_loader import task_type
from src.kv.diagnostics.invalid_outputs import (
    COMPRESSED_POLICIES,
    FULL_POLICY,
    INVALID_STATUSES,
    pair_records,
    read_jsonl,
    validate_manifest_hash,
)
from src.kv.diagnostics.regions import (
    KEY_REGION_NAMES,
    build_prompt_region_map,
    protected_token_indices,
    reconstruct_h2o_event_trajectory,
    region_retention,
)
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.utils.io import read_json, read_yaml
from src.utils.seed import set_seed


ORACLE_NAMES = {
    STREAMINGLLM_STRICT_CANDIDATE: "streamingllm_instruction_oracle",
    H2O_STRICT_CANDIDATE: "h2o_instruction_oracle",
}
EXPERIMENTS_PER_CONTEXT = 15


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compact_streaming_events(position_trace: Sequence[Mapping[str, object]]) -> List[dict]:
    events = []
    prior = set()
    for row in position_trace:
        logical_position = int(row["logical_position"])
        retained = set(map(int, row.get("retained_positions") or []))
        available = set(prior)
        available.add(logical_position)
        removed = sorted(available - retained)
        if removed:
            events.append({
                "logical_position": logical_position,
                "evicted_positions": removed,
            })
        prior = retained
    return events


def _streaming_generation_start(region_map, position_trace: Sequence[Mapping[str, object]]) -> dict:
    target = len(region_map.prompt_token_ids) - 1
    row = next((item for item in position_trace if int(item["logical_position"]) == target), None)
    if row is None or row.get("retained_positions") is None:
        raise RuntimeError("Streaming diagnostic trace lacks generation-start retained positions")
    return region_retention(region_map, row["retained_positions"])


def _h2o_generation_start(region_map, result) -> Tuple[dict, dict]:
    snapshot = result.cache_snapshot
    trajectory = reconstruct_h2o_event_trajectory(
        region_map,
        snapshot.get("h2o_retention_events") or [],
        snapshot["logical_positions"],
        int(snapshot["tokens_seen"]),
    )
    generation = trajectory.get("generation_start_retention")
    if generation is None:
        raise RuntimeError("H2O event log lacks generation-start reconstruction")
    return generation["region_retention"], trajectory


def _all_key_regions_retained(generation_start: Mapping[str, Mapping[str, object]], h2o: bool) -> bool:
    relevant = [name for name in KEY_REGION_NAMES if name in generation_start]
    if h2o:
        return all(generation_start[name].get("fully_retained_layout_rate") == 1.0 for name in relevant)
    return all(bool(generation_start[name].get("fully_retained")) for name in relevant)


def _oracle_protected_retained(result, protected: Sequence[int]) -> bool:
    protected_set = set(map(int, protected))
    return all(
        protected_set.issubset(set(map(int, head_positions)))
        for layer in result.cache_snapshot["logical_positions"]
        for head_positions in layer
    )


def _compact_trace(output_dir: Path, run_key: str, result, region_trajectory: dict) -> str:
    token = hashlib.sha256(run_key.encode("utf-8")).hexdigest()[:16]
    path = output_dir / "diagnostic_traces" / f"{token}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = result.cache_snapshot
    if snapshot["policy"] == STREAMINGLLM_STRICT_CANDIDATE:
        retention_events = _compact_streaming_events(snapshot["position_trace"])
    else:
        retention_events = snapshot.get("h2o_retention_events") or []
    payload = {
        "run_key": run_key,
        "policy": result.policy,
        "base_policy": snapshot["policy"],
        "prompt_token_ids": result.prompt_token_ids,
        "generated_token_ids": result.generated_token_ids,
        "generation_steps": result.generation_steps,
        "retention_event_log": retention_events,
        "event_log_semantics": "append logical_position, then remove listed original logical positions",
        "final_retained_positions": snapshot["logical_positions"],
        "tokens_seen": snapshot["tokens_seen"],
        "region_trajectory": region_trajectory,
        "diagnostic": snapshot.get("diagnostic"),
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    return str(path.resolve())


def _result_record(
    *,
    output_dir: Path,
    context: Mapping[str, object],
    result,
    strict_full_result,
    experiment: str,
    base_policy: str,
    budget: Optional[int],
    diagnostic_mode: Optional[str],
    manifest_hash: str,
    region_map,
    protected: Sequence[int],
) -> dict:
    kind = task_type(str(context["task"]))
    labels = list(context.get("candidate_labels") or [])
    parsed, parse_status, parser_error = _parse_prediction_for_record(
        str(context["task"]), kind, result.decoded_text, labels
    )
    validity = _prediction_validity_status(
        str(context["task"]), kind, parsed, parse_status, str(context["gold"])
    )
    if base_policy == STREAMINGLLM_STRICT_CANDIDATE:
        generation_start = _streaming_generation_start(region_map, result.cache_snapshot["position_trace"])
        trajectory = {
            "generation_start_retention": generation_start,
            "first_region_loss_step": {},
        }
        h2o = False
    elif base_policy == H2O_STRICT_CANDIDATE:
        generation_start, trajectory = _h2o_generation_start(region_map, result)
        h2o = True
    else:
        generation_start = {
            name: {
                "retention_ratio": 1.0,
                "fully_retained": True,
            }
            for name in region_map.grouped_tokens()
        }
        trajectory = {"generation_start_retention": generation_start}
        h2o = False
    run_key = "|".join([
        experiment,
        str(context["task"]),
        str(context["prompt_method"]),
        str(context["sample_key"]),
        str(result.policy),
        str(budget),
        str(diagnostic_mode),
    ])
    trace_path = _compact_trace(output_dir, run_key, result, trajectory)
    snapshot = result.cache_snapshot
    lengths = [int(row["physical_length_after"]) for row in snapshot["position_trace"]]
    oracle = diagnostic_mode == "instruction_oracle"
    strict_ids = strict_full_result.generated_token_ids
    divergence = None if base_policy == FULL_KV_STRICT_BACKEND else _first_divergence(
        strict_ids, result.generated_token_ids
    )
    return {
        "run_key": run_key,
        "experiment": experiment,
        "task": context["task"],
        "prompt_method": context["prompt_method"],
        "sample_id": context["sample_id"],
        "sample_key": context["sample_key"],
        "original_index": context["original_index"],
        "policy": result.policy,
        "base_policy": base_policy,
        "diagnostic_mode": diagnostic_mode,
        "diagnostic_only": diagnostic_mode is not None,
        "kv_budget": budget,
        "manifest_hash": manifest_hash,
        "prompt_token_count": len(result.prompt_token_ids),
        "prompt_token_ids_sha256": _canonical_hash(result.prompt_token_ids),
        "raw_generated_text": result.decoded_text,
        "generated_token_ids": result.generated_token_ids,
        "parsed_prediction": parsed,
        "parse_status": parse_status,
        "parser_error": parser_error,
        "prediction_validity_status": validity,
        "metric_contribution": _metric_contribution(
            str(context["task"]), result.decoded_text, str(context["gold"])
        ),
        "gold": context["gold"],
        "allowed_labels": context.get("allowed_labels"),
        "first_divergence_step": divergence,
        "token_exact_to_strict_full": divergence is None,
        "initial_cache_length": 0,
        "final_cache_length": snapshot["retained_length"],
        "peak_cache_length": max(lengths) if lengths else 0,
        "eviction_count": snapshot["eviction_count"],
        "eviction_step_count": snapshot["eviction_step_count"],
        "no_compression": base_policy == FULL_KV_STRICT_BACKEND or (
            diagnostic_mode is None and budget is not None and len(result.prompt_token_ids) <= budget
        ),
        "generation_start_region_retention": generation_start,
        "all_key_regions_retained_at_generation_start": _all_key_regions_retained(
            generation_start, h2o
        ),
        "protected_token_count": len(protected),
        "oracle_protected_regions_retained": (
            _oracle_protected_retained(result, protected) if oracle else None
        ),
        "effective_cache_limit": (snapshot.get("diagnostic") or {}).get("effective_cache_limit"),
        "fallback": False,
        "zero_score_fallback": False,
        "shared_index_fallback": False,
        "elapsed_seconds": result.runtime_stats.get("latency_seconds"),
        "peak_cuda_allocated_mb": result.runtime_stats.get("peak_cuda_allocated_mb"),
        "peak_cuda_reserved_mb": result.runtime_stats.get("peak_cuda_reserved_mb"),
        "trace_path": trace_path,
    }


def _context_records(cfg: dict, manifest: dict) -> Tuple[List[dict], Dict[Tuple[str, str, str], Dict[str, dict]]]:
    stage_c = Path(cfg["stage_c_root"]).resolve()
    records = read_jsonl(str(stage_c / "per_sample_index.jsonl"))
    paired = pair_records(records)
    contexts = []
    for index, selected in enumerate(manifest["contexts"]):
        key = (selected["task"], selected["prompt_method"], selected["sample_key"])
        if key not in paired or FULL_POLICY not in paired[key]:
            raise RuntimeError(f"diagnostic manifest context is absent from Stage C: {key}")
        row = dict(paired[key][FULL_POLICY])
        row["diagnostic_manifest_index"] = index
        contexts.append(row)
    return contexts, paired


def preflight(cfg: dict, output_dir: Path) -> int:
    manifest = read_json(cfg["diagnostic_manifest"])
    manifest_hash = validate_manifest_hash(manifest)
    contexts, _ = _context_records(cfg, manifest)
    budgets = list(map(int, cfg["budget_sensitivity"]["budgets"]))
    checks = {
        "manifest_has_12_locked_contexts": len(contexts) == manifest.get("context_count") == 12,
        "tasks_are_lamp_1_2_3": {row["task"] for row in contexts} == {"LaMP-1", "LaMP-2", "LaMP-3"},
        "methods_are_rag_and_proper_style_pag": {row["prompt_method"] for row in contexts} == {"rag", "proper_style_pag"},
        "budget_grid_is_frozen": budgets == [48, 96, 192, 384],
        "all_h2o_budgets_even": all(budget % 2 == 0 for budget in budgets),
        "expected_run_count_is_180": len(contexts) * EXPERIMENTS_PER_CONTEXT == 180,
        "greedy_batch_one": (
            not bool(cfg["generation"].get("do_sample"))
            and float(cfg["generation"].get("temperature", 0.0)) == 0.0
            and int(cfg["generation"].get("batch_size", 1)) == 1
        ),
        "sdpa_backend": str(cfg["model"].get("attn_implementation", "")).lower() == "sdpa",
        "oracle_is_diagnostic_only": bool(cfg["instruction_oracle"].get("diagnostic_only")),
        "phase_modes_are_diagnostic_only": bool(cfg["phase_separation"].get("diagnostic_only")),
        "formal_names_locked": (
            not bool(cfg["readiness"].get("formal_strict_names_unlocked"))
            and not bool(cfg["readiness"].get("strict_reproduction_ready"))
        ),
        "stage_c_source_integrity_recorded": bool(
            read_json(str(output_dir / "source_integrity.json")).get("unchanged")
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "status": status,
        "checks": checks,
        "manifest_hash": manifest_hash,
        "context_count": len(contexts),
        "expected_model_runs": len(contexts) * EXPERIMENTS_PER_CONTEXT,
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    }
    _write_json(output_dir / "diagnostic_preflight.json", report)
    print(f"status={status} contexts={len(contexts)} expected_runs={report['expected_model_runs']}")
    return 0 if status == "PASS" else 1


def run_shard(cfg: dict, output_dir: Path, shard_id: int, num_shards: int) -> int:
    manifest = read_json(cfg["diagnostic_manifest"])
    manifest_hash = validate_manifest_hash(manifest)
    contexts, _ = _context_records(cfg, manifest)
    selected = [row for row in contexts if int(row["diagnostic_manifest_index"]) % num_shards == shard_id]
    if not selected:
        raise RuntimeError(f"diagnostic shard {shard_id} has no contexts")
    set_seed(int(cfg["seed"]))
    model, tokenizer = _load_strict_model(cfg)
    generation = cfg["generation"]
    backend = StrictQwenGenerationBackend(
        model,
        tokenizer,
        max_new_tokens=int(generation["max_new_tokens"]),
        top_k=int(generation["top_k_logits"]),
    )
    budgets = list(map(int, cfg["budget_sensitivity"]["budgets"]))
    sink_size = int(cfg["strict_backend"]["sink_size"])
    oracle_history_budget = int(cfg["instruction_oracle"]["history_budget"])
    phase_budget = int(cfg["phase_separation"]["kv_budget"])
    shard_dir = output_dir / "shards" / str(shard_id)
    shard_dir.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for context in selected:
            region_map = build_prompt_region_map(
                tokenizer,
                context["rendered_prompt"],
                context["raw_prompt"],
                context["task"],
                context["prompt_method"],
                expected_token_ids=context["prompt_token_ids"],
            )
            protected = list(protected_token_indices(region_map))
            strict_full = backend.generate(
                context["raw_prompt"],
                FULL_KV_STRICT_BACKEND,
                kv_budget=max(budgets),
                expected_prompt_token_ids=context["prompt_token_ids"],
            )
            if strict_full.generated_token_ids != context["generated_token_ids"]:
                raise RuntimeError(
                    "strict-full diagnostic rerun differs from Stage C for "
                    f"{context['task']}/{context['prompt_method']}/{context['sample_id']}"
                )
            results.append(_result_record(
                output_dir=output_dir, context=context, result=strict_full,
                strict_full_result=strict_full, experiment="strict_full_control",
                base_policy=FULL_KV_STRICT_BACKEND, budget=None, diagnostic_mode=None,
                manifest_hash=manifest_hash, region_map=region_map, protected=protected,
            ))

            for budget in budgets:
                if budget % 2:
                    raise RuntimeError("H2O diagnostic budgets must be even")
                for base_policy in COMPRESSED_POLICIES:
                    result = backend.generate(
                        context["raw_prompt"], base_policy, kv_budget=budget,
                        sink_size=sink_size, heavy_budget=budget // 2,
                        recent_budget=budget // 2,
                        record_retained_positions=base_policy == H2O_STRICT_CANDIDATE,
                        expected_prompt_token_ids=context["prompt_token_ids"],
                    )
                    results.append(_result_record(
                        output_dir=output_dir, context=context, result=result,
                        strict_full_result=strict_full, experiment="budget_sensitivity",
                        base_policy=base_policy, budget=budget, diagnostic_mode=None,
                        manifest_hash=manifest_hash, region_map=region_map, protected=protected,
                    ))

            for base_policy in COMPRESSED_POLICIES:
                result = backend.generate(
                    context["raw_prompt"], base_policy, kv_budget=oracle_history_budget,
                    sink_size=sink_size, heavy_budget=oracle_history_budget // 2,
                    recent_budget=oracle_history_budget // 2,
                    diagnostic_mode="instruction_oracle", protected_positions=protected,
                    history_budget=oracle_history_budget, record_retained_positions=True,
                    result_policy_name=ORACLE_NAMES[base_policy],
                    expected_prompt_token_ids=context["prompt_token_ids"],
                )
                record = _result_record(
                    output_dir=output_dir, context=context, result=result,
                    strict_full_result=strict_full, experiment="instruction_oracle",
                    base_policy=base_policy, budget=oracle_history_budget,
                    diagnostic_mode="instruction_oracle", manifest_hash=manifest_hash,
                    region_map=region_map, protected=protected,
                )
                if not record["oracle_protected_regions_retained"]:
                    raise RuntimeError("instruction oracle dropped a protected prompt token")
                results.append(record)

            for mode in cfg["phase_separation"]["modes"]:
                for base_policy in COMPRESSED_POLICIES:
                    result = backend.generate(
                        context["raw_prompt"], base_policy, kv_budget=phase_budget,
                        sink_size=sink_size, heavy_budget=phase_budget // 2,
                        recent_budget=phase_budget // 2, diagnostic_mode=mode,
                        record_retained_positions=True,
                        result_policy_name=f"{base_policy}_{mode}_diagnostic",
                        expected_prompt_token_ids=context["prompt_token_ids"],
                    )
                    results.append(_result_record(
                        output_dir=output_dir, context=context, result=result,
                        strict_full_result=strict_full, experiment="phase_separation",
                        base_policy=base_policy, budget=phase_budget,
                        diagnostic_mode=mode, manifest_hash=manifest_hash,
                        region_map=region_map, protected=protected,
                    ))
            _write_jsonl(shard_dir / "results.partial.jsonl", results)
        expected = len(selected) * EXPERIMENTS_PER_CONTEXT
        if len(results) != expected:
            raise RuntimeError(f"shard expected {expected} results, produced {len(results)}")
        _write_jsonl(shard_dir / "results.jsonl", results)
        _write_json(shard_dir / "status.json", {
            "status": "PASS", "shard_id": shard_id, "num_shards": num_shards,
            "context_count": len(selected), "result_count": len(results),
            "manifest_hash": manifest_hash, "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        })
        return 0
    except Exception as exc:
        failure = {
            "status": "FAIL", "shard_id": shard_id, "error_type": type(exc).__name__,
            "error": str(exc), "traceback": traceback.format_exc(),
        }
        _write_json(shard_dir / "status.json", failure)
        _write_jsonl(shard_dir / "results.partial.jsonl", results)
        raise


def _aggregate_rows(records: Sequence[Mapping[str, object]], experiment: str) -> List[dict]:
    groups = defaultdict(list)
    for row in records:
        if row["experiment"] == experiment:
            key = (
                row["task"], row["prompt_method"], row["policy"],
                row.get("kv_budget"), row.get("diagnostic_mode"),
            )
            groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        values = [row["metric_contribution"] for row in rows if row["metric_contribution"] is not None]
        output.append({
            "task": key[0], "prompt_method": key[1], "policy": key[2],
            "kv_budget": key[3], "diagnostic_mode": key[4],
            "sample_count": len(rows),
            "invalid_count": sum(row["prediction_validity_status"] in INVALID_STATUSES for row in rows),
            "invalid_rate": sum(row["prediction_validity_status"] in INVALID_STATUSES for row in rows) / len(rows),
            "valid_prediction_rate": sum(row["prediction_validity_status"] not in INVALID_STATUSES for row in rows) / len(rows),
            "mean_metric_contribution": sum(map(float, values)) / len(values) if values else None,
            "samples_with_eviction": sum(int(row["eviction_step_count"]) > 0 for row in rows),
            "mean_eviction_steps": sum(int(row["eviction_step_count"]) for row in rows) / len(rows),
            "key_regions_retained_rate": sum(bool(row["all_key_regions_retained_at_generation_start"]) for row in rows) / len(rows),
            "oracle_protected_pass_rate": (
                sum(bool(row["oracle_protected_regions_retained"]) for row in rows) / len(rows)
                if experiment == "instruction_oracle" else None
            ),
        })
    return output


def _selected_root_causes(records: Sequence[Mapping[str, object]], stage_c_records: Sequence[Mapping[str, object]]) -> List[dict]:
    run_map = {
        (row["task"], row["prompt_method"], row["sample_key"], row["base_policy"], row["experiment"], row.get("kv_budget"), row.get("diagnostic_mode")): row
        for row in records
    }
    paired_stage_c = pair_records(stage_c_records)
    output = []
    selected_contexts = {(row["task"], row["prompt_method"], row["sample_key"]) for row in records}
    for context_key in sorted(selected_contexts):
        stage_policies = paired_stage_c[context_key]
        for policy in COMPRESSED_POLICIES:
            stage = stage_policies[policy]
            if stage["prediction_validity_status"] not in INVALID_STATUSES:
                continue
            baseline = run_map[(*context_key, policy, "budget_sensitivity", 48, None)]
            oracle = run_map[(*context_key, policy, "instruction_oracle", 48, "instruction_oracle")]
            decode = run_map[(*context_key, policy, "phase_separation", 48, "decode_only")]
            prefill = run_map[(*context_key, policy, "phase_separation", 48, "prefill_only")]
            higher = [
                run_map[(*context_key, policy, "budget_sensitivity", budget, None)]
                for budget in (96, 192, 384)
            ]
            recovered_budget = next((row["kv_budget"] for row in higher if row["prediction_validity_status"] not in INVALID_STATUSES), None)
            generation = baseline["generation_start_region_retention"]
            h2o = policy == H2O_STRICT_CANDIDATE

            def lost(name: str) -> bool:
                detail = generation.get(name)
                if not detail:
                    return False
                return (
                    detail.get("fully_retained_layout_rate") != 1.0
                    if h2o else not bool(detail.get("fully_retained"))
                )

            direct_causes = []
            if stage["task"] in {"LaMP-1", "LaMP-2"} and lost("candidate_labels"):
                direct_causes.append("CANDIDATE_REGION_EVICTED")
            if stage["task"] == "LaMP-3" and lost("rating_range"):
                direct_causes.append("RATING_RANGE_EVICTED")
            if lost("current_query"):
                direct_causes.append("CURRENT_QUERY_REGION_EVICTED")
            if lost("task_definition") or lost("output_format_instruction"):
                direct_causes.append("INSTRUCTION_REGION_EVICTED")
            if len(direct_causes) > 1:
                primary = "MULTIFACTOR"
                secondary = direct_causes
            elif direct_causes:
                primary = direct_causes[0]
                secondary = []
            elif recovered_budget is not None:
                primary = "HISTORY_OVERCOMPRESSION"
                secondary = []
            elif decode["prediction_validity_status"] in INVALID_STATUSES and prefill["prediction_validity_status"] not in INVALID_STATUSES:
                primary = "DECODE_ONLY_DIVERGENCE"
                secondary = []
            else:
                primary = "UNRESOLVED"
                secondary = []
            output.append({
                "task": stage["task"], "prompt_method": stage["prompt_method"],
                "sample_id": stage["sample_id"], "sample_key": stage["sample_key"],
                "policy": policy, "primary_cause": primary,
                "secondary_causes": secondary,
                "evidence": {
                    "stage_c_first_divergence": stage["first_divergence_step_relative_to_strict_full"],
                    "generation_start_region_retention": generation,
                    "first_valid_higher_budget": recovered_budget,
                    "oracle_valid": oracle["prediction_validity_status"] not in INVALID_STATUSES,
                    "oracle_protected_regions_retained": oracle["oracle_protected_regions_retained"],
                    "decode_only_valid": decode["prediction_validity_status"] not in INVALID_STATUSES,
                    "prefill_only_valid": prefill["prediction_validity_status"] not in INVALID_STATUSES,
                },
            })
    return output


def merge(cfg: dict, output_dir: Path, num_shards: int) -> int:
    manifest = read_json(cfg["diagnostic_manifest"])
    manifest_hash = validate_manifest_hash(manifest)
    records = []
    for shard_id in range(num_shards):
        shard_dir = output_dir / "shards" / str(shard_id)
        status = read_json(str(shard_dir / "status.json"))
        if status.get("status") != "PASS" or status.get("manifest_hash") != manifest_hash:
            raise RuntimeError(f"diagnostic shard {shard_id} is not mergeable: {status}")
        records.extend(read_jsonl(str(shard_dir / "results.jsonl")))
    expected = int(manifest["context_count"]) * EXPERIMENTS_PER_CONTEXT
    if len(records) != expected or len({row["run_key"] for row in records}) != expected:
        raise RuntimeError(f"diagnostic merge expected {expected} unique records, found {len(records)}")
    if any(row.get("fallback") or row.get("zero_score_fallback") or row.get("shared_index_fallback") for row in records):
        raise RuntimeError("diagnostic output contains a forbidden fallback")
    if any(row["experiment"] == "instruction_oracle" and not row["oracle_protected_regions_retained"] for row in records):
        raise RuntimeError("instruction oracle protection check failed")

    budget_records = [row for row in records if row["experiment"] == "budget_sensitivity"]
    oracle_records = [row for row in records if row["experiment"] == "instruction_oracle"]
    phase_records = [row for row in records if row["experiment"] == "phase_separation"]
    control_records = [row for row in records if row["experiment"] == "strict_full_control"]
    _write_jsonl(output_dir / "budget_sensitivity_results.jsonl", budget_records)
    _write_jsonl(output_dir / "instruction_oracle_results.jsonl", oracle_records)
    _write_jsonl(output_dir / "prefill_decode_results.jsonl", phase_records)
    _write_jsonl(output_dir / "strict_full_control_results.jsonl", control_records)
    budget_summary = _aggregate_rows(records, "budget_sensitivity")
    oracle_summary = _aggregate_rows(records, "instruction_oracle")
    phase_summary = _aggregate_rows(records, "phase_separation")
    _write_csv(output_dir / "budget_sensitivity_summary.csv", budget_summary)
    _write_csv(output_dir / "instruction_oracle_summary.csv", oracle_summary)
    _write_csv(output_dir / "prefill_decode_summary.csv", phase_summary)

    stage_c_root = Path(cfg["stage_c_root"])
    stage_c_records = read_jsonl(str(stage_c_root / "per_sample_index.jsonl"))
    selected_causes = _selected_root_causes(records, stage_c_records)
    _write_jsonl(output_dir / "diagnostic_root_causes.jsonl", selected_causes)
    cause_counts = Counter(row["primary_cause"] for row in selected_causes)
    selected_coverage = sum(row["primary_cause"] != "UNRESOLVED" for row in selected_causes) / len(selected_causes)

    static_diagnosis = read_json(str(output_dir / "diagnosis.json"))
    static_streaming_classified = int(static_diagnosis["preliminary_root_causes"].get("MULTIFACTOR", 0)) + int(static_diagnosis["preliminary_root_causes"].get("STRICT_FULL_INVALID", 0))
    selected_h2o_classified = sum(
        row["policy"] == H2O_STRICT_CANDIDATE and row["primary_cause"] != "UNRESOLVED"
        for row in selected_causes
    )
    all_compressed_invalid = 115
    evidence_coverage = min(1.0, (static_streaming_classified + selected_h2o_classified) / all_compressed_invalid)
    run_pass = (
        len(control_records) == manifest["context_count"]
        and len(budget_records) == manifest["context_count"] * 8
        and len(oracle_records) == manifest["context_count"] * 2
        and len(phase_records) == manifest["context_count"] * 4
        and selected_coverage >= 0.5
        and evidence_coverage >= 0.6
    )
    readiness = "READY_FOR_BUDGET_PILOT" if run_pass else "DIAGNOSIS_INCOMPLETE"
    final = dict(static_diagnosis)
    final.update({
        "status": "DIAGNOSTIC_RUN_PASS" if run_pass else "DIAGNOSIS_INCOMPLETE",
        "readiness": readiness,
        "model_diagnostic_result_count": len(records),
        "budget_sensitivity_result_count": len(budget_records),
        "instruction_oracle_result_count": len(oracle_records),
        "phase_separation_result_count": len(phase_records),
        "diagnostic_root_causes": dict(sorted(cause_counts.items())),
        "selected_case_classification_coverage": selected_coverage,
        "all_invalid_evidence_coverage_lower_bound": evidence_coverage,
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "audit_verdicts": {
            "streamingllm": "STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION",
            "h2o": "CORRECTNESS_CANDIDATE",
        },
    })
    _write_json(output_dir / "diagnosis.json", final)
    _write_json(output_dir / "readiness.json", {
        "state": readiness,
        "status": "PASS" if run_pass else "FAIL",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "maximum_allowed_state": "READY_FOR_BUDGET_PILOT",
    })
    report = [
        "# Strict KV Invalid-Output Diagnosis",
        "",
        "This report combines immutable Stage C static evidence with a 12-context diagnostic rerun.",
        "It is not a baseline performance experiment.",
        "",
        f"- Model diagnostic records: {len(records)}",
        f"- Budget-sensitivity records: {len(budget_records)}",
        f"- Instruction-oracle records: {len(oracle_records)}",
        f"- Prefill/decode records: {len(phase_records)}",
        f"- Selected root-cause coverage: {selected_coverage:.3f}",
        f"- All-invalid evidence coverage lower bound: {evidence_coverage:.3f}",
        "",
        "## Selected diagnostic root causes",
        "",
    ]
    report.extend(f"- `{name}`: {count}" for name, count in sorted(cause_counts.items()))
    report.extend([
        "",
        "## Boundary",
        "",
        "Instruction oracles and phase modes are diagnostic-only. They are not strict StreamingLLM/H2O baselines.",
        "KV footprint reduction is not interpreted as latency or throughput improvement.",
        "Formal strict names remain locked.",
        "",
        "## Readiness",
        "",
        f"`{readiness}`. `STRICT_REPRODUCTION_READY=false`.",
        "",
    ])
    (output_dir / "strict_kv_invalid_output_diagnosis.md").write_text("\n".join(report), encoding="utf-8")
    _write_json(output_dir / "run_manifest.json", {
        "status": "PASS" if run_pass else "FAIL", "record_count": len(records),
        "manifest_hash": manifest_hash, "config_hash": _canonical_hash(cfg),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "readiness": readiness,
        "formal_strict_names_unlocked": False, "strict_reproduction_ready": False,
    })
    print(f"status={'PASS' if run_pass else 'FAIL'} readiness={readiness} output_dir={output_dir}")
    return 0 if run_pass else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        if args.merge_only or args.shard_id is not None:
            raise ValueError("preflight-only cannot be combined with shard or merge modes")
        return preflight(cfg, output_dir)
    if args.merge_only:
        return merge(cfg, output_dir, int(args.num_shards))
    if args.shard_id is None or args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("model diagnostic requires a valid --shard-id")
    return run_shard(cfg, output_dir, int(args.shard_id), int(args.num_shards))


if __name__ == "__main__":
    raise SystemExit(main())
