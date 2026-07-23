"""Run the locked 12-context targeted revalidation after H2O prefill correction."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Iterable, Mapping, Sequence

import yaml

from scripts.analyze_strict_kv_invalid_outputs import tree_fingerprint
from scripts.run_strict_kv_invalid_output_diagnostics import (
    _aggregate_rows,
    _canonical_hash,
    _context_records,
    _result_record,
    _write_csv,
    _write_json,
    _write_jsonl,
)
from scripts.run_strict_kv_lamp_10sample import _load_strict_model
from src.kv.diagnostics.invalid_outputs import (
    COMPRESSED_POLICIES,
    FULL_POLICY,
    INVALID_STATUSES,
    read_jsonl,
    validate_manifest_hash,
)
from src.kv.diagnostics.regions import build_prompt_region_map, protected_token_indices
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.utils.io import read_json, read_yaml
from src.utils.seed import set_seed


FORMAL_POLICIES = (
    FULL_KV_STRICT_BACKEND,
    STREAMINGLLM_STRICT_CANDIDATE,
    H2O_STRICT_CANDIDATE,
)
REGION_NAMES = (
    "system_instruction",
    "task_definition",
    "output_format_instruction",
    "candidate_labels",
    "current_query",
    "rating_range",
    "profile_summary",
    "retrieved_history",
)
RUNS_PER_CONTEXT = 9


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_yaml(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(value), sort_keys=False, allow_unicode=False), encoding="utf-8")


def _source_state(cfg: Mapping[str, object]) -> dict:
    frozen = cfg["frozen_sources"]
    stage_c_root = Path(str(cfg["stage_c_root"])).resolve()
    manifest_path = Path(str(cfg["diagnostic_manifest"])).resolve()
    before_path = Path(str(frozen["before_results"])).resolve()
    validation_path = Path(str(frozen["prefill_validation"])).resolve()
    stage_c = tree_fingerprint(stage_c_root)
    return {
        "stage_c_root": str(stage_c_root),
        "stage_c_file_count": stage_c["file_count"],
        "stage_c_tree_sha256": stage_c["tree_sha256"],
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": _sha256(manifest_path),
        "before_results_path": str(before_path),
        "before_results_sha256": _sha256(before_path),
        "prefill_validation_path": str(validation_path),
        "prefill_validation_sha256": _sha256(validation_path),
    }


def _preflight_report(cfg: dict) -> tuple[dict, dict, list[dict]]:
    frozen = cfg["frozen_sources"]
    targeted = cfg["targeted_revalidation"]
    manifest = read_json(cfg["diagnostic_manifest"])
    manifest_hash = validate_manifest_hash(manifest)
    contexts, _ = _context_records(cfg, manifest)
    budgets = list(map(int, targeted["budgets"]))
    policies = tuple(map(str, targeted["policies"]))
    before_rows = read_jsonl(str(frozen["before_results"]))
    before_h2o = [
        row for row in before_rows
        if row.get("experiment") == "budget_sensitivity"
        and row.get("base_policy") == H2O_STRICT_CANDIDATE
    ]
    validation = read_json(str(frozen["prefill_validation"]))
    sources = _source_state(cfg)
    checks = {
        "manifest_content_hash_locked": manifest_hash == str(frozen["manifest_content_sha256"]),
        "manifest_file_hash_locked": sources["manifest_file_sha256"] == str(frozen["manifest_file_sha256"]),
        "manifest_has_12_contexts": len(contexts) == manifest.get("context_count") == 12,
        "tasks_locked": {row["task"] for row in contexts} == {"LaMP-1", "LaMP-2", "LaMP-3"},
        "methods_locked": {row["prompt_method"] for row in contexts} == {"rag", "proper_style_pag"},
        "budgets_locked": budgets == [48, 96, 192, 384],
        "policies_locked": policies == FORMAL_POLICIES,
        "run_count_is_108": len(contexts) * RUNS_PER_CONTEXT == int(targeted["expected_model_runs"]) == 108,
        "two_shards": int(targeted["num_shards"]) == 2,
        "greedy_batch_one": (
            not bool(cfg["generation"].get("do_sample"))
            and float(cfg["generation"].get("temperature", 0.0)) == 0.0
            and int(cfg["generation"].get("batch_size", 1)) == 1
        ),
        "sdpa_backend": str(cfg["model"].get("attn_implementation", "")).lower() == "sdpa",
        "paper_prefill_mode": str(cfg["strict_backend"].get("h2o_prefill_mode")) == PAPER_STYLE_FULL_PROMPT,
        "prefill_validation_passed": (
            validation.get("status") == "H2O_PREFILL_VALIDATED"
            and validation.get("readiness") == "H2O_PREFILL_VALIDATED"
            and not validation.get("failures")
            and validation.get("targeted_revalidation_allowed") is True
        ),
        "prefill_validation_hash_locked": sources["prefill_validation_sha256"] == str(frozen["prefill_validation_sha256"]),
        "before_results_hash_locked": sources["before_results_sha256"] == str(frozen["before_results_sha256"]),
        "before_has_48_h2o_records": len(before_h2o) == 48,
        "stage_c_tree_locked": sources["stage_c_tree_sha256"] == str(frozen["stage_c_tree_sha256"]),
        "diagnostic_modes_excluded": (
            cfg["readiness"].get("instruction_oracles_included") is False
            and cfg["readiness"].get("phase_separation_modes_included") is False
        ),
        "formal_names_locked": (
            cfg["readiness"].get("formal_strict_names_unlocked") is False
            and cfg["readiness"].get("strict_reproduction_ready") is False
        ),
    }
    return ({
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "manifest_hash": manifest_hash,
        "context_count": len(contexts),
        "expected_model_runs": len(contexts) * RUNS_PER_CONTEXT,
        "before_reference_job_id": str(frozen["before_job_id"]),
        "prefill_validation_job_id": str(frozen["prefill_validation_job_id"]),
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    }, sources, contexts)


def preflight(cfg: dict, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    report, sources, _ = _preflight_report(cfg)
    _write_yaml(output_dir / "config_resolved.yaml", cfg)
    _write_json(output_dir / "targeted_preflight.json", report)
    _write_json(output_dir / "source_integrity_before.json", sources)
    _write_json(output_dir / "diagnostic_manifest.json", read_json(cfg["diagnostic_manifest"]))
    print(
        f"status={report['status']} contexts={report['context_count']} "
        f"expected_runs={report['expected_model_runs']} manifest_hash={report['manifest_hash']}"
    )
    return 0 if report["status"] == "PASS" else 1


def _enrich_record(record: dict, result, cfg: Mapping[str, object]) -> dict:
    snapshot = result.cache_snapshot
    if record["base_policy"] == H2O_STRICT_CANDIDATE:
        prefill = snapshot.get("h2o_prefill") or {}
        mode = prefill.get("mode")
        if mode != PAPER_STYLE_FULL_PROMPT:
            raise RuntimeError(f"targeted H2O used unexpected prefill mode: {mode}")
        if prefill.get("legacy_opt_in") or prefill.get("fallback_used"):
            raise RuntimeError("targeted H2O used legacy prefill or fallback")
        if not prefill.get("complete") or int(prefill.get("initial_selection_count", 0)) != 1:
            raise RuntimeError("targeted H2O did not complete exactly one initial selection")
        record.update({
            "h2o_prefill_mode": mode,
            "h2o_prefill_complete": True,
            "h2o_initial_selection_count": int(prefill["initial_selection_count"]),
            "h2o_initial_pruning_count": int(prefill.get("initial_pruning_count", 0)),
            "algorithm_variant": "paper_style_full_prompt",
        })
    else:
        record.update({
            "h2o_prefill_mode": None,
            "h2o_prefill_complete": None,
            "h2o_initial_selection_count": None,
            "h2o_initial_pruning_count": None,
            "algorithm_variant": record["base_policy"],
        })
    record["prefill_validation_job_id"] = str(cfg["frozen_sources"]["prefill_validation_job_id"])
    record["before_reference_job_id"] = str(cfg["frozen_sources"]["before_job_id"])
    return record


def run_shard(cfg: dict, output_dir: Path, shard_id: int, num_shards: int) -> int:
    preflight_report, _, contexts = _preflight_report(cfg)
    if preflight_report["status"] != "PASS":
        raise RuntimeError("targeted shard blocked by failed preflight")
    if num_shards != int(cfg["targeted_revalidation"]["num_shards"]):
        raise RuntimeError("targeted shard count differs from resolved config")
    selected = [row for row in contexts if int(row["diagnostic_manifest_index"]) % num_shards == shard_id]
    if not selected:
        raise RuntimeError(f"targeted shard {shard_id} has no contexts")
    manifest_hash = preflight_report["manifest_hash"]
    budgets = list(map(int, cfg["targeted_revalidation"]["budgets"]))
    sink_size = int(cfg["strict_backend"]["sink_size"])
    set_seed(int(cfg["seed"]))
    model, tokenizer = _load_strict_model(cfg)
    backend = StrictQwenGenerationBackend(
        model,
        tokenizer,
        max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
        top_k=int(cfg["generation"]["top_k_logits"]),
    )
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
                    "strict-full targeted control differs from Stage C for "
                    f"{context['task']}/{context['prompt_method']}/{context['sample_id']}"
                )
            full_record = _result_record(
                output_dir=output_dir,
                context=context,
                result=strict_full,
                strict_full_result=strict_full,
                experiment="strict_full_control",
                base_policy=FULL_KV_STRICT_BACKEND,
                budget=None,
                diagnostic_mode=None,
                manifest_hash=manifest_hash,
                region_map=region_map,
                protected=protected,
            )
            results.append(_enrich_record(full_record, strict_full, cfg))

            for budget in budgets:
                if budget % 2:
                    raise RuntimeError("targeted H2O budgets must be even")
                for base_policy in COMPRESSED_POLICIES:
                    kwargs = {
                        "kv_budget": budget,
                        "sink_size": sink_size,
                        "heavy_budget": budget // 2,
                        "recent_budget": budget // 2,
                        "record_retained_positions": base_policy == H2O_STRICT_CANDIDATE,
                        "expected_prompt_token_ids": context["prompt_token_ids"],
                    }
                    if base_policy == H2O_STRICT_CANDIDATE:
                        kwargs["h2o_prefill_mode"] = PAPER_STYLE_FULL_PROMPT
                    result = backend.generate(context["raw_prompt"], base_policy, **kwargs)
                    record = _result_record(
                        output_dir=output_dir,
                        context=context,
                        result=result,
                        strict_full_result=strict_full,
                        experiment="budget_sensitivity",
                        base_policy=base_policy,
                        budget=budget,
                        diagnostic_mode=None,
                        manifest_hash=manifest_hash,
                        region_map=region_map,
                        protected=protected,
                    )
                    results.append(_enrich_record(record, result, cfg))
            _write_jsonl(shard_dir / "results.partial.jsonl", results)
        expected = len(selected) * RUNS_PER_CONTEXT
        if len(results) != expected:
            raise RuntimeError(f"targeted shard expected {expected} records, produced {len(results)}")
        _write_jsonl(shard_dir / "results.jsonl", results)
        _write_json(shard_dir / "status.json", {
            "status": "PASS",
            "shard_id": shard_id,
            "num_shards": num_shards,
            "context_count": len(selected),
            "result_count": len(results),
            "manifest_hash": manifest_hash,
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        })
        return 0
    except Exception as exc:
        _write_json(shard_dir / "status.json", {
            "status": "FAIL",
            "shard_id": shard_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        _write_jsonl(shard_dir / "results.partial.jsonl", results)
        raise


def _retention_ratio(row: Mapping[str, object], region: str) -> float | None:
    detail = (row.get("generation_start_region_retention") or {}).get(region)
    if not detail:
        return None
    value = detail.get("retention_ratio_mean", detail.get("retention_ratio"))
    return None if value is None else float(value)


def _mean(values: Iterable[object]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return None if not numeric else sum(numeric) / len(numeric)


def _before_after_rows(cfg: dict, new_records: Sequence[Mapping[str, object]]) -> tuple[list[dict], list[dict]]:
    old_records = [
        row for row in read_jsonl(str(cfg["frozen_sources"]["before_results"]))
        if row.get("experiment") == "budget_sensitivity"
        and row.get("base_policy") == H2O_STRICT_CANDIDATE
    ]
    new_h2o = [
        row for row in new_records
        if row.get("experiment") == "budget_sensitivity"
        and row.get("base_policy") == H2O_STRICT_CANDIDATE
    ]
    key = lambda row: (row["task"], row["prompt_method"], row["sample_key"], int(row["kv_budget"]))
    old_map = {key(row): row for row in old_records}
    new_map = {key(row): row for row in new_h2o}
    if len(old_map) != 48 or old_map.keys() != new_map.keys():
        raise RuntimeError("old/new H2O targeted records do not pair exactly")
    paired = []
    for item in sorted(old_map):
        old = old_map[item]
        new = new_map[item]
        row = {
            "task": item[0],
            "prompt_method": item[1],
            "sample_key": item[2],
            "kv_budget": item[3],
            "old_prefill_mode": "online_tokenwise_legacy",
            "new_prefill_mode": PAPER_STYLE_FULL_PROMPT,
            "old_prediction_validity_status": old["prediction_validity_status"],
            "new_prediction_validity_status": new["prediction_validity_status"],
            "old_invalid": old["prediction_validity_status"] in INVALID_STATUSES,
            "new_invalid": new["prediction_validity_status"] in INVALID_STATUSES,
            "old_metric_contribution": old.get("metric_contribution"),
            "new_metric_contribution": new.get("metric_contribution"),
            "old_first_divergence_step": old.get("first_divergence_step"),
            "new_first_divergence_step": new.get("first_divergence_step"),
            "old_eviction_count": old.get("eviction_count"),
            "new_eviction_count": new.get("eviction_count"),
            "old_elapsed_seconds": old.get("elapsed_seconds"),
            "new_elapsed_seconds": new.get("elapsed_seconds"),
            "old_peak_cuda_allocated_mb": old.get("peak_cuda_allocated_mb"),
            "new_peak_cuda_allocated_mb": new.get("peak_cuda_allocated_mb"),
            "old_trace_path": old.get("trace_path"),
            "new_trace_path": new.get("trace_path"),
            "prefill_algorithm_change": "online_tokenwise_eviction_to_full_prompt_initial_selection",
            "score_trajectory_change": "survivor_only_online_scores_to_full_prompt_attention_scores",
        }
        for region in REGION_NAMES:
            old_ratio = _retention_ratio(old, region)
            new_ratio = _retention_ratio(new, region)
            row[f"old_{region}_retention"] = old_ratio
            row[f"new_{region}_retention"] = new_ratio
            row[f"delta_{region}_retention"] = (
                None if old_ratio is None or new_ratio is None else new_ratio - old_ratio
            )
        paired.append(row)

    grouped = defaultdict(list)
    for row in paired:
        grouped[(row["task"], row["prompt_method"], row["kv_budget"])].append(row)
        grouped[("ALL", "ALL", row["kv_budget"])].append(row)
    summary = []
    for group_key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        entry = {
            "task": group_key[0],
            "prompt_method": group_key[1],
            "kv_budget": group_key[2],
            "sample_count": len(rows),
            "old_invalid_rate": sum(bool(row["old_invalid"]) for row in rows) / len(rows),
            "new_invalid_rate": sum(bool(row["new_invalid"]) for row in rows) / len(rows),
            "old_mean_metric_contribution": _mean(row["old_metric_contribution"] for row in rows),
            "new_mean_metric_contribution": _mean(row["new_metric_contribution"] for row in rows),
            "old_mean_eviction_count": _mean(row["old_eviction_count"] for row in rows),
            "new_mean_eviction_count": _mean(row["new_eviction_count"] for row in rows),
            "old_mean_runtime_seconds": _mean(row["old_elapsed_seconds"] for row in rows),
            "new_mean_runtime_seconds": _mean(row["new_elapsed_seconds"] for row in rows),
            "old_mean_peak_cuda_allocated_mb": _mean(row["old_peak_cuda_allocated_mb"] for row in rows),
            "new_mean_peak_cuda_allocated_mb": _mean(row["new_peak_cuda_allocated_mb"] for row in rows),
        }
        entry["invalid_rate_delta_new_minus_old"] = entry["new_invalid_rate"] - entry["old_invalid_rate"]
        for region in REGION_NAMES:
            entry[f"old_mean_{region}_retention"] = _mean(row[f"old_{region}_retention"] for row in rows)
            entry[f"new_mean_{region}_retention"] = _mean(row[f"new_{region}_retention"] for row in rows)
        summary.append(entry)
    return paired, summary


def merge(cfg: dict, output_dir: Path, num_shards: int) -> int:
    preflight_report, before_sources, _ = _preflight_report(cfg)
    if preflight_report["status"] != "PASS":
        raise RuntimeError("targeted merge blocked by failed preflight")
    records = []
    for shard_id in range(num_shards):
        shard_dir = output_dir / "shards" / str(shard_id)
        status = read_json(str(shard_dir / "status.json"))
        if status.get("status") != "PASS" or status.get("manifest_hash") != preflight_report["manifest_hash"]:
            raise RuntimeError(f"targeted shard {shard_id} is not mergeable: {status}")
        records.extend(read_jsonl(str(shard_dir / "results.jsonl")))
    expected = int(cfg["targeted_revalidation"]["expected_model_runs"])
    controls = [row for row in records if row["experiment"] == "strict_full_control"]
    compressed = [row for row in records if row["experiment"] == "budget_sensitivity"]
    h2o = [row for row in compressed if row["base_policy"] == H2O_STRICT_CANDIDATE]
    streaming = [row for row in compressed if row["base_policy"] == STREAMINGLLM_STRICT_CANDIDATE]
    checks = {
        "record_count_108": len(records) == expected == 108,
        "unique_run_keys_108": len({row["run_key"] for row in records}) == expected,
        "strict_full_controls_12": len(controls) == 12,
        "compressed_records_96": len(compressed) == 96,
        "h2o_records_48": len(h2o) == 48,
        "streaming_records_48": len(streaming) == 48,
        "strict_full_matches_stage_c": all(row["token_exact_to_strict_full"] for row in controls),
        "paper_prefill_only": all(
            row.get("h2o_prefill_mode") == PAPER_STYLE_FULL_PROMPT
            and row.get("h2o_prefill_complete") is True
            and row.get("h2o_initial_selection_count") == 1
            for row in h2o
        ),
        "no_diagnostic_modes": all(not row.get("diagnostic_only") and row.get("diagnostic_mode") is None for row in records),
        "no_fallback": all(
            not row.get("fallback")
            and not row.get("zero_score_fallback")
            and not row.get("shared_index_fallback")
            for row in records
        ),
        "manifest_hash_consistent": all(row.get("manifest_hash") == preflight_report["manifest_hash"] for row in records),
    }
    if not all(checks.values()):
        raise RuntimeError(f"targeted merge checks failed: {checks}")
    source_after = _source_state(cfg)
    source_checks = {key: before_sources[key] == source_after[key] for key in before_sources}
    if not all(source_checks.values()):
        raise RuntimeError(f"frozen source changed during targeted run: {source_checks}")

    paired, comparison_summary = _before_after_rows(cfg, records)
    budget_summary = _aggregate_rows(records, "budget_sensitivity")
    control_summary = _aggregate_rows(records, "strict_full_control")
    _write_jsonl(output_dir / "targeted_results.jsonl", records)
    _write_jsonl(output_dir / "strict_full_control_results.jsonl", controls)
    _write_jsonl(output_dir / "compressed_results.jsonl", compressed)
    _write_csv(output_dir / "targeted_budget_summary.csv", budget_summary)
    _write_csv(output_dir / "strict_full_control_summary.csv", control_summary)
    _write_jsonl(output_dir / "h2o_before_after.jsonl", paired)
    _write_csv(output_dir / "h2o_before_after_summary.csv", comparison_summary)
    _write_json(output_dir / "source_integrity_after.json", {
        "before": before_sources,
        "after": source_after,
        "checks": source_checks,
        "unchanged": all(source_checks.values()),
    })
    status = {
        "status": "TARGETED_REVALIDATION_PASS",
        "readiness": "H2O_PREFILL_VALIDATED",
        "targeted_revalidation_status": "PASS_PENDING_SCIENTIFIC_REVIEW",
        "maximum_allowed_state": "READY_FOR_METHOD_SPECIFIC_PILOT",
        "checks": checks,
        "record_count": len(records),
        "strict_full_control_count": len(controls),
        "compressed_result_count": len(compressed),
        "h2o_result_count": len(h2o),
        "streaming_result_count": len(streaming),
        "manifest_hash": preflight_report["manifest_hash"],
        "before_reference_job_id": str(cfg["frozen_sources"]["before_job_id"]),
        "prefill_validation_job_id": str(cfg["frozen_sources"]["prefill_validation_job_id"]),
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "pending": [
            "review old/new H2O invalid-rate and retention curves",
            "reassess H2O audit verdict",
            "select method-specific pilot budget",
        ],
    }
    _write_json(output_dir / "targeted_revalidation.json", status)
    _write_json(output_dir / "readiness.json", status)
    _write_jsonl(output_dir / "failures.jsonl", [])
    report = [
        "# H2O Paper-Prefill Targeted Revalidation",
        "",
        "This is a locked 12-context algorithm-correction revalidation, not a performance claim.",
        "",
        f"- Status: `{status['status']}`",
        f"- Model runs: `{len(records)}`",
        f"- Strict-full controls: `{len(controls)}`",
        f"- Compressed runs: `{len(compressed)}`",
        f"- Manifest hash: `{status['manifest_hash']}`",
        f"- H2O prefill mode: `{PAPER_STYLE_FULL_PROMPT}`",
        "- Instruction oracle runs: `0`",
        "- Phase-separation runs: `0`",
        "- Formal strict names unlocked: `false`",
        "- STRICT_REPRODUCTION_READY: `false`",
        "",
        "Scientific interpretation remains pending review of the generated before/after tables.",
    ]
    (output_dir / "targeted_revalidation.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    _write_json(output_dir / "run_manifest.json", {
        "status": status["status"],
        "record_count": len(records),
        "manifest_hash": status["manifest_hash"],
        "config_hash": _canonical_hash(cfg),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "readiness": status["readiness"],
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    })
    slurm_dir = output_dir / "slurm"
    slurm_dir.mkdir(parents=True, exist_ok=True)
    _write_json(slurm_dir / "slurm_context.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "job_name": os.environ.get("SLURM_JOB_NAME"),
        "submit_dir": os.environ.get("SLURM_SUBMIT_DIR"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    print(
        f"status={status['status']} records={len(records)} "
        f"manifest_hash={status['manifest_hash']} output_dir={output_dir}"
    )
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    output_dir = Path(args.output_dir).resolve()
    if args.preflight_only:
        if args.merge_only or args.shard_id is not None:
            raise ValueError("preflight-only cannot be combined with shard or merge modes")
        return preflight(cfg, output_dir)
    if args.merge_only:
        if args.shard_id is not None:
            raise ValueError("merge-only cannot include shard-id")
        return merge(cfg, output_dir, int(args.num_shards))
    if args.shard_id is None or args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("targeted revalidation requires a valid shard-id")
    return run_shard(cfg, output_dir, int(args.shard_id), int(args.num_shards))


if __name__ == "__main__":
    raise SystemExit(main())
