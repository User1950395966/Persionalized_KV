"""Static Stage C invalid-output and token-retention diagnosis."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.kv.diagnostics.invalid_outputs import (
    COMPRESSED_POLICIES,
    FULL_POLICY,
    INVALID_STATUSES,
    build_diagnostic_manifest,
    extract_invalid_cases,
    pair_records,
    read_jsonl,
    validate_root_cause,
)
from src.kv.diagnostics.regions import (
    KEY_REGION_NAMES,
    build_prompt_region_map,
    h2o_final_retention,
    region_retention,
    streaming_retention_trajectory,
)


DEFAULT_STAGE_C = os.environ.get("STRICT_KV_STAGE_C_ROOT", "outputs/strict_kv_lamp_10sample_stage_c")
DEFAULT_OUTPUT = os.environ.get("STRICT_KV_DIAGNOSTIC_OUTPUT_DIR", "outputs/strict_kv_invalid_output_diagnosis")
DEFAULT_MODEL = os.environ.get("MODEL_PATH", "models/Qwen2.5-7B-Instruct")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-c-root", default=DEFAULT_STAGE_C)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    return parser.parse_args(argv)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_fingerprint(root: Path) -> dict:
    files = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        files[str(path.relative_to(root))] = _file_sha256(path)
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "file_count": len(files),
        "tree_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }


def _load_trace(record: Mapping[str, object]) -> dict:
    path = Path(str(record.get("trace_path", "")))
    if not path.is_file():
        raise FileNotFoundError(f"missing Stage C trace: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _context_key(record: Mapping[str, object]) -> Tuple[str, str, str]:
    return str(record["task"]), str(record["prompt_method"]), str(record["sample_key"])


def _retention_ratio_bucket(ratio: float) -> str:
    if ratio <= 0.05:
        return "<=5%"
    if ratio <= 0.10:
        return "5%-10%"
    if ratio <= 0.20:
        return "10%-20%"
    if ratio <= 0.40:
        return "20%-40%"
    return ">40%"


def _prompt_bucket(tokens: int) -> str:
    if tokens < 128:
        return "<128"
    if tokens < 256:
        return "128-255"
    if tokens < 512:
        return "256-511"
    if tokens < 1024:
        return "512-1023"
    return ">=1024"


def _mean_or_none(values: Iterable[Optional[float]]) -> Optional[float]:
    numeric = [float(value) for value in values if value is not None]
    return mean(numeric) if numeric else None


def _h2o_region_summary(final_analysis: dict, name: str) -> dict:
    rows = [entry["retention"].get(name) for entry in final_analysis["final_layer_head_retention"]]
    rows = [row for row in rows if row is not None]
    ratios = [row["retention_ratio"] for row in rows if row["retention_ratio"] is not None]
    return {
        "retention_ratio_min": min(ratios) if ratios else None,
        "retention_ratio_mean": mean(ratios) if ratios else None,
        "retention_ratio_max": max(ratios) if ratios else None,
        "fully_retained_layout_rate": mean(float(row["fully_retained"]) for row in rows) if rows else None,
        "layout_count": len(rows),
    }


def _preliminary_cause(
    compressed: Mapping[str, object],
    full: Mapping[str, object],
    generation_start_retention: Optional[Mapping[str, Mapping[str, object]]],
) -> dict:
    if full.get("prediction_validity_status") in INVALID_STATUSES:
        result = {
            "primary_cause": "STRICT_FULL_INVALID",
            "secondary_causes": ["MODEL_FORMAT_INSTABILITY"],
            "evidence": ["paired strict-full output is itself outside the allowed output space"],
            "confidence": "high",
        }
        validate_root_cause(result)
        return result
    if generation_start_retention is None:
        result = {
            "primary_cause": "UNRESOLVED",
            "secondary_causes": [],
            "evidence": [
                "Stage C H2O trace lacks generation-start per-layer/per-head retained identities",
                f"first divergence step={compressed.get('first_divergence_step_relative_to_strict_full')}",
            ],
            "confidence": "low",
        }
        validate_root_cause(result)
        return result

    task = str(compressed["task"])
    causes = []
    evidence = []

    def lost(name: str) -> bool:
        detail = generation_start_retention.get(name)
        return bool(detail and not detail.get("fully_retained"))

    if task in {"LaMP-1", "LaMP-2"} and lost("candidate_labels"):
        causes.append("CANDIDATE_REGION_EVICTED")
        evidence.append("candidate-label region is not fully retained at generation start")
    if task == "LaMP-3" and lost("rating_range"):
        causes.append("RATING_RANGE_EVICTED")
        evidence.append("1-5 rating-range region is not fully retained at generation start")
    if lost("current_query"):
        causes.append("CURRENT_QUERY_REGION_EVICTED")
        evidence.append("current-query region is not fully retained at generation start")
    if lost("task_definition") or lost("output_format_instruction"):
        causes.append("INSTRUCTION_REGION_EVICTED")
        evidence.append("task/output-format instruction is not fully retained at generation start")

    unique = list(dict.fromkeys(causes))
    if len(unique) > 1:
        primary = "MULTIFACTOR"
        secondary = unique
    elif unique:
        primary = unique[0]
        secondary = []
    else:
        primary = "UNRESOLVED"
        secondary = []
        evidence.append("all key regions appear retained at generation start; model diagnostics are required")
    evidence.extend([
        f"first eviction step={compressed.get('first_eviction_step')}",
        f"first divergence step={compressed.get('first_divergence_step_relative_to_strict_full')}",
    ])
    result = {
        "primary_cause": primary,
        "secondary_causes": secondary,
        "evidence": evidence,
        "confidence": "high" if primary != "UNRESOLVED" else "low",
    }
    validate_root_cause(result)
    return result


def _phase_responsibility(
    compressed: Mapping[str, object],
    generation_start_retention: Optional[Mapping[str, Mapping[str, object]]],
) -> Tuple[str, str]:
    prompt_tokens = int(compressed["prompt_token_count"])
    first_eviction = compressed.get("first_eviction_step")
    divergence = compressed.get("first_divergence_step_relative_to_strict_full")
    if generation_start_retention is None:
        return "unclear", "H2O generation-start layout was not recorded in Stage C"
    key_loss = any(
        detail and not detail.get("fully_retained")
        for name, detail in generation_start_retention.items()
        if name in KEY_REGION_NAMES
    )
    prefill_eviction = first_eviction is not None and int(first_eviction) < prompt_tokens
    if prefill_eviction and key_loss and divergence == 0:
        return "prefill_dominated", "semantic region loss already exists at generation start and output diverges at token 0"
    if not key_loss and divergence is not None and int(divergence) > 0:
        return "decode_dominated", "key regions survive generation start and divergence begins after token 0"
    if prefill_eviction and key_loss and divergence is not None:
        return "mixed", "prefill region loss is present but divergence is delayed"
    return "unclear", "Stage C evidence does not isolate prefill from decode"


def _compact_case(record: Mapping[str, object], paired_full: Optional[Mapping[str, object]], region_map, retention: dict) -> dict:
    prompt_length = int(record["prompt_token_count"])
    final_positions = record.get("cache_diagnostics", {}).get("final_retained_positions") or []
    if record["policy"] == "streamingllm_strict_candidate":
        layout = final_positions[0][0] if final_positions else []
        removed = sorted(set(range(prompt_length)) - set(map(int, layout)))
    elif record["policy"] == "h2o_strict_candidate":
        removed = [
            {
                "layer": layer_index,
                "kv_head": head_index,
                "positions": sorted(set(range(prompt_length)) - set(map(int, positions))),
            }
            for layer_index, layer in enumerate(final_positions)
            for head_index, positions in enumerate(layer)
        ]
    else:
        removed = []
    return {
        "task": record["task"],
        "prompt_method": record["prompt_method"],
        "sample_id": record["sample_id"],
        "sample_key": record["sample_key"],
        "policy": record["policy"],
        "raw_prompt": record["raw_prompt"],
        "rendered_prompt": record["rendered_prompt"],
        "prompt_token_ids": record["prompt_token_ids"],
        "prompt_token_count": prompt_length,
        "raw_generated_text": record["raw_generated_text"],
        "generated_token_ids": record["generated_token_ids"],
        "parsed_prediction": record["parsed_prediction"],
        "parse_status": record["parse_status"],
        "prediction_validity_status": record["prediction_validity_status"],
        "metric_contribution": record.get("metric_contribution"),
        "allowed_output_space": record.get("allowed_labels") or record.get("candidate_labels"),
        "gold": record.get("gold"),
        "strict_full_paired_output": None if paired_full is None else {
            "raw_generated_text": paired_full.get("raw_generated_text"),
            "generated_token_ids": paired_full.get("generated_token_ids"),
            "parsed_prediction": paired_full.get("parsed_prediction"),
            "prediction_validity_status": paired_full.get("prediction_validity_status"),
        },
        "first_divergence_step": record.get("first_divergence_step_relative_to_strict_full"),
        "eviction_count": record.get("eviction_count"),
        "eviction_step_count": record.get("eviction_step_count"),
        "first_eviction_step": record.get("first_eviction_step"),
        "final_retained_positions": final_positions,
        "removed_prompt_positions": removed,
        "policy_diagnostics": record.get("cache_diagnostics"),
        "token_regions": region_map.to_dict(),
        "retention_analysis": retention,
    }


def analyze(stage_c_root: Path, output_dir: Path, model_path: str) -> dict:
    source_before = tree_fingerprint(stage_c_root)
    records = read_jsonl(str(stage_c_root / "per_sample_index.jsonl"))
    if len(records) != 540:
        raise ValueError(f"expected 540 Stage C records, found {len(records)}")
    paired = pair_records(records)
    if len(paired) != 180:
        raise ValueError(f"expected 180 locked contexts, found {len(paired)}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    context_maps = {}
    context_retention: Dict[Tuple[str, str, str, str], dict] = {}
    retention_rows = []
    for context_key, policy_records in sorted(paired.items()):
        full = policy_records[FULL_POLICY]
        region_map = build_prompt_region_map(
            tokenizer,
            full["rendered_prompt"],
            full["raw_prompt"],
            full["task"],
            full["prompt_method"],
            expected_token_ids=full["prompt_token_ids"],
        )
        context_maps[context_key] = region_map
        for policy in COMPRESSED_POLICIES:
            record = policy_records[policy]
            if record["prompt_token_ids"] != full["prompt_token_ids"] or record["raw_prompt"] != full["raw_prompt"]:
                raise ValueError(f"Stage C prompt misalignment for {context_key}/{policy}")
            trace = _load_trace(record)
            if policy == "streamingllm_strict_candidate":
                analysis = streaming_retention_trajectory(region_map, trace["cache_position_trace"])
                generation = analysis["generation_start_retention"]
                for name, detail in (generation or {}).items():
                    retention_rows.append({
                        "task": record["task"], "prompt_method": record["prompt_method"],
                        "sample_id": record["sample_id"], "policy": policy, "region": name,
                        "evidence_point": "generation_start", "trajectory_available": True,
                        "retention_ratio": detail["retention_ratio"],
                        "retention_ratio_min": detail["retention_ratio"],
                        "retention_ratio_max": detail["retention_ratio"],
                        "fully_retained": detail["fully_retained"],
                        "first_loss_step": analysis["first_region_loss_step"].get(name),
                    })
            else:
                final_positions = record["cache_diagnostics"]["final_retained_positions"]
                analysis = h2o_final_retention(region_map, final_positions)
                generation = None
                for name in region_map.grouped_tokens():
                    detail = _h2o_region_summary(analysis, name)
                    retention_rows.append({
                        "task": record["task"], "prompt_method": record["prompt_method"],
                        "sample_id": record["sample_id"], "policy": policy, "region": name,
                        "evidence_point": "final_only", "trajectory_available": False,
                        "retention_ratio": detail["retention_ratio_mean"],
                        "retention_ratio_min": detail["retention_ratio_min"],
                        "retention_ratio_max": detail["retention_ratio_max"],
                        "fully_retained": None, "first_loss_step": None,
                    })
            context_retention[(*context_key, policy)] = analysis

    invalid_records = extract_invalid_cases(records)
    invalid_cases = []
    paired_rows = []
    divergence_rows = []
    preliminary_causes = Counter()
    phase_counts = Counter()
    for record in invalid_records:
        context_key = _context_key(record)
        policy_records = paired[context_key]
        full = policy_records.get(FULL_POLICY)
        retention = context_retention.get((*context_key, str(record["policy"])), {
            "trajectory_available": False,
            "note": "full KV has no compressed retention trajectory",
        })
        invalid_cases.append(_compact_case(record, full, context_maps[context_key], retention))
        if record["policy"] not in COMPRESSED_POLICIES or full is None:
            continue
        generation = retention.get("generation_start_retention")
        cause = _preliminary_cause(record, full, generation)
        phase, phase_evidence = _phase_responsibility(record, generation)
        preliminary_causes[cause["primary_cause"]] += 1
        phase_counts[phase] += 1
        row = {
            "task": record["task"], "prompt_method": record["prompt_method"],
            "sample_id": record["sample_id"], "sample_key": record["sample_key"],
            "policy": record["policy"],
            "strict_full_output": full["raw_generated_text"],
            "compressed_output": record["raw_generated_text"],
            "strict_full_prediction": full["parsed_prediction"],
            "compressed_prediction": record["parsed_prediction"],
            "first_divergence_step": record["first_divergence_step_relative_to_strict_full"],
            "first_eviction_step": record["first_eviction_step"],
            "prefill_or_decode": phase,
            "phase_evidence": phase_evidence,
            "generation_start_region_retention": generation,
            "h2o_final_only_retention": retention if record["policy"] == "h2o_strict_candidate" else None,
            "preliminary_root_cause": cause,
            "diagnostic_confirmation_pending": True,
        }
        paired_rows.append(row)
        divergence_rows.append({
            "task": record["task"], "prompt_method": record["prompt_method"],
            "sample_id": record["sample_id"], "policy": record["policy"],
            "prompt_tokens": record["prompt_token_count"],
            "first_eviction_step": record["first_eviction_step"],
            "first_divergence_step": record["first_divergence_step_relative_to_strict_full"],
            "eviction_step_count": record["eviction_step_count"],
            "phase_assignment": phase,
            "primary_cause": cause["primary_cause"],
        })

    task_counts = defaultdict(lambda: Counter(total=0, invalid=0, parser_failure=0, null_metric=0))
    for record in records:
        key = (record["task"], record["prompt_method"], record["policy"])
        task_counts[key]["total"] += 1
        task_counts[key]["invalid"] += int(record.get("prediction_validity_status") == "parsed_but_invalid_prediction")
        task_counts[key]["parser_failure"] += int(record.get("prediction_validity_status") == "parser_failure")
        task_counts[key]["null_metric"] += int(record.get("metric_contribution") is None)
    task_rows = [
        {
            "task": key[0], "prompt_method": key[1], "policy": key[2],
            **dict(counts), "invalid_rate": counts["invalid"] / counts["total"],
        }
        for key, counts in sorted(task_counts.items())
    ]

    severity_rows = []
    ratio_counts = Counter()
    prompt_counts = Counter()
    for context_key, policy_records in sorted(paired.items()):
        full = policy_records[FULL_POLICY]
        prompt_tokens = int(full["prompt_token_count"])
        ratio = min(1.0, 48 / prompt_tokens)
        ratio_bucket = _retention_ratio_bucket(ratio)
        prompt_bucket = _prompt_bucket(prompt_tokens)
        ratio_counts[ratio_bucket] += 1
        prompt_counts[prompt_bucket] += 1
        severity_rows.append({
            "task": full["task"], "prompt_method": full["prompt_method"],
            "sample_id": full["sample_id"], "sample_key": full["sample_key"],
            "prompt_tokens": prompt_tokens, "kv_budget": 48,
            "maximum_physical_retention_ratio": ratio,
            "retention_ratio_bucket": ratio_bucket, "prompt_token_bucket": prompt_bucket,
            "strict_full_valid": full["prediction_validity_status"] not in INVALID_STATUSES,
            "streaming_invalid": policy_records[COMPRESSED_POLICIES[0]]["prediction_validity_status"] in INVALID_STATUSES,
            "h2o_invalid": policy_records[COMPRESSED_POLICIES[1]]["prediction_validity_status"] in INVALID_STATUSES,
            "streaming_eviction_steps": policy_records[COMPRESSED_POLICIES[0]]["eviction_step_count"],
            "h2o_eviction_steps": policy_records[COMPRESSED_POLICIES[1]]["eviction_step_count"],
        })

    manifest = build_diagnostic_manifest(records, per_task_method=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "invalid_output_cases.jsonl", invalid_cases)
    _write_jsonl(output_dir / "paired_case_analysis.jsonl", paired_rows)
    _write_csv(output_dir / "retention_analysis.csv", retention_rows, [
        "task", "prompt_method", "sample_id", "policy", "region", "evidence_point",
        "trajectory_available", "retention_ratio", "retention_ratio_min", "retention_ratio_max",
        "fully_retained", "first_loss_step",
    ])
    _write_csv(output_dir / "divergence_analysis.csv", divergence_rows, [
        "task", "prompt_method", "sample_id", "policy", "prompt_tokens",
        "first_eviction_step", "first_divergence_step", "eviction_step_count",
        "phase_assignment", "primary_cause",
    ])
    _write_csv(output_dir / "task_summary.csv", task_rows, [
        "task", "prompt_method", "policy", "total", "invalid", "invalid_rate",
        "parser_failure", "null_metric",
    ])
    _write_csv(output_dir / "budget48_context_severity.csv", severity_rows, list(severity_rows[0]))
    _write_json(output_dir / "diagnostic_manifest.json", manifest)

    source_after = tree_fingerprint(stage_c_root)
    if source_before["tree_sha256"] != source_after["tree_sha256"]:
        raise RuntimeError("frozen Stage C outputs changed during static diagnosis")
    source_integrity = {
        "stage_c_root": str(stage_c_root.resolve()),
        "before_tree_sha256": source_before["tree_sha256"],
        "after_tree_sha256": source_after["tree_sha256"],
        "file_count": source_before["file_count"],
        "unchanged": True,
    }
    _write_json(output_dir / "source_integrity.json", source_integrity)

    invalid_by_task = Counter(str(row["task"]) for row in invalid_records)
    invalid_by_policy = Counter(str(row["policy"]) for row in invalid_records)
    diagnosis = {
        "schema_version": 1,
        "status": "DIAGNOSIS_INCOMPLETE",
        "readiness": "DIAGNOSIS_INCOMPLETE",
        "strict_reproduction_ready": False,
        "formal_strict_names_unlocked": False,
        "stage_c_record_count": len(records),
        "locked_context_count": len(paired),
        "invalid_or_null_case_count": len(invalid_records),
        "parsed_but_invalid_count": sum(row.get("prediction_validity_status") == "parsed_but_invalid_prediction" for row in records),
        "parser_failure_count": sum(row.get("prediction_validity_status") == "parser_failure" for row in records),
        "null_metric_record_count": sum(row.get("metric_contribution") is None for row in records),
        "invalid_distribution": {
            "by_task": dict(sorted(invalid_by_task.items())),
            "by_policy": dict(sorted(invalid_by_policy.items())),
        },
        "preliminary_root_causes": dict(sorted(preliminary_causes.items())),
        "preliminary_phase_responsibility": dict(sorted(phase_counts.items())),
        "budget_48": {
            "retention_ratio_buckets": dict(ratio_counts),
            "prompt_token_buckets": dict(prompt_counts),
            "definition": "min(1, kv_budget / original prompt tokens); physical upper bound, not semantic retention",
        },
        "trace_limitations": {
            "streamingllm": "exact per-step retained positions available",
            "h2o": "Stage C has final per-layer/per-head layouts only; per-step trajectory requires diagnostic rerun",
        },
        "diagnostic_manifest": manifest,
        "source_integrity": source_integrity,
        "pending": [
            "budget sensitivity diagnostic",
            "instruction-preservation oracle",
            "prefill/decode separation diagnostic",
            "final evidence-backed root-cause reconciliation",
        ],
    }
    _write_json(output_dir / "diagnosis.json", diagnosis)

    report = [
        "# Strict KV Invalid-Output Diagnosis",
        "",
        "This is a static Stage C diagnosis. Model diagnostic confirmation is pending.",
        "",
        f"- Stage C records: {len(records)}",
        f"- Locked contexts: {len(paired)}",
        f"- Parsed-invalid records: {diagnosis['parsed_but_invalid_count']}",
        f"- Parser failures: {diagnosis['parser_failure_count']}",
        f"- Invalid/null extracted case records: {len(invalid_records)}",
        f"- Frozen source unchanged: {source_integrity['unchanged']}",
        "",
        "## Invalid distribution by task",
        "",
    ]
    report.extend(f"- {task}: {count}" for task, count in sorted(invalid_by_task.items()))
    report.extend(["", "## Invalid distribution by policy", ""])
    report.extend(f"- `{policy}`: {count}" for policy, count in sorted(invalid_by_policy.items()))
    report.extend(["", "## Budget 48 physical retention-ratio buckets", ""])
    for bucket in ["<=5%", "5%-10%", "10%-20%", "20%-40%", ">40%"]:
        report.append(f"- {bucket}: {ratio_counts[bucket]} contexts")
    report.extend([
        "",
        "## Evidence boundary",
        "",
        "- StreamingLLM generation-start and per-eviction region retention is exact from Stage C traces.",
        "- H2O Stage C region retention is final-layout-only. Generation-start and per-eviction claims remain unresolved until the diagnostic rerun.",
        "- Preliminary root causes are not final without budget, oracle, and phase-separation evidence.",
        "",
        "## Readiness",
        "",
        "`DIAGNOSIS_INCOMPLETE`. Formal strict names remain locked and `STRICT_REPRODUCTION_READY=false`.",
        "",
    ])
    (output_dir / "strict_kv_invalid_output_diagnosis.md").write_text("\n".join(report), encoding="utf-8")
    return diagnosis


def main(argv=None) -> int:
    args = parse_args(argv)
    stage_c_root = Path(args.stage_c_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    diagnosis = analyze(stage_c_root, output_dir, args.model_path)
    print(
        "status={} invalid={} output_dir={}".format(
            diagnosis["status"], diagnosis["parsed_but_invalid_count"], output_dir
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
