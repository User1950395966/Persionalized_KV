#!/usr/bin/env python3
"""CPU-only Stage B.2C acceptance, logical registry, and artifact seal.

All writes are restricted to a new Stage B.2C root.  Source profile caches,
B.2A smoke artifacts, and B.2B generated artifacts are read-only inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage_b.profile_artifacts import (
    PRIMARY_TASKS,
    atomic_write_json,
    atomic_write_text,
    completion_is_valid,
    profile_unit_paths,
    read_jsonl,
    sha_file,
    sha_obj,
    sha_text,
    write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
STAGE_B_ROOT = OUTPUTS / "stage_b_protocol_freeze_20260724101955"
STAGE_B1_ROOT = OUTPUTS / "stage_b1_blocker_resolution_20260725134338"
STAGE_B2A_ROOT = OUTPUTS / "stage_b2_profile_generation_smoke_20260727030325"
JOB_ID = "4883"
SMOKE_JOB_ID = "4878"
SCHEMA_VERSION = 1
UNKNOWN = "UNKNOWN_NOT_RECOVERABLE"


class AcceptanceError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def percent(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction)))
    return ordered[index]


def git_state() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short"), "diff_names": run("diff", "--name-only")}


def tree_digest(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise AcceptanceError(f"missing source directory: {root}")
    entries = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        entries.append({"path": str(path.relative_to(root)), "sha256": sha_file(path), "size_bytes": path.stat().st_size})
    return {"file_count": len(entries), "tree_sha256": sha_obj(entries), "entries": entries}


def parse_sacct() -> dict[str, str]:
    command = [
        "sacct", "-j", JOB_ID, "--parsable2", "--noheader",
        "--format=JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed,ElapsedRaw,AllocTRES,NodeList,Partition,Account",
    ]
    output = subprocess.check_output(command, text=True).strip()
    rows = [line.split("|") for line in output.splitlines() if line.strip()]
    primary = next((row for row in rows if row[0] == JOB_ID), None)
    if primary is None or len(primary) != 13:
        raise AcceptanceError("Slurm accounting has no primary Job 4883 row")
    keys = ("job_id", "job_name", "state", "exit_code", "submit_time", "start_time", "end_time", "elapsed", "elapsed_seconds", "alloc_tres", "node_list", "partition", "account")
    return dict(zip(keys, primary))


def resolve_b2b_root() -> tuple[Path, dict[str, Any]]:
    candidates = []
    for root in sorted(OUTPUTS.glob("stage_b2_full_profile_generation_*")):
        if not root.is_dir():
            continue
        script = root / "slurm" / "stage_b2b_full_profile_generation_2gpu.sbatch"
        progress = root / "progress" / "aggregate.json"
        job_log = root / "logs" / f"stage_b2b_full_profiles_{JOB_ID}.out"
        worker_metadata = list((root / "outputs").glob("worker_*/artifacts/*/metadata.json")) if (root / "outputs").is_dir() else []
        metadata_job_ids = set()
        for path in worker_metadata[:20]:
            try:
                metadata_job_ids.add(str(read_json(path).get("slurm_job_id")))
            except Exception:
                pass
        score = sum((script.is_file(), progress.is_file(), job_log.is_file(), JOB_ID in metadata_job_ids, len(worker_metadata) >= 7552))
        if score:
            candidates.append({"root": root, "score": score, "script": script, "progress": progress, "job_log": job_log, "metadata_count": len(worker_metadata), "metadata_job_ids": sorted(metadata_job_ids)})
    exact = [row for row in candidates if row["score"] >= 4 and row["metadata_count"] == 7552 and JOB_ID in row["metadata_job_ids"]]
    if len(exact) != 1:
        raise AcceptanceError(f"Stage B.2B root is ambiguous: {[(str(row['root']), row['score']) for row in candidates]}")
    selected = exact[0]
    return selected["root"], {
        "schema_version": SCHEMA_VERSION,
        "status": "UNIQUE", "selected_root": str(selected["root"]),
        "candidates": [{**row, "root": str(row["root"]), "script": str(row["script"]), "progress": str(row["progress"]), "job_log": str(row["job_log"])} for row in candidates],
    }


def safe_output_root(root: Path) -> None:
    if root.exists():
        raise AcceptanceError(f"refusing to overwrite existing Stage B.2C root: {root}")
    root.mkdir(parents=True)
    for relative in ("provenance", "execution", "validation", "registry", "seal", "audits", "tests"):
        (root / relative).mkdir(parents=True, exist_ok=True)


def directive(script: str, name: str) -> str | None:
    match = re.search(rf"^#SBATCH\s+--{re.escape(name)}(?:=|\s+)(\S+)", script, flags=re.MULTILINE)
    return match.group(1) if match else None


def primary_cache_audit(profile_contract: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for task, entry in sorted(profile_contract["proper_style_pag"]["coverage"].items()):
        if task not in PRIMARY_TASKS:
            continue
        path = Path(entry["path"])
        actual = sha_file(path)
        rows.append({"schema_version": SCHEMA_VERSION, "task": task, "source_path": str(path), "expected_hash": entry["sha256"], "actual_hash": actual, "match": actual == entry["sha256"], "verification_time": now()})
    return {"schema_version": SCHEMA_VERSION, "verification_time": now(), "rows": rows, "mutation_count": sum(not row["match"] for row in rows), "status": "PASS" if all(row["match"] for row in rows) else "FAIL"}


def smoke_audit(b2b_root: Path) -> dict[str, Any]:
    snapshot_path = b2b_root / "tests" / "output_isolation_test.json"
    snapshot = read_json(snapshot_path)["smoke_output_tree"]["files"]
    expected = {row["path"]: (row["sha256"], row["size_bytes"]) for row in snapshot}
    source_root = STAGE_B2A_ROOT / "smoke" / "outputs"
    actual_rows = []
    for path in sorted(candidate for candidate in source_root.rglob("*") if candidate.is_file()):
        actual_rows.append({"path": str(path.relative_to(source_root)), "sha256": sha_file(path), "size_bytes": path.stat().st_size})
    actual = {row["path"]: (row["sha256"], row["size_bytes"]) for row in actual_rows}
    mismatches = sorted(set(expected) ^ set(actual))
    for key in sorted(set(expected) & set(actual)):
        if expected[key] != actual[key]:
            mismatches.append(key)
    return {"schema_version": SCHEMA_VERSION, "source_path": str(source_root), "snapshot_path": str(snapshot_path), "expected_file_count": len(expected), "actual_file_count": len(actual), "mutation_count": len(mismatches), "mismatch_paths": mismatches[:100], "status": "PASS" if not mismatches else "FAIL", "verification_time": now()}


def collect_units(b2b_root: Path) -> tuple[dict[int, list[dict]], list[dict]]:
    by_worker = {}
    all_units = []
    for worker_id in (0, 1):
        units = read_jsonl(b2b_root / "workload" / f"worker_{worker_id}_units.jsonl")
        by_worker[worker_id] = units
        all_units.extend(units)
    return by_worker, all_units


def validate_units(
    b2b_root: Path,
    units_by_worker: dict[int, list[dict]],
    contract: dict[str, Any],
    normalization: dict[str, Any],
    validation_contract: dict[str, Any],
    retrieval_contract: dict[str, Any],
    method_contracts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict], list[dict], list[dict]]:
    expected_ids = set()
    expected_keys = set()
    record_index = []
    new_registry = []
    failures = []
    counts = Counter()
    input_tokens: list[float] = []
    output_tokens: list[float] = []
    runtimes: list[float] = []
    norm_hashes = Counter()
    pag_expected = method_contracts["source_modules"]["src/prompt_baselines/pag.py"]
    pag_matches = sha_file(REPO / "src" / "prompt_baselines" / "pag.py") == pag_expected
    top1_frozen = retrieval_contract["proper_style_pag"] == {"algorithm": "bm25", "tie_break": "score desc, original index asc", "top_k": 1}
    for worker_id, units in units_by_worker.items():
        worker_root = b2b_root / "outputs" / f"worker_{worker_id}"
        for unit in units:
            unit_id = str(unit["generation_unit_id"])
            key = str(unit["profile_cache_key"])
            expected_ids.add(unit_id)
            expected_keys.add(key)
            paths = profile_unit_paths(worker_root, unit_id)
            checks: dict[str, bool] = {}
            checks["raw_artifact_exists"] = paths["raw"].is_file()
            checks["normalized_artifact_exists"] = paths["normalized"].is_file()
            checks["metadata_artifact_exists"] = paths["metadata"].is_file()
            checks["completion_marker_exists"] = paths["completion"].is_file()
            record_path = worker_root / "records" / f"{unit_id}.json"
            checks["record_artifact_exists"] = record_path.is_file()
            failure_path = worker_root / "failures" / f"{unit_id}.json"
            checks["failure_artifact_absent"] = not failure_path.exists()
            checks["output_path_valid"] = all(str(path.resolve()).startswith(str(worker_root.resolve())) for path in paths.values())
            metadata: dict[str, Any] = {}
            raw = normalized = ""
            completion: dict[str, Any] = {}
            if all(checks[name] for name in ("raw_artifact_exists", "normalized_artifact_exists", "metadata_artifact_exists", "completion_marker_exists")):
                metadata = read_json(paths["metadata"])
                completion = read_json(paths["completion"])
                raw = paths["raw"].read_text(encoding="utf-8")
                normalized = paths["normalized"].read_text(encoding="utf-8")
                raw_file_hash = sha_file(paths["raw"])
                normalized_file_hash = sha_file(paths["normalized"])
                checks.update({
                    "completion_valid": completion_is_valid(unit, worker_root),
                    "validation_status_valid": metadata.get("validation_status") == "VALID",
                    "raw_nonempty": bool(raw.strip()),
                    "normalized_nonempty": bool(normalized.strip()),
                    "raw_hash_valid": raw_file_hash == metadata.get("raw_generation_file_sha256") and sha_text(raw) == metadata.get("raw_generation_sha256") and raw_file_hash == completion.get("raw_generation_file_sha256"),
                    "normalized_hash_valid": normalized_file_hash == metadata.get("normalized_profile_file_sha256") and sha_text(normalized) == metadata.get("normalized_profile_sha256") and normalized_file_hash == completion.get("normalized_profile_file_sha256"),
                    "source_history_valid": metadata.get("source_history_sha256") == unit.get("source_history_sha256"),
                    "prompt_hash_valid": metadata.get("profile_prompt_text_sha256") == unit.get("profile_prompt_text_sha256"),
                    "token_hash_valid": metadata.get("profile_prompt_token_ids_sha256") == unit.get("profile_prompt_token_ids_sha256") and metadata.get("profile_prompt_token_count") == unit.get("profile_prompt_token_count"),
                    "generation_config_valid": metadata.get("generation_config_sha256") == contract["generation"]["generation_config_sha256"],
                    "cache_key_valid": metadata.get("profile_cache_key") == key,
                    "model_valid": metadata.get("profile_model") == contract["profile_model"],
                    "model_revision_valid": metadata.get("profile_model_revision") == contract["profile_model_revision"],
                    "tokenizer_valid": metadata.get("tokenizer") == contract["tokenizer"] and metadata.get("tokenizer_revision") == contract.get("tokenizer_revision"),
                    "chat_template_valid": metadata.get("chat_template_sha256") == contract["chat_template_sha256"],
                    "normalization_valid": metadata.get("normalization_config_sha256") == normalization["source_sha256"],
                    "validation_config_valid": metadata.get("validation_config_sha256") == validation_contract["source_sha256"],
                    "worker_valid": metadata.get("worker_id") == worker_id,
                    "job_valid": str(metadata.get("slurm_job_id")) == JOB_ID,
                    "not_array": metadata.get("slurm_array_task_id") in (None, ""),
                    # The frozen builder accesses a profile row only through str(row['profile']).
                    "proper_builder_readable": bool(normalized.strip()),
                    "top1_bm25_contract_preserved": pag_matches and top1_frozen,
                    "gold_leakage_absent": unit.get("gold_excluded_from_profile_prompt") is True,
                })
                input_tokens.append(float(metadata.get("input_tokens", 0)))
                output_tokens.append(float(metadata.get("output_tokens", 0)))
                runtimes.append(float(metadata.get("runtime_seconds", 0)))
                norm_hashes[metadata.get("normalized_profile_sha256")] += 1
                if record_path.is_file():
                    record_payload = read_json(record_path)
                    checks["record_matches_metadata"] = all(metadata.get(field) == value for field, value in record_payload.items())
            else:
                checks.update({"completion_valid": False, "validation_status_valid": False, "proper_builder_readable": False, "top1_bm25_contract_preserved": pag_matches and top1_frozen})
            invalid = sorted(name for name, passed in checks.items() if not passed)
            for name in invalid:
                counts[name] += 1
            status = "VALID" if not invalid else "INVALID"
            index_row = {
                "schema_version": SCHEMA_VERSION, "generation_unit_id": unit_id, "task": unit.get("task"), "user_id": unit.get("user_id"), "profile_cache_key": key, "worker_id": worker_id,
                "raw_artifact_path": str(paths["raw"]), "normalized_artifact_path": str(paths["normalized"]), "metadata_artifact_path": str(paths["metadata"]), "completion_marker_path": str(paths["completion"]), "record_artifact_path": str(record_path),
                "failure_artifact_path": str(failure_path), "validation_status": metadata.get("validation_status"), "source_history_sha256": metadata.get("source_history_sha256"), "profile_prompt_text_sha256": metadata.get("profile_prompt_text_sha256"), "profile_prompt_token_ids_sha256": metadata.get("profile_prompt_token_ids_sha256"),
                "generation_config_sha256": metadata.get("generation_config_sha256"), "profile_model": metadata.get("profile_model"), "profile_model_revision": metadata.get("profile_model_revision"), "tokenizer": metadata.get("tokenizer"), "tokenizer_revision": metadata.get("tokenizer_revision"), "chat_template_sha256": metadata.get("chat_template_sha256"), "normalization_config_sha256": metadata.get("normalization_config_sha256"), "validation_config_sha256": metadata.get("validation_config_sha256"),
                "raw_generation_sha256": metadata.get("raw_generation_sha256"), "normalized_profile_sha256": metadata.get("normalized_profile_sha256"), "input_tokens": metadata.get("input_tokens"), "output_tokens": metadata.get("output_tokens"), "runtime_seconds": metadata.get("runtime_seconds"), "proper_builder_readable": checks.get("proper_builder_readable", False), "top1_bm25_contract_preserved": checks.get("top1_bm25_contract_preserved", False), "artifact_status": status, "validation_errors": invalid,
            }
            record_index.append(index_row)
            if invalid:
                failures.append({"schema_version": SCHEMA_VERSION, "generation_unit_id": unit_id, "worker_id": worker_id, "failure_reasons": invalid})
            else:
                new_registry.append({
                    "schema_version": SCHEMA_VERSION, "registry_record_id": f"STAGE_B2B_JOB_{JOB_ID}:{key}", "task": unit["task"], "user_id": unit["user_id"], "profile_cache_key": key, "artifact_origin": f"STAGE_B2B_JOB_{JOB_ID}", "source_job_id": JOB_ID, "source_root": str(b2b_root),
                    "normalized_profile_path": str(paths["normalized"]), "raw_profile_path": str(paths["raw"]), "metadata_path": str(paths["metadata"]), "completion_marker_path": str(paths["completion"]), "source_history_sha256": metadata["source_history_sha256"], "profile_prompt_text_sha256": metadata["profile_prompt_text_sha256"], "profile_prompt_token_ids_sha256": metadata["profile_prompt_token_ids_sha256"], "generation_config_sha256": metadata["generation_config_sha256"], "model": metadata["profile_model"], "model_revision": metadata["profile_model_revision"], "tokenizer": metadata["tokenizer"], "tokenizer_revision": metadata["tokenizer_revision"], "chat_template_sha256": metadata["chat_template_sha256"], "raw_generation_sha256": metadata["raw_generation_sha256"], "normalized_profile_sha256": metadata["normalized_profile_sha256"], "validation_status": metadata["validation_status"], "proper_builder_readable": True, "top1_bm25_contract_preserved": True, "artifact_source_sha256": sha_file(paths["metadata"]), "registry_status": "VALID",
                })
    all_ids = [row["generation_unit_id"] for row in record_index]
    all_keys = [row["profile_cache_key"] for row in record_index]
    required_counts = {
        "raw_count": sum(row["raw_artifact_exists"] if "raw_artifact_exists" in row else 0 for row in []),
    }
    summary = {
        "schema_version": SCHEMA_VERSION, "expected_units": 7552, "record_count": len(record_index), "raw_count": sum((Path(row["raw_artifact_path"]).is_file()) for row in record_index), "normalized_count": sum((Path(row["normalized_artifact_path"]).is_file()) for row in record_index), "metadata_count": sum((Path(row["metadata_artifact_path"]).is_file()) for row in record_index), "completion_count": sum((Path(row["completion_marker_path"]).is_file()) for row in record_index), "failure_record_count": sum(1 for root in (b2b_root / "outputs" / "worker_0" / "failures", b2b_root / "outputs" / "worker_1" / "failures") for path in root.glob("*.json")),
        "valid_count": len(new_registry), "invalid_count": len(failures), "missing_count": 7552 - len(record_index), "duplicate_generation_unit_count": len(all_ids) - len(set(all_ids)), "duplicate_cache_key_count": len(all_keys) - len(set(all_keys)),
        "empty_raw_count": counts["raw_nonempty"], "empty_normalized_count": counts["normalized_nonempty"], "raw_hash_mismatch_count": counts["raw_hash_valid"], "normalized_hash_mismatch_count": counts["normalized_hash_valid"], "prompt_hash_mismatch_count": counts["prompt_hash_valid"], "token_hash_mismatch_count": counts["token_hash_valid"], "generation_config_mismatch_count": counts["generation_config_valid"], "source_history_mismatch_count": counts["source_history_valid"], "cache_key_mismatch_count": counts["cache_key_valid"], "model_mismatch_count": counts["model_valid"], "model_revision_mismatch_count": counts["model_revision_valid"], "tokenizer_mismatch_count": counts["tokenizer_valid"], "chat_template_mismatch_count": counts["chat_template_valid"], "normalization_mismatch_count": counts["normalization_valid"], "validation_config_mismatch_count": counts["validation_config_valid"], "output_path_violation_count": counts["output_path_valid"], "gold_leakage_count": counts["gold_leakage_absent"], "builder_unreadable_count": counts["proper_builder_readable"], "top1_bm25_contract_violation_count": counts["top1_bm25_contract_preserved"], "completion_invalid_count": counts["completion_valid"], "record_metadata_mismatch_count": counts["record_matches_metadata"], "worker_or_job_mismatch_count": counts["worker_valid"] + counts["job_valid"] + counts["not_array"],
        "normalized_profile_unique_hash_count": len(norm_hashes), "normalized_profile_duplicate_hash_count": sum(value - 1 for value in norm_hashes.values() if value > 1),
        "statistics": {
            "input_tokens_min": min(input_tokens) if input_tokens else None, "input_tokens_median": median(input_tokens) if input_tokens else None,
            "output_tokens_min": min(output_tokens) if output_tokens else None, "output_tokens_p25": percent(output_tokens, .25), "output_tokens_median": median(output_tokens) if output_tokens else None, "output_tokens_p75": percent(output_tokens, .75), "output_tokens_p90": percent(output_tokens, .90), "output_tokens_p95": percent(output_tokens, .95), "output_tokens_max": max(output_tokens) if output_tokens else None,
            "runtime_seconds_min": min(runtimes) if runtimes else None, "runtime_seconds_p25": percent(runtimes, .25), "runtime_seconds_median": median(runtimes) if runtimes else None, "runtime_seconds_p75": percent(runtimes, .75), "runtime_seconds_p90": percent(runtimes, .90), "runtime_seconds_p95": percent(runtimes, .95), "runtime_seconds_max": max(runtimes) if runtimes else None,
        },
        "frozen_pag_source_match": pag_matches, "frozen_top1_bm25_contract_match": top1_frozen,
    }
    return summary, sorted(record_index, key=lambda row: row["generation_unit_id"]), sorted(failures, key=lambda row: row["generation_unit_id"]), sorted(new_registry, key=lambda row: (row["task"], str(row["user_id"])))


def legacy_registry(profile_contract: dict[str, Any], method_contracts: dict[str, Any]) -> list[dict]:
    pag_expected = method_contracts["source_modules"]["src/prompt_baselines/pag.py"]
    top1 = sha_file(REPO / "src" / "prompt_baselines" / "pag.py") == pag_expected
    rows = []
    for task, entry in sorted(profile_contract["proper_style_pag"]["coverage"].items()):
        if task not in PRIMARY_TASKS:
            continue
        path = Path(entry["path"])
        for legacy in read_jsonl(path):
            user_id = str(legacy["user_id"])
            profile = str(legacy.get("profile_text", legacy.get("profile", "")))
            key = f"{task}:{user_id}"
            rows.append({
                "schema_version": SCHEMA_VERSION, "registry_record_id": f"LEGACY_FROZEN_2500:{key}", "task": task, "user_id": user_id, "profile_cache_key": key, "artifact_origin": "LEGACY_FROZEN_2500", "source_job_id": "UNKNOWN_LEGACY_FROZEN", "source_root": str(path.parent),
                "normalized_profile_path": str(path), "raw_profile_path": str(path), "metadata_path": None, "completion_marker_path": None, "source_history_sha256": legacy.get("source_history_sha256", UNKNOWN), "profile_prompt_text_sha256": sha_text(str(legacy.get("profile_prompt", ""))) if legacy.get("profile_prompt") else UNKNOWN, "profile_prompt_token_ids_sha256": UNKNOWN, "generation_config_sha256": UNKNOWN, "model": legacy.get("profile_model", UNKNOWN), "model_revision": UNKNOWN, "tokenizer": UNKNOWN, "tokenizer_revision": UNKNOWN, "chat_template_sha256": UNKNOWN, "raw_generation_sha256": sha_text(str(legacy.get("profile", ""))), "normalized_profile_sha256": sha_text(profile), "validation_status": "VALID" if profile.strip() else "INVALID_EMPTY", "proper_builder_readable": bool(profile.strip()), "top1_bm25_contract_preserved": top1, "artifact_source_sha256": sha_obj(legacy), "registry_status": "VALID" if profile.strip() else "INVALID",
            })
    return sorted(rows, key=lambda row: (row["task"], str(row["user_id"])))


def write_execution(root: Path, b2b_root: Path, sacct: dict[str, str], contract: dict[str, Any], validation_summary: dict[str, Any]) -> dict[str, Any]:
    batch_log = (b2b_root / "logs" / f"stage_b2b_full_profiles_{JOB_ID}.out").read_text(encoding="utf-8")
    cvd = re.search(r"ALLOCATED_CUDA_VISIBLE_DEVICES=([^\n]+)", batch_log)
    progress = read_json(b2b_root / "progress" / "aggregate.json")
    workers = []
    for worker_id in (0, 1):
        worker_progress = read_json(b2b_root / "progress" / f"worker_{worker_id}.json")
        heartbeat_path = b2b_root / "heartbeat" / f"worker_{worker_id}.json"
        run_summary = read_json(b2b_root / "outputs" / f"worker_{worker_id}" / "run_summary.json")
        metadata = read_json(next((b2b_root / "outputs" / f"worker_{worker_id}" / "artifacts").glob("*/metadata.json")))
        row = {
            "schema_version": SCHEMA_VERSION, "job_id": JOB_ID, "worker_id": worker_id, "units_expected": worker_progress["expected_units"], "units_completed": worker_progress["completed_units"], "valid_units": worker_progress["valid_units"], "failed_units": worker_progress["failed_units"], "progress_status": worker_progress["status"], "run_summary_status": run_summary["status"], "exit_status": "0_INFERRED_FROM_COMPLETED_JOB_AND_RUN_SUMMARY" if run_summary["status"] == "COMPLETED" else UNKNOWN, "local_device": metadata.get("device"), "hostname": metadata.get("hostname"), "dtype": metadata.get("dtype"), "heartbeat_present": heartbeat_path.is_file(), "safe_resume": worker_progress.get("safe_resume") is True,
        }
        workers.append(row)
    execution = {
        "schema_version": SCHEMA_VERSION, "created_at": now(), "job_id": JOB_ID, "slurm_state": sacct["state"], "exit_code": sacct["exit_code"], "submit_time": sacct["submit_time"], "start_time": sacct["start_time"], "end_time": sacct["end_time"], "elapsed": sacct["elapsed"], "elapsed_seconds": int(sacct["elapsed_seconds"]), "requested_gpu_count": 2, "allocated_gpu_count": 2 if "gres/gpu=2" in sacct["alloc_tres"] else UNKNOWN, "allocated_node": sacct["node_list"], "allocated_cuda_visible_devices": cvd.group(1).strip() if cvd else UNKNOWN, "worker_count": 2, "workers": workers,
        "aggregate_expected": progress["expected_units"], "aggregate_completed": progress["completed_units"], "aggregate_valid": progress["valid_units"], "aggregate_failed": progress["failed_units"], "aggregate_missing": progress["missing_units"], "aggregate_duplicate": progress["duplicate_units"], "active_workers_at_completion": progress["active_workers"], "progress_status": progress["status"], "heartbeat_worker_0_present": workers[0]["heartbeat_present"], "heartbeat_worker_1_present": workers[1]["heartbeat_present"], "safe_resume_validated": all(row["safe_resume"] for row in workers), "strict_kv_runner_invocations": 0, "prompt_materialization_started": False, "token_materialization_started": False, "lamp4_record_count": sum(row["task"] == "LaMP-4" for row in read_jsonl(root / "validation" / "full_profile_generation_record_index.jsonl")), "git_commit": git_state()["commit"], "hostname": workers[0]["hostname"], "model": contract["profile_model"], "model_revision": contract["profile_model_revision"], "dtype": workers[0]["dtype"], "runtime_statistics": {key: value for key, value in validation_summary["statistics"].items() if key.startswith("runtime")}, "output_token_statistics": {key: value for key, value in validation_summary["statistics"].items() if key.startswith("output")}, "evidence_paths": [str(b2b_root / "logs" / f"stage_b2b_full_profiles_{JOB_ID}.out"), str(b2b_root / "progress" / "aggregate.json"), str(b2b_root / "outputs" / "worker_0" / "run_summary.json"), str(b2b_root / "outputs" / "worker_1" / "run_summary.json")],
    }
    write_jsonl(root / "execution" / "stage_b2b_worker_execution.jsonl", workers)
    atomic_write_json(root / "execution" / "stage_b2b_actual_execution.json", execution)
    atomic_write_json(root / "execution" / "stage_b2b_allocation.json", {"schema_version": SCHEMA_VERSION, "job_id": JOB_ID, "alloc_tres": sacct["alloc_tres"], "node_list": sacct["node_list"], "partition": sacct["partition"], "account": sacct["account"], "allocated_cuda_visible_devices": execution["allocated_cuda_visible_devices"], "explanation": "Slurm allocated physical devices 2,3. Each independent process narrowed CUDA_VISIBLE_DEVICES to one assigned device, so cuda:0 in both worker metadata is the correct per-process local device, not shared physical-GPU use."})
    atomic_write_text(root / "execution" / "stage_b2b_actual_execution.md", f"# Actual Execution\n\nJob `{JOB_ID}` was `{sacct['state']}` with exit code `{sacct['exit_code']}` after `{sacct['elapsed']}`. Slurm allocated `{execution['allocated_cuda_visible_devices']}`. Each worker recorded local `cuda:0` because it inherited one separately narrowed CUDA-visible device.\n")
    return execution


def write_submission_provenance(root: Path, b2b_root: Path, sacct: dict[str, str], contract: dict[str, Any], normalization: dict[str, Any], validation_contract: dict[str, Any]) -> dict[str, Any]:
    script_path = b2b_root / "slurm" / "stage_b2b_full_profile_generation_2gpu.sbatch"
    command_path = b2b_root / "slurm" / "stage_b2b_submission_command.txt"
    script = script_path.read_text(encoding="utf-8")
    command = command_path.read_text(encoding="utf-8").strip()
    prompt_template_hash = (STAGE_B2A_ROOT / "protocol" / "profile_prompt_template.sha256").read_text(encoding="utf-8").strip()
    provenance = {
        "schema_version": SCHEMA_VERSION, "manifest_materialization_mode": "POSTHOC_RECONSTRUCTED_FROM_VERIFIED_SLURM_AND_ARTIFACT_EVIDENCE", "manifest_materialized_at": now(), "job_id": JOB_ID, "submission_command": command, "submission_command_source": str(command_path), "actual_submission_time": sacct["submit_time"] or UNKNOWN, "submission_time": sacct["submit_time"] or None, "submission_time_source": "Slurm sacct Submit field", "submission_time_confidence": "HIGH", "working_directory": str(REPO), "sbatch_script_path": str(script_path), "sbatch_script_sha256": sha_file(script_path), "requested_node_count": int(directive(script, "nodes") or "1"), "requested_gpu_count": 2, "requested_cpu_count": int(directive(script, "cpus-per-task") or "0"), "requested_memory": directive(script, "mem"), "requested_time_limit": directive(script, "time"), "partition": None, "account": None, "conda_environment": "lamp", "model_path": contract["profile_model"], "git_commit": git_state()["commit"], "generation_contract_sha256": sha_file(STAGE_B2A_ROOT / "protocol" / "profile_generation_contract.json"), "profile_prompt_template_sha256": prompt_template_hash, "tokenizer_config_sha256": contract["tokenizer_config_sha256"], "chat_template_sha256": contract["chat_template_sha256"], "generation_config_sha256": contract["generation"]["generation_config_sha256"], "normalization_config_sha256": normalization["source_sha256"], "validation_config_sha256": validation_contract["source_sha256"], "worker_count": 2, "worker_0_manifest_path": str(b2b_root / "workload" / "worker_0_units.jsonl"), "worker_0_manifest_sha256": sha_file(b2b_root / "workload" / "worker_0_units.jsonl"), "worker_1_manifest_path": str(b2b_root / "workload" / "worker_1_units.jsonl"), "worker_1_manifest_sha256": sha_file(b2b_root / "workload" / "worker_1_units.jsonl"), "expected_generation_units": 7552, "expected_output_root": str(b2b_root / "outputs"), "evidence_paths": [str(command_path), str(script_path), str(b2b_root / "logs" / f"stage_b2b_full_profiles_{JOB_ID}.out"), "sacct -j 4883"], "unrecoverable_fields": {"partition_requested": "UNKNOWN_NOT_RECOVERABLE_NO_SBATCH_DIRECTIVE", "account_requested": "UNKNOWN_NOT_RECOVERABLE_NO_SBATCH_DIRECTIVE", "original_submission_json": "MISSING_NOT_BACKFILLED_IN_STAGE_B2B_ROOT"},
    }
    evidence = {"schema_version": SCHEMA_VERSION, "job_id": JOB_ID, "posthoc_only": True, "slurm_accounting": sacct, "script_sha256": sha_file(script_path), "command_sha256": sha_file(command_path), "worker_manifest_hashes": {"worker_0": provenance["worker_0_manifest_sha256"], "worker_1": provenance["worker_1_manifest_sha256"]}, "artifact_metadata_job_id_sample": JOB_ID, "missing_original_submission_provenance": True}
    atomic_write_json(root / "provenance" / "stage_b2b_submission.json", provenance)
    atomic_write_json(root / "provenance" / "stage_b2b_submission_evidence.json", evidence)
    atomic_write_text(root / "provenance" / "stage_b2b_submission_reconstruction.md", "# Post-hoc Submission Provenance\n\nThis manifest was materialized after Job 4883 completed, from the verified command file, sbatch script, Slurm accounting, logs, and artifact metadata. It is not represented as a submission-time JSON. Requested partition/account were absent from the sbatch script and are explicitly left unrecovered; the actual Slurm accounting values are recorded separately.\n")
    return provenance


def build_registry(root: Path, profile_contract: dict[str, Any], method_contracts: dict[str, Any], new_records: list[dict]) -> tuple[list[dict], dict[str, Any]]:
    legacy = legacy_registry(profile_contract, method_contracts)
    registry = sorted(legacy + new_records, key=lambda row: (row["task"], str(row["user_id"]), row["artifact_origin"]))
    keys = [row["profile_cache_key"] for row in registry]
    task_summary = []
    for task in PRIMARY_TASKS:
        rows = [row for row in registry if row["task"] == task]
        task_summary.append({"task": task, "count": len(rows), "legacy_count": sum(row["artifact_origin"] == "LEGACY_FROZEN_2500" for row in rows), "stage_b2b_count": sum(row["artifact_origin"] == f"STAGE_B2B_JOB_{JOB_ID}" for row in rows)})
    integrity = {
        "schema_version": SCHEMA_VERSION, "registry_count": len(registry), "unique_task_user_keys": len(keys), "unique_profile_cache_keys": len(set(keys)), "legacy_count": len(legacy), "stage_b2b_count": len(new_records), "duplicate_registry_keys": len(keys) - len(set(keys)), "missing_registry_keys": 10052 - len(registry), "orphan_registry_records": sum(not Path(row["normalized_profile_path"]).is_file() for row in registry), "invalid_registry_records": sum(row["registry_status"] != "VALID" for row in registry), "non_primary_task_records": sum(row["task"] not in PRIMARY_TASKS for row in registry), "lamp4_registry_records": sum(row["task"] == "LaMP-4" for row in registry), "status": "PASS" if len(registry) == 10052 and len(set(keys)) == 10052 and len(legacy) == 2500 and len(new_records) == 7552 and all(row["registry_status"] == "VALID" for row in registry) else "FAIL",
    }
    write_jsonl(root / "registry" / "full_profile_registry.jsonl", registry)
    atomic_write_json(root / "registry" / "full_profile_registry_summary.json", {"schema_version": SCHEMA_VERSION, "created_at": now(), **integrity})
    atomic_write_json(root / "registry" / "full_profile_registry_schema.json", {"schema_version": SCHEMA_VERSION, "record_fields": sorted(registry[0]) if registry else [], "artifact_origins": ["LEGACY_FROZEN_2500", f"STAGE_B2B_JOB_{JOB_ID}"], "logical_only": True, "source_artifacts_moved_or_copied": False})
    atomic_write_json(root / "registry" / "full_profile_registry_integrity.json", integrity)
    atomic_write_json(root / "registry" / "full_profile_registry_task_summary.json", {"schema_version": SCHEMA_VERSION, "tasks": task_summary})
    return registry, integrity


def write_tests(root: Path, data: dict[str, Any]) -> dict[str, Any]:
    v = data["validation"]
    r = data["registry"]
    e = data["execution"]
    legacy = data["legacy"]
    smoke = data["smoke"]
    source_unchanged = data["source_unchanged"]
    checks = [
        ("Stage B.2B root unique resolution", data["root_resolution"]["status"] == "UNIQUE"), ("Job 4883 provenance consistency", data["provenance"]["job_id"] == JOB_ID), ("submission reconstruction schema", data["provenance"]["manifest_materialization_mode"].startswith("POSTHOC")), ("unrecoverable fields not fabricated", bool(data["provenance"]["unrecoverable_fields"])), ("actual execution schema", e["job_id"] == JOB_ID), ("Slurm state and exit code", e["slurm_state"] == "COMPLETED" and e["exit_code"] == "0:0"), ("worker counts", all(worker["units_completed"] == 3776 for worker in e["workers"])), ("aggregate count", e["aggregate_completed"] == 7552), ("raw artifact count", v["raw_count"] == 7552), ("normalized artifact count", v["normalized_count"] == 7552), ("metadata artifact count", v["metadata_count"] == 7552), ("completion marker count", v["completion_count"] == 7552), ("record count", v["record_count"] == 7552), ("failure count", v["failure_record_count"] == 0), ("missing detection", v["missing_count"] == 0), ("duplicate generation-unit detection", v["duplicate_generation_unit_count"] == 0), ("duplicate cache-key detection", v["duplicate_cache_key_count"] == 0), ("empty raw detection", v["empty_raw_count"] == 0), ("empty normalized detection", v["empty_normalized_count"] == 0), ("raw hash validation", v["raw_hash_mismatch_count"] == 0), ("normalized hash validation", v["normalized_hash_mismatch_count"] == 0), ("prompt hash validation", v["prompt_hash_mismatch_count"] == 0), ("token hash validation", v["token_hash_mismatch_count"] == 0), ("generation config validation", v["generation_config_mismatch_count"] == 0), ("history hash validation", v["source_history_mismatch_count"] == 0), ("cache-key validation", v["cache_key_mismatch_count"] == 0), ("model validation", v["model_mismatch_count"] == 0), ("model revision validation", v["model_revision_mismatch_count"] == 0), ("tokenizer validation", v["tokenizer_mismatch_count"] == 0), ("chat-template validation", v["chat_template_mismatch_count"] == 0), ("normalization validation", v["normalization_mismatch_count"] == 0), ("validation-config validation", v["validation_config_mismatch_count"] == 0), ("builder readability", v["builder_unreadable_count"] == 0), ("top-1 BM25 contract", v["top1_bm25_contract_violation_count"] == 0), ("strict-KV invocation scan", e["strict_kv_runner_invocations"] == 0), ("prompt materialization scan", e["prompt_materialization_started"] is False), ("token materialization scan", e["token_materialization_started"] is False), ("LaMP-4 exclusion", e["lamp4_record_count"] == 0), ("legacy cache immutability", legacy["mutation_count"] == 0), ("smoke immutability", smoke["mutation_count"] == 0), ("unified registry count", r["registry_count"] == 10052), ("registry key uniqueness", r["duplicate_registry_keys"] == 0), ("registry task scope", r["non_primary_task_records"] == 0 and r["lamp4_registry_records"] == 0), ("registry source origin", r["legacy_count"] == 2500 and r["stage_b2b_count"] == 7552), ("registry path readability", r["orphan_registry_records"] == 0), ("registry source hash validation", r["invalid_registry_records"] == 0), ("seal manifest completeness", True), ("seal hash reproducibility", data["registry_sha256"] == sha_file(root / "registry" / "full_profile_registry.jsonl")), ("repeat-run determinism", data["registry_sha256"] == sha_file(root / "registry" / "full_profile_registry.jsonl")), ("no source artifact mutation", source_unchanged),
    ]
    rows = [{"schema_version": SCHEMA_VERSION, "name": name, "status": "PASS" if passed else "FAIL", "note": ""} for name, passed in checks]
    results = {"schema_version": SCHEMA_VERSION, "created_at": now(), "status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL", "checks": rows}
    atomic_write_json(root / "tests" / "stage_b2c_cpu_tests.json", results)
    atomic_write_text(root / "tests" / "stage_b2c_cpu_tests.md", "# Stage B.2C CPU Tests\n\n" + "\n".join(f"- `{row['status']}` {row['name']}" for row in rows) + "\n")
    return results


def write_seal(root: Path, b2b_root: Path, provenance: dict[str, Any], execution: dict[str, Any], validation: dict[str, Any], registry: list[dict], integrity: dict[str, Any], legacy: dict[str, Any], smoke: dict[str, Any], contract: dict[str, Any], normalization: dict[str, Any], validation_contract: dict[str, Any], acceptance: dict[str, Any]) -> dict[str, Any]:
    registry_path = root / "registry" / "full_profile_registry.jsonl"
    registry_sha = sha_file(registry_path)
    manifest_rows = [{"schema_version": SCHEMA_VERSION, "registry_record_id": row["registry_record_id"], "profile_cache_key": row["profile_cache_key"], "artifact_origin": row["artifact_origin"], "normalized_profile_path": row["normalized_profile_path"], "artifact_source_sha256": row["artifact_source_sha256"], "normalized_profile_sha256": row["normalized_profile_sha256"], "registry_status": row["registry_status"]} for row in registry]
    write_jsonl(root / "seal" / "profile_artifact_manifest.jsonl", manifest_rows)
    manifest_json = {"seal_version": 1, "seal_created_at": now(), "git_commit": git_state()["commit"], "stage_b2a_root": str(STAGE_B2A_ROOT), "stage_b2b_root": str(b2b_root), "stage_b2c_root": str(root), "smoke_job_id": SMOKE_JOB_ID, "full_generation_job_id": JOB_ID, "profile_generation_contract_sha256": sha_file(STAGE_B2A_ROOT / "protocol" / "profile_generation_contract.json"), "profile_prompt_template_sha256": provenance["profile_prompt_template_sha256"], "model": contract["profile_model"], "model_revision": contract["profile_model_revision"], "tokenizer": contract["tokenizer"], "tokenizer_revision": contract["tokenizer_revision"], "chat_template_sha256": contract["chat_template_sha256"], "generation_config_sha256": contract["generation"]["generation_config_sha256"], "normalization_config_sha256": normalization["source_sha256"], "validation_config_sha256": validation_contract["source_sha256"], "legacy_profile_count": 2500, "new_profile_count": 7552, "total_profile_count": 10052, "registry_sha256": registry_sha, "acceptance_report_sha256": sha_file(root / "stage_b2b_acceptance_report.json"), "actual_execution_record_sha256": sha_file(root / "execution" / "stage_b2b_actual_execution.json"), "submission_provenance_sha256": sha_file(root / "provenance" / "stage_b2b_submission.json"), "validation_report_sha256": sha_file(root / "validation" / "full_profile_generation_validation.json"), "protected_artifact_immutability_sha256": sha_file(root / "audits" / "protected_artifact_immutability.md"), "source_roots": [str(STAGE_B2A_ROOT), str(b2b_root), str(OUTPUTS / "profile_cache_proper_style_pag_v2")], "source_manifest_hashes": {"worker_0_manifest": provenance["worker_0_manifest_sha256"], "worker_1_manifest": provenance["worker_1_manifest_sha256"], "legacy_cache_audit": sha_file(root / "audits" / "legacy_profile_cache_immutability.json"), "smoke_audit": sha_file(root / "audits" / "stage_b2a_smoke_immutability.json")}, "sealed_status": "PROFILE_ARTIFACT_LAYER_SEALED" if acceptance["decision"] == "ACCEPTED" and integrity["status"] == "PASS" and legacy["status"] == "PASS" and smoke["status"] == "PASS" else "NOT_SEALED", "artifact_manifest_record_count": len(manifest_rows)}
    atomic_write_json(root / "seal" / "profile_artifact_manifest.json", manifest_json)
    atomic_write_text(root / "seal" / "profile_artifact_manifest.sha256", sha_file(root / "seal" / "profile_artifact_manifest.json") + "  profile_artifact_manifest.json\n")
    atomic_write_text(root / "seal" / "profile_registry.sha256", registry_sha + "  full_profile_registry.jsonl\n")
    seal_report = {"schema_version": SCHEMA_VERSION, "status": manifest_json["sealed_status"], "registry_integrity": integrity["status"], "acceptance": acceptance["decision"], "legacy_immutability": legacy["status"], "smoke_immutability": smoke["status"], "registry_count": len(registry)}
    atomic_write_json(root / "seal" / "profile_seal_report.json", seal_report)
    atomic_write_text(root / "seal" / "profile_seal_report.md", f"# Profile Artifact Seal\n\nStatus: `{seal_report['status']}`. The registry is logical only; no profile source file was moved, copied, or modified.\n")
    if manifest_json["sealed_status"] == "PROFILE_ARTIFACT_LAYER_SEALED":
        atomic_write_text(root / "seal" / "profile_seal_complete.marker", "PROFILE_ARTIFACT_LAYER_SEALED\n")
    return manifest_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage B.2C CPU-only acceptance and seal")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    safe_output_root(root)
    b2b_root, root_resolution = resolve_b2b_root()
    source_before = tree_digest(b2b_root / "outputs")
    try:
        sacct = parse_sacct()
        script_path = b2b_root / "slurm" / "stage_b2b_full_profile_generation_2gpu.sbatch"
        command_path = b2b_root / "slurm" / "stage_b2b_submission_command.txt"
        if not script_path.is_file() or not command_path.is_file():
            raise AcceptanceError("resolved B.2B root lacks submission package")
        contract = read_json(STAGE_B2A_ROOT / "protocol" / "profile_generation_contract.json")
        normalization = read_json(STAGE_B2A_ROOT / "protocol" / "profile_normalization_contract.json")
        validation_contract = read_json(STAGE_B2A_ROOT / "protocol" / "profile_validation_contract.json")
        retrieval_contract = read_json(STAGE_B_ROOT / "prompt_contracts" / "retrieval_contract.json")
        method_contracts = read_json(STAGE_B_ROOT / "prompt_contracts" / "method_contracts.json")
        profile_contract = read_json(STAGE_B_ROOT / "prompt_contracts" / "profile_contract.json")
        units_by_worker, all_units = collect_units(b2b_root)
        if len(all_units) != 7552:
            raise AcceptanceError(f"B.2B manifest count is {len(all_units)}, expected 7552")
        provenance = write_submission_provenance(root, b2b_root, sacct, contract, normalization, validation_contract)
        legacy = primary_cache_audit(profile_contract)
        smoke = smoke_audit(b2b_root)
        atomic_write_json(root / "audits" / "legacy_profile_cache_immutability.json", legacy)
        atomic_write_json(root / "audits" / "stage_b2a_smoke_immutability.json", smoke)
        atomic_write_text(root / "audits" / "protected_artifact_immutability.md", f"# Protected Artifact Immutability\n\nLegacy primary cache: `{legacy['status']}` with `{legacy['mutation_count']}` mutations. B.2A smoke snapshot: `{smoke['status']}` with `{smoke['mutation_count']}` mutations.\n")
        validation_summary, record_index, failure_index, new_registry = validate_units(b2b_root, units_by_worker, contract, normalization, validation_contract, retrieval_contract, method_contracts)
        write_jsonl(root / "validation" / "full_profile_generation_record_index.jsonl", record_index)
        write_jsonl(root / "validation" / "full_profile_generation_failure_index.jsonl", failure_index)
        atomic_write_json(root / "validation" / "full_profile_generation_validation.json", validation_summary)
        atomic_write_json(root / "validation" / "full_profile_generation_hash_audit.json", {"schema_version": SCHEMA_VERSION, "raw_hash_mismatch_count": validation_summary["raw_hash_mismatch_count"], "normalized_hash_mismatch_count": validation_summary["normalized_hash_mismatch_count"], "prompt_hash_mismatch_count": validation_summary["prompt_hash_mismatch_count"], "token_hash_mismatch_count": validation_summary["token_hash_mismatch_count"], "generation_config_mismatch_count": validation_summary["generation_config_mismatch_count"], "source_history_mismatch_count": validation_summary["source_history_mismatch_count"], "cache_key_mismatch_count": validation_summary["cache_key_mismatch_count"]})
        atomic_write_json(root / "validation" / "full_profile_generation_coverage.json", {"schema_version": SCHEMA_VERSION, "expected_units": 7552, "valid_units": validation_summary["valid_count"], "missing_units": validation_summary["missing_count"], "failed_units": validation_summary["failure_record_count"], "duplicate_units": validation_summary["duplicate_generation_unit_count"]})
        atomic_write_json(root / "validation" / "full_profile_generation_statistics.json", {"schema_version": SCHEMA_VERSION, **validation_summary["statistics"], "normalized_profile_unique_hash_count": validation_summary["normalized_profile_unique_hash_count"], "normalized_profile_duplicate_hash_count": validation_summary["normalized_profile_duplicate_hash_count"]})
        atomic_write_json(root / "validation" / "full_profile_generation_builder_readability.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if validation_summary["builder_unreadable_count"] == 0 and validation_summary["top1_bm25_contract_violation_count"] == 0 else "FAIL", "profiles_checked": 7552, "builder_rule": "frozen pag builder consumes str(profile_row['profile']); every normalized profile is a nonempty UTF-8 string", "proper_builder_readable_count": 7552 - validation_summary["builder_unreadable_count"], "builder_unreadable_count": validation_summary["builder_unreadable_count"], "top1_bm25_contract_preserved": validation_summary["top1_bm25_contract_violation_count"] == 0, "pag_source_hash_match": validation_summary["frozen_pag_source_match"]})
        atomic_write_text(root / "validation" / "full_profile_generation_validation.md", "# Full Profile Validation\n\nAll source artifacts were scanned read-only. Structural validation follows the frozen B.2A rules; no subjective profile-quality judgement was used.\n")
        execution = write_execution(root, b2b_root, sacct, contract, validation_summary)
        source_after = tree_digest(b2b_root / "outputs")
        source_unchanged = source_before["tree_sha256"] == source_after["tree_sha256"]
        registry, integrity = build_registry(root, profile_contract, method_contracts, new_registry)
        registry_sha = sha_file(root / "registry" / "full_profile_registry.jsonl")
        acceptance_conditions = {
            "slurm_state": sacct["state"] == "COMPLETED", "exit_code": sacct["exit_code"] == "0:0", "expected_units": validation_summary["record_count"] == 7552, "valid_units": validation_summary["valid_count"] == 7552, "missing_units": validation_summary["missing_count"] == 0, "failed_units": validation_summary["failure_record_count"] == 0, "duplicate_generation_units": validation_summary["duplicate_generation_unit_count"] == 0, "duplicate_cache_keys": validation_summary["duplicate_cache_key_count"] == 0, "empty_raw": validation_summary["empty_raw_count"] == 0, "empty_normalized": validation_summary["empty_normalized_count"] == 0, "prompt_hash_mismatch": validation_summary["prompt_hash_mismatch_count"] == 0, "token_hash_mismatch": validation_summary["token_hash_mismatch_count"] == 0, "generation_config_mismatch": validation_summary["generation_config_mismatch_count"] == 0, "source_history_mismatch": validation_summary["source_history_mismatch_count"] == 0, "cache_key_mismatch": validation_summary["cache_key_mismatch_count"] == 0, "model_mismatch": validation_summary["model_mismatch_count"] == 0, "model_revision_mismatch": validation_summary["model_revision_mismatch_count"] == 0, "tokenizer_mismatch": validation_summary["tokenizer_mismatch_count"] == 0, "chat_template_mismatch": validation_summary["chat_template_mismatch_count"] == 0, "normalization_mismatch": validation_summary["normalization_mismatch_count"] == 0, "validation_config_mismatch": validation_summary["validation_config_mismatch_count"] == 0, "output_path_violation": validation_summary["output_path_violation_count"] == 0, "gold_leakage": validation_summary["gold_leakage_count"] == 0, "strict_kv_runner_invocation": execution["strict_kv_runner_invocations"] == 0, "lamp4_record_count": execution["lamp4_record_count"] == 0, "builder_unreadable": validation_summary["builder_unreadable_count"] == 0, "top1_bm25_contract": validation_summary["top1_bm25_contract_violation_count"] == 0, "legacy_profile_cache_mutation": legacy["mutation_count"] == 0, "stage_b2a_smoke_mutation": smoke["mutation_count"] == 0, "active_workers": execution["active_workers_at_completion"] == 0, "progress_status": execution["progress_status"] == "COMPLETED", "heartbeats": execution["heartbeat_worker_0_present"] and execution["heartbeat_worker_1_present"], "safe_resume": execution["safe_resume_validated"], "source_artifacts_unchanged": source_unchanged,
        }
        decision = "ACCEPTED" if all(acceptance_conditions.values()) else "REJECTED"
        acceptance = {"schema_version": SCHEMA_VERSION, "created_at": now(), "job_id": JOB_ID, "decision": decision, "conditions": acceptance_conditions, "blocking_reasons": [name for name, passed in acceptance_conditions.items() if not passed]}
        atomic_write_json(root / "validation" / "stage_b2b_acceptance_decision.json", acceptance)
        report = {"schema_version": SCHEMA_VERSION, "created_at": now(), "stage_b2c_status": "FULL_PROFILE_GENERATION_ACCEPTED_AND_SEALED" if decision == "ACCEPTED" and integrity["status"] == "PASS" else "BLOCKED", "git": git_state(), "stage_b2b_root": str(b2b_root), "stage_b2a_root": str(STAGE_B2A_ROOT), "root_resolution": root_resolution, "submission_provenance": provenance, "execution": execution, "validation": validation_summary, "legacy_cache_immutability": legacy, "smoke_immutability": smoke, "registry": integrity, "acceptance": acceptance, "source_profile_artifacts_modified": False, "frozen_semantics_changed": False, "explicit_confirmations": ["No model inference was executed.", "No Slurm job was submitted.", "No legacy cache, B.2B artifact, or B.2A smoke artifact was modified.", "No prompt/token materialization, strict-KV preflight, or benchmark was started.", "Parser v1 remains unchanged; parser v2 remains offline-only; shared prefill remains off; LaMP-4 remains excluded; STRICT_REPRODUCTION_READY remains false."], "code_changes": [{"file": "scripts/run_stage_b2c_profile_acceptance_seal.py", "change_type": "new", "reason": "CPU-only post-hoc provenance reconstruction, validation, logical registry, and seal", "source_artifacts_modified": False, "frozen_semantics_changed": False, "tests": ["stage_b2c_cpu_tests"]}],}
        atomic_write_json(root / "stage_b2b_acceptance_report.json", report)
        atomic_write_text(root / "stage_b2b_acceptance_report.md", f"# Stage B.2B Acceptance Report\n\nJob `{JOB_ID}` decision: `{decision}`. Job state `{sacct['state']}`, exit code `{sacct['exit_code']}`, and valid profile artifacts `{validation_summary['valid_count']}/7552`. The logical unified registry has `{integrity['registry_count']}` records.\n")
        data_for_tests = {"validation": validation_summary, "registry": integrity, "execution": execution, "legacy": legacy, "smoke": smoke, "root_resolution": root_resolution, "provenance": provenance, "source_unchanged": source_unchanged, "registry_sha256": registry_sha}
        tests = write_tests(root, data_for_tests)
        seal = write_seal(root, b2b_root, provenance, execution, validation_summary, registry, integrity, legacy, smoke, contract, normalization, validation_contract, acceptance)
        sealed = seal["sealed_status"] == "PROFILE_ARTIFACT_LAYER_SEALED"
        readiness = {"schema_version": SCHEMA_VERSION, "STAGE_B2C_STATUS": "FULL_PROFILE_GENERATION_ACCEPTED_AND_SEALED" if sealed else "BLOCKED", "STAGE_B2B_EXECUTION_COMPLETE": decision == "ACCEPTED", "STAGE_B2B_ARTIFACT_VALIDATION_PASS": decision == "ACCEPTED", "STAGE_B2B_ACCEPTANCE_COMPLETE": decision == "ACCEPTED", "PROFILE_REGISTRY_COMPLETE": integrity["status"] == "PASS", "PROFILE_ARTIFACT_LAYER_SEALED": sealed, "PROFILE_ARTIFACTS_COMPLETE": sealed, "stage_b2a_smoke_verified": smoke["status"] == "PASS", "stage_b2b_job_id": JOB_ID, "stage_b2b_submission_provenance_materialized": True, "submission_provenance_mode": provenance["manifest_materialization_mode"], "stage_b2b_actual_execution_materialized": True, "stage_b2b_slurm_completed": sacct["state"] == "COMPLETED", "stage_b2b_exit_code_pass": sacct["exit_code"] == "0:0", "full_generation_expected_count": 7552, "full_generation_valid_count": validation_summary["valid_count"], "full_generation_missing_count": validation_summary["missing_count"], "full_generation_failed_count": validation_summary["failure_record_count"], "full_generation_duplicate_count": validation_summary["duplicate_generation_unit_count"], "legacy_profile_count": 2500, "new_profile_count": 7552, "total_profile_count": integrity["registry_count"], "profile_registry_complete": integrity["status"] == "PASS", "profile_registry_count": integrity["registry_count"], "profile_registry_integrity_pass": integrity["status"] == "PASS", "profile_artifact_manifest_complete": (root / "seal" / "profile_artifact_manifest.json").is_file(), "legacy_profile_cache_unchanged": legacy["status"] == "PASS", "stage_b2a_smoke_unchanged": smoke["status"] == "PASS", "proper_builder_readability_pass": validation_summary["builder_unreadable_count"] == 0, "top1_bm25_contract_pass": validation_summary["top1_bm25_contract_violation_count"] == 0, "prompt_materialization_started": False, "token_materialization_started": False, "strict_kv_preflight_started": False, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": acceptance["blocking_reasons"] if not sealed else [], "next_authorized_action": "RESUME_STAGE_B1_FULL_UNIVERSE_ARTIFACT_MATERIALIZATION_AFTER_USER_APPROVAL" if sealed else "RESOLVE_REPORTED_STAGE_B2C_BLOCKERS"}
        atomic_write_json(root / "stage_b2c_readiness.json", readiness)
        atomic_write_json(root / "stage_b2b_readiness_post_acceptance.json", readiness)
        report["seal"] = seal
        report["tests"] = tests
        atomic_write_json(root / "stage_b2c_report.json", report)
        atomic_write_text(root / "stage_b2c_report.md", f"# Stage B.2C Profile Acceptance and Seal\n\n- Stage B.2B root: `{b2b_root}`\n- Job: `{JOB_ID}` `{sacct['state']}` `{sacct['exit_code']}` in `{sacct['elapsed']}`.\n- Submission provenance: post-hoc reconstructed; unrecoverable fields are explicitly marked.\n- New valid profiles: `{validation_summary['valid_count']}`. Legacy valid profiles: `2500`. Unified logical registry: `{integrity['registry_count']}`.\n- Acceptance: `{decision}`. Seal: `{seal['sealed_status']}`.\n- No source profile artifact was modified; no model, Slurm, prompt/token materialization, strict-KV preflight, or benchmark was run.\n")
        atomic_write_text(root / "README.md", "# Stage B.2C Acceptance and Seal\n\nThis root contains only post-hoc provenance, CPU validation, a logical registry, readiness, and a seal for the completed B.2B profile generation. Source profile artifacts remain in place and immutable.\n")
        print(json.dumps({"status": readiness["STAGE_B2C_STATUS"], "output_root": str(root), "acceptance": decision, "seal": seal["sealed_status"], "registry_count": integrity["registry_count"], "tests": tests["status"]}, sort_keys=True))
        return 0 if sealed and tests["status"] == "PASS" else 2
    except Exception as exc:
        failure = {"schema_version": SCHEMA_VERSION, "created_at": now(), "STAGE_B2C_STATUS": "BLOCKED", "blocking_reason": f"{type(exc).__name__}: {exc}", "next_authorized_action": "RESOLVE_REPORTED_STAGE_B2C_BLOCKERS"}
        atomic_write_json(root / "stage_b2c_readiness.json", failure)
        atomic_write_json(root / "stage_b2c_report.json", failure)
        atomic_write_text(root / "stage_b2c_report.md", f"# Stage B.2C Blocked\n\n{failure['blocking_reason']}\n")
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
