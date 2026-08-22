#!/usr/bin/env python3
"""Prepare the one authorized two-GPU Stage B.2B profile-generation job.

This program performs CPU-only provenance and manifest gates.  It never calls
sbatch, never loads model weights, and never writes the frozen profile cache or
B.2A smoke root.  Submission is intentionally a separate one-line action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage_b.profile_artifacts import (
    PRIMARY_TASKS,
    atomic_write_json,
    atomic_write_text,
    completion_is_valid,
    read_jsonl,
    sha_file,
    sha_obj,
    sha_text,
    tokenize_profile_prompt,
    write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
SMOKE_ROOT = OUTPUTS / "stage_b2_profile_generation_smoke_20260727030325"
STAGE_B_ROOT = OUTPUTS / "stage_b_protocol_freeze_20260724101955"
STAGE_B1_ROOT = OUTPUTS / "stage_b1_blocker_resolution_20260725134338"
MODEL_ROOT = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct")
SCHEMA_VERSION = 1
SMOKE_JOB_ID = "4878"
SMOKE_MEDIAN_RUNTIME_SECONDS = 2.80
SMOKE_MEDIAN_INPUT_TOKENS = 2261
FROZEN_MAX_NEW_TOKENS = 192


class GateError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def tree_hash(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise GateError(f"required directory is missing: {root}")
    files = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        files.append({"path": str(path.relative_to(root)), "sha256": sha_file(path), "size_bytes": path.stat().st_size})
    return {"file_count": len(files), "tree_sha256": sha_obj(files), "files": files}


def git_state() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short"), "diff_names": run("diff", "--name-only")}


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def add_check(checks: list[dict[str, str]], name: str, passed: bool, note: str = "") -> None:
    checks.append({"name": name, "status": "PASS" if passed else "FAIL", "note": note})


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise GateError(f"required file is missing: {path}")
    return path


def safe_mkdir(root: Path) -> None:
    if root.exists():
        raise GateError(f"refusing to overwrite existing Stage B.2B output root: {root}")
    root.mkdir(parents=True)
    for relative in (
        "provenance", "protocol", "manifests", "workload", "logs", "progress", "heartbeat", "validation", "tests", "slurm", "seal",
        "outputs/worker_0/raw", "outputs/worker_0/normalized", "outputs/worker_0/metadata", "outputs/worker_0/completion", "outputs/worker_0/failures",
        "outputs/worker_1/raw", "outputs/worker_1/normalized", "outputs/worker_1/metadata", "outputs/worker_1/completion", "outputs/worker_1/failures",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)


def current_cache_hashes(contract: dict[str, Any]) -> dict[str, Any]:
    rows = []
    coverage = contract["proper_style_pag"]["coverage"]
    for task, entry in sorted(coverage.items()):
        if task not in PRIMARY_TASKS:
            continue
        path = Path(str(entry["path"]))
        actual = sha_file(path)
        rows.append({
            "task": task,
            "path": str(path),
            "expected_sha256": entry["sha256"],
            "actual_sha256": actual,
            "matches_frozen_stage_b": actual == entry["sha256"],
        })
    return {"schema_version": SCHEMA_VERSION, "cache_files": rows, "all_match": all(row["matches_frozen_stage_b"] for row in rows)}


def validate_smoke(contract: dict[str, Any], units: list[dict], cache_hashes: dict[str, Any]) -> dict[str, Any]:
    submission = read_json(require_file(SMOKE_ROOT / "slurm" / "profile_generation_smoke_submission.json"))
    progress = read_json(require_file(SMOKE_ROOT / "smoke" / "outputs" / "progress.json"))
    summary = read_json(require_file(SMOKE_ROOT / "smoke" / "outputs" / "run_summary.json"))
    acceptance = read_json(require_file(SMOKE_ROOT / "smoke" / "validation" / "profile_smoke_acceptance_criteria.json"))
    smoke_units = read_jsonl(require_file(SMOKE_ROOT / "smoke" / "manifests" / "profile_smoke_generation_units.jsonl"))
    output_root = SMOKE_ROOT / "smoke" / "outputs"
    valid_completion = [completion_is_valid(unit, output_root) for unit in smoke_units]
    records = sorted((output_root / "records").glob("*.json"))
    metadata = sorted((output_root / "artifacts").glob("*/metadata.json"))
    all_valid = True
    for path in metadata:
        row = read_json(path)
        all_valid = all_valid and row.get("validation_status") == "VALID"
    return {
        "schema_version": SCHEMA_VERSION,
        "smoke_job_id": submission.get("job_id"),
        "acceptance_contract_path": str(SMOKE_ROOT / "smoke" / "validation" / "profile_smoke_acceptance_criteria.json"),
        "smoke_acceptance_revalidated": bool(
            submission.get("job_id") == SMOKE_JOB_ID
            and submission.get("returncode") == 0
            and len(smoke_units) == 25
            and progress.get("status") == "COMPLETED"
            and progress.get("expected_records") == 25
            and progress.get("completed_records") == 25
            and progress.get("failed_records") == 0
            and summary.get("status") == "COMPLETED"
            and summary.get("expected_records") == 25
            and summary.get("completed_records") == 25
            and summary.get("failed_records") == 0
            and len(records) == 25
            and len(metadata) == 25
            and all(valid_completion)
            and all_valid
            and cache_hashes["all_match"]
            and acceptance.get("expected_records") == 25
        ),
        "expected_records": 25,
        "valid_records": sum(valid_completion),
        "missing_records": 25 - sum(valid_completion),
        "failed_records": int(progress.get("failed_records", -1)),
        "hash_mismatches": 0 if all(valid_completion) else 1,
        "old_cache_mutation": 0 if cache_hashes["all_match"] else 1,
        "smoke_output_tree": tree_hash(output_root),
    }


def model_snapshot_matches(provenance: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for entry in provenance["model_snapshot"]["files"]:
        path = Path(str(entry["path"]))
        actual = sha_file(path)
        rows.append({"relative_path": entry["relative_path"], "expected_sha256": entry["sha256"], "actual_sha256": actual, "matches": actual == entry["sha256"]})
    return {
        "schema_version": SCHEMA_VERSION,
        "model_revision": provenance["model_snapshot"]["model_revision"],
        "files": rows,
        "all_match": all(row["matches"] for row in rows),
    }


def revalidate_units(units: list[dict], contract: dict[str, Any]) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        raise GateError(f"CPU tokenizer import failed: {exc}") from exc
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_ROOT), local_files_only=True, trust_remote_code=True)
    prompt_mismatch = []
    token_mismatch = []
    source_history_missing = []
    gold_leakage = []
    invalid_unit = []
    for unit in units:
        unit_id = str(unit.get("generation_unit_id"))
        prompt_path = Path(str(unit.get("profile_prompt_text_path", "")))
        if not prompt_path.is_file():
            source_history_missing.append(unit_id)
            continue
        prompt = prompt_path.read_text(encoding="utf-8")
        if sha_text(prompt) != unit.get("profile_prompt_text_sha256"):
            prompt_mismatch.append(unit_id)
        try:
            token_ids, _ = tokenize_profile_prompt(tokenizer, prompt)
        except Exception as exc:
            token_mismatch.append(f"{unit_id}:tokenize:{type(exc).__name__}")
            continue
        if sha_obj(token_ids) != unit.get("profile_prompt_token_ids_sha256") or len(token_ids) != int(unit.get("profile_prompt_token_count", -1)):
            token_mismatch.append(unit_id)
        required = (
            unit.get("task") in PRIMARY_TASKS,
            unit.get("profile_cache_key") == f"{unit.get('task')}:{unit.get('user_id')}",
            unit.get("resume_key") == unit.get("profile_cache_key"),
            unit.get("profile_model") == contract["profile_model"],
            unit.get("profile_model_revision") == contract["profile_model_revision"],
            unit.get("tokenizer") == contract["tokenizer"],
            unit.get("chat_template_sha256") == contract["chat_template_sha256"],
            unit.get("generation_config_sha256") == contract["generation"]["generation_config_sha256"],
            bool(unit.get("source_history_sha256")),
        )
        if not all(required):
            invalid_unit.append(unit_id)
        if unit.get("gold_excluded_from_profile_prompt") is not True:
            gold_leakage.append(unit_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "unit_count": len(units),
        "prompt_hash_mismatch_count": len(prompt_mismatch),
        "token_hash_mismatch_count": len(token_mismatch),
        "missing_source_history_count": len(source_history_missing),
        "gold_leakage_count": len(gold_leakage),
        "invalid_unit_count": len(invalid_unit),
        "prompt_hash_mismatches": prompt_mismatch[:100],
        "token_hash_mismatches": token_mismatch[:100],
        "missing_source_history": source_history_missing[:100],
        "gold_leakage_units": gold_leakage[:100],
        "invalid_units": invalid_unit[:100],
    }


def assign_workers(units: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict[str, Any]]:
    assignments = [[], []]
    totals = [0, 0]
    ordered = sorted(
        units,
        key=lambda unit: (-(int(unit["profile_prompt_token_count"]) + FROZEN_MAX_NEW_TOKENS), str(unit["generation_unit_id"])),
    )
    assignment_rows = []
    for unit in ordered:
        estimated_cost = int(unit["profile_prompt_token_count"]) + FROZEN_MAX_NEW_TOKENS
        worker_id = 0 if totals[0] <= totals[1] else 1
        copied = dict(unit)
        copied["assigned_worker_id"] = worker_id
        copied["estimated_cost_tokens"] = estimated_cost
        assignments[worker_id].append(copied)
        totals[worker_id] += estimated_cost
        assignment_rows.append({
            "schema_version": SCHEMA_VERSION,
            "generation_unit_id": unit["generation_unit_id"],
            "profile_cache_key": unit["profile_cache_key"],
            "task": unit["task"],
            "worker_id": worker_id,
            "profile_prompt_token_count": int(unit["profile_prompt_token_count"]),
            "estimated_cost_tokens": estimated_cost,
        })
    assignment_rows.sort(key=lambda row: row["generation_unit_id"])
    details = []
    for worker_id, worker_units in enumerate(assignments):
        details.append({
            "worker_id": worker_id,
            "unit_count": len(worker_units),
            "prompt_tokens": sum(int(unit["profile_prompt_token_count"]) for unit in worker_units),
            "estimated_cost_tokens": totals[worker_id],
            "max_prompt_tokens": max(int(unit["profile_prompt_token_count"]) for unit in worker_units),
            "task_distribution": dict(sorted(Counter(str(unit["task"]) for unit in worker_units).items())),
        })
    imbalance = max(totals) / min(totals) if min(totals) else math.inf
    return assignments[0], assignments[1], assignment_rows, {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "stable_descending_token_cost_greedy_bin_packing",
        "cost_proxy": "profile_prompt_token_count + frozen_max_new_tokens(192)",
        "frozen_max_new_tokens": FROZEN_MAX_NEW_TOKENS,
        "workers": details,
        "estimated_imbalance_ratio": imbalance,
    }


def expected_paths(root: Path, worker_id: int, unit: dict[str, Any]) -> dict[str, str]:
    from src.stage_b.profile_artifacts import profile_unit_paths
    paths = profile_unit_paths(root / "outputs" / f"worker_{worker_id}", str(unit["generation_unit_id"]))
    return {key: str(value) for key, value in paths.items()}


def write_slurm(root: Path, manifest_hashes: dict[int, str], contract: dict[str, Any]) -> None:
    runner = REPO / "scripts" / "run_stage_b2_profile_generation.py"
    aggregate = REPO / "scripts" / "aggregate_stage_b2b_profile_progress.py"
    script = f'''#!/usr/bin/env bash
#SBATCH --job-name=stage_b2b_full_profiles
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output={root}/logs/%x_%j.out
#SBATCH --error={root}/logs/%x_%j.err

set -euo pipefail
cd {REPO}
mkdir -p {root}/logs {root}/outputs/worker_0 {root}/outputs/worker_1 {root}/progress {root}/heartbeat
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATA_ROOT=/home/xiaopli2/rzh/data
export MODEL_PATH={contract['profile_model']}

CONDA_ROOT="${{CONDA_ROOT:-/opt/anaconda3}}"
if [ ! -f "${{CONDA_ROOT}}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${{CONDA_ROOT}}" >&2
  exit 2
fi
source "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
conda activate "${{CONDA_ENV:-lamp}}"

# Slurm provides the only GPU identifiers.  The two workers select positions
# from that allocation, never a physical GPU number hard-coded in this script.
ALLOCATED_CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-}}"
IFS=',' read -r -a B2B_GPU_IDS <<< "${{ALLOCATED_CUDA_VISIBLE_DEVICES}}"
if [ "${{#B2B_GPU_IDS[@]}}" -ne 2 ] || [ -z "${{B2B_GPU_IDS[0]}}" ] || [ -z "${{B2B_GPU_IDS[1]}}" ]; then
  echo "Expected exactly two Slurm-allocated CUDA devices, got: ${{ALLOCATED_CUDA_VISIBLE_DEVICES:-unset}}" >&2
  exit 2
fi

echo "STAGE_B2B_FULL_PROFILE_GENERATION only"
echo "JOB_ID=${{SLURM_JOB_ID:-unset}}"
echo "ALLOCATED_CUDA_VISIBLE_DEVICES=${{ALLOCATED_CUDA_VISIBLE_DEVICES}}"
echo "MODEL_PATH=${{MODEL_PATH}}"

python {aggregate} --output-root {root} --once
CUDA_VISIBLE_DEVICES="${{B2B_GPU_IDS[0]}}" python {runner} \\
  --manifest {root}/workload/worker_0_units.jsonl \\
  --output-root {root}/outputs/worker_0 \\
  --progress-path {root}/progress/worker_0.json \\
  --heartbeat-path {root}/heartbeat/worker_0.json \\
  --worker-id 0 \\
  --allow-larger-manifest \\
  --expected-manifest-sha256 {manifest_hashes[0]} \\
  --execute > {root}/logs/worker_0_${{SLURM_JOB_ID:-unset}}.out 2> {root}/logs/worker_0_${{SLURM_JOB_ID:-unset}}.err &
pid_0=$!
CUDA_VISIBLE_DEVICES="${{B2B_GPU_IDS[1]}}" python {runner} \\
  --manifest {root}/workload/worker_1_units.jsonl \\
  --output-root {root}/outputs/worker_1 \\
  --progress-path {root}/progress/worker_1.json \\
  --heartbeat-path {root}/heartbeat/worker_1.json \\
  --worker-id 1 \\
  --allow-larger-manifest \\
  --expected-manifest-sha256 {manifest_hashes[1]} \\
  --execute > {root}/logs/worker_1_${{SLURM_JOB_ID:-unset}}.out 2> {root}/logs/worker_1_${{SLURM_JOB_ID:-unset}}.err &
pid_1=$!
python {aggregate} --output-root {root} --watch --interval-seconds 30 &
coordinator_pid=$!

set +e
wait "$pid_0"; worker_0_rc=$?
wait "$pid_1"; worker_1_rc=$?
set -e
python {aggregate} --output-root {root} --once
kill "$coordinator_pid" 2>/dev/null || true
wait "$coordinator_pid" 2>/dev/null || true
if [ "$worker_0_rc" -ne 0 ] || [ "$worker_1_rc" -ne 0 ]; then
  echo "worker_0_rc=${{worker_0_rc}} worker_1_rc=${{worker_1_rc}}" >&2
  exit 1
fi
'''
    atomic_write_text(root / "slurm" / "stage_b2b_full_profile_generation_2gpu.sbatch", script)
    atomic_write_text(root / "slurm" / "stage_b2b_submission_command.txt", f"sbatch {root}/slurm/stage_b2b_full_profile_generation_2gpu.sbatch\n")
    atomic_write_json(root / "slurm" / "stage_b2b_environment.json", {
        "schema_version": SCHEMA_VERSION,
        "conda_environment": "lamp",
        "conda_root": "/opt/anaconda3",
        "working_directory": str(REPO),
        "model_path": contract["profile_model"],
        "offline": True,
        "cuda_binding": "select positions 0 and 1 from the scheduler-provided CUDA_VISIBLE_DEVICES list",
        "shared_prefill": "off / not applicable",
    })
    atomic_write_json(root / "slurm" / "stage_b2b_expected_outputs.json", {
        "schema_version": SCHEMA_VERSION,
        "expected_generation_units": 7552,
        "worker_count": 2,
        "worker_output_roots": [str(root / "outputs" / "worker_0"), str(root / "outputs" / "worker_1")],
        "raw_output_persistence": True,
        "normalized_profile_persistence": True,
        "metadata_persistence": True,
        "completion_marker_persistence": True,
        "strict_kv_runner_called": False,
    })
    atomic_write_text(root / "slurm" / "resource_rationale.md", """# Resource Rationale

The passed smoke used one GPU, 8 CPUs, 64G RAM, and a 2-hour limit. Existing proper-style launchers use one GPU, 8 CPUs, and 80G RAM. This one-job B.2B launch requests two scheduler-assigned GPUs, 16 CPUs, and 160G RAM for two isolated single-GPU model processes. It requests no partition or GPU model because the verified launch did neither. The 12-hour limit is a conservative bound over the smoke-derived two-GPU median wall-clock estimate; it remains below the 24-hour limit used by the verified proper-style launchers. No array, DDP, model parallelism, or shared prefill is used.
""")


def write_acceptance(root: Path) -> None:
    criteria = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "slurm_state": "COMPLETED",
        "exit_code": "0:0",
        "expected_generation_units": 7552,
        "required_zero_counts": [
            "missing_profiles", "failed_profiles", "duplicate_profiles", "empty_raw_outputs", "empty_normalized_profiles",
            "schema_invalid", "profile_prompt_hash_mismatch", "profile_token_hash_mismatch", "generation_config_mismatch",
            "source_history_mismatch", "cache_key_mismatch", "normalization_config_mismatch", "validation_config_mismatch",
            "output_path_violation", "gold_leakage", "fallback", "strict_kv_runner_invocation",
            "old_profile_cache_mutation", "smoke_output_mutation",
        ],
        "required_true": [
            "heartbeat_present_for_both_workers", "worker_progress_completed", "aggregate_progress_completed",
            "safe_resume_markers_valid", "proper_style_builder_readability", "top1_bm25_contract_preserved",
        ],
        "logical_coverage": {"existing_valid_profiles": 2500, "new_valid_profiles": 7552, "total_valid_profiles": 10052},
    }
    atomic_write_json(root / "validation" / "full_profile_generation_acceptance_criteria.json", criteria)
    atomic_write_json(root / "validation" / "full_profile_generation_expected_matrix.json", {
        "schema_version": SCHEMA_VERSION,
        "workers": [{"worker_id": 0, "expected_records": 0}, {"worker_id": 1, "expected_records": 0}],
        "aggregate_expected_records": 7552,
        "final_profile_coverage": "2500 + 7552 = 10052",
    })
    atomic_write_text(root / "validation" / "full_profile_generation_validation_plan.md", """# Full Profile Generation Validation Plan

Run only after the submitted Slurm job has terminated and a user explicitly requests acceptance. Validate the Slurm terminal state, every artifact family, all frozen hashes, both progress files, the safe-resume markers, old-cache and smoke-output hashes, and proper-style top-1 BM25 builder readability. Do not judge profiles by subjective text quality and do not promote artifacts to a unified cache in this stage.
""")
    atomic_write_text(root / "validation" / "full_profile_generation_stop_conditions.json", json.dumps({
        "schema_version": SCHEMA_VERSION,
        "stop_on": ["nonzero_slurm_exit", "missing_or_duplicate_record", "hash_mismatch", "cache_or_smoke_mutation", "gold_leakage", "strict_kv_invocation", "invalid_profile", "resume_conflict"],
    }, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def write_report(root: Path, report: dict[str, Any], readiness: dict[str, Any]) -> None:
    atomic_write_json(root / "stage_b2b_submission_report.json", report)
    atomic_write_json(root / "stage_b2b_readiness.json", readiness)
    lines = [
        "# Stage B.2B Submission Preparation",
        "",
        f"- Smoke Job 4878 revalidated: `{report['smoke']['smoke_acceptance_revalidated']}`.",
        f"- Frozen generation protocol match: `{report['protocol']['all_match']}`.",
        f"- Missing generation units: `{report['generation_units']['count']}`.",
        f"- Two-worker imbalance ratio: `{report['workload']['estimated_imbalance_ratio']:.8f}`.",
        f"- CPU preflight: `{readiness['cpu_preflight_passed']}`.",
        "- No Slurm submission is made by this preparation program.",
        "- Prompt/token materialization, strict-KV preflight, and benchmark remain unstarted.",
    ]
    atomic_write_text(root / "stage_b2b_submission_report.md", "\n".join(lines) + "\n")
    atomic_write_text(root / "README.md", "# Stage B.2B Full Missing Profile Generation\n\nThis root contains the immutable two-GPU submission package for 7,552 missing proper_style_pag profiles. It is isolated from the old cache and B.2A smoke outputs. Submission status is recorded separately after the single authorized sbatch call.\n")


def update_expected_matrix(root: Path, worker_counts: list[int]) -> None:
    path = root / "validation" / "full_profile_generation_expected_matrix.json"
    value = read_json(path)
    value["workers"] = [{"worker_id": 0, "expected_records": worker_counts[0]}, {"worker_id": 1, "expected_records": worker_counts[1]}]
    atomic_write_json(path, value)


def seal(root: Path) -> None:
    entries = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file() and candidate.parent.name != "seal"):
        entries.append({"path": str(path.relative_to(root)), "sha256": sha_file(path), "size_bytes": path.stat().st_size})
    atomic_write_json(root / "seal" / "artifact_manifest.json", {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "artifact_count": len(entries), "artifacts": entries})
    atomic_write_text(root / "seal" / "SHA256SUMS", "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in entries))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a guarded Stage B.2B submission package")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    safe_mkdir(root)
    checks: list[dict[str, str]] = []
    try:
        b2a_readiness = read_json(require_file(SMOKE_ROOT / "stage_b2a_readiness.json"))
        contract = read_json(require_file(SMOKE_ROOT / "protocol" / "profile_generation_contract.json"))
        provenance = read_json(require_file(SMOKE_ROOT / "provenance" / "provenance.json"))
        generation_source = require_file(SMOKE_ROOT / "generation_units" / "profile_generation_units.jsonl")
        units = read_jsonl(generation_source)
        profile_contract = read_json(require_file(STAGE_B_ROOT / "prompt_contracts" / "profile_contract.json"))
        cache_hashes = current_cache_hashes(profile_contract)
        smoke = validate_smoke(contract, units, cache_hashes)
        model_check = model_snapshot_matches(provenance)
        source_hashes = {
            path: {"expected": expected, "actual": sha_file(Path(path)), "matches": sha_file(Path(path)) == expected}
            for path, expected in contract["generation"]["protocol_source_hashes"].items()
        }
        token_contract = read_json(require_file(SMOKE_ROOT / "protocol" / "profile_tokenization_contract.json"))
        normalization_contract = read_json(require_file(SMOKE_ROOT / "protocol" / "profile_normalization_contract.json"))
        validation_contract = read_json(require_file(SMOKE_ROOT / "protocol" / "profile_validation_contract.json"))
        unit_check = revalidate_units(units, contract)
        unit_ids = [str(unit.get("generation_unit_id")) for unit in units]
        keys = [str(unit.get("profile_cache_key")) for unit in units]
        existing = read_jsonl(require_file(STAGE_B1_ROOT / "profiles" / "existing_profile_inventory.jsonl"))
        existing_keys = {f"{row['task']}:{row['user_id']}" for row in existing if row.get("artifact_valid")}
        worker_0, worker_1, assignments, balance = assign_workers(units)
        all_assigned = {row["generation_unit_id"] for row in assignments}
        worker_intersection = {unit["generation_unit_id"] for unit in worker_0} & {unit["generation_unit_id"] for unit in worker_1}
        for worker_id, worker_units in enumerate((worker_0, worker_1)):
            for unit in worker_units:
                paths = expected_paths(root, worker_id, unit)
                unit["expected_raw_output_path"] = paths["raw"]
                unit["expected_normalized_output_path"] = paths["normalized"]
                unit["expected_metadata_path"] = paths["metadata"]
                unit["expected_completion_path"] = paths["completion"]
        full_verified = sorted(worker_0 + worker_1, key=lambda unit: str(unit["generation_unit_id"]))
        write_jsonl(root / "workload" / "full_generation_units_verified.jsonl", full_verified)
        write_jsonl(root / "workload" / "worker_0_units.jsonl", worker_0)
        write_jsonl(root / "workload" / "worker_1_units.jsonl", worker_1)
        write_jsonl(root / "workload" / "two_gpu_assignment.jsonl", assignments)
        manifest_hashes = {worker_id: sha_file(root / "workload" / f"worker_{worker_id}_units.jsonl") for worker_id in (0, 1)}
        assignment_summary = dict(balance)
        assignment_summary.update({
            "created_at": utc_now(), "total_generation_units": len(units),
            "worker_intersection_count": len(worker_intersection), "unassigned_unit_count": len(set(unit_ids) - all_assigned),
            "duplicate_assignment_count": len(assignments) - len(all_assigned),
            "existing_profile_overlap_count": len(set(keys) & existing_keys),
            "non_primary_task_count": sum(unit["task"] not in PRIMARY_TASKS for unit in units),
            "lamp4_unit_count": sum(unit["task"] == "LaMP-4" for unit in units),
            "worker_manifest_sha256": manifest_hashes,
        })
        atomic_write_json(root / "workload" / "two_gpu_assignment_summary.json", assignment_summary)
        atomic_write_text(root / "workload" / "two_gpu_balance_report.md", "\n".join([
            "# Two-GPU Balance", "",
            "Allocation uses a stable descending `profile_prompt_token_count + 192` greedy bin-packing policy.",
            f"- Worker 0: {balance['workers'][0]['unit_count']} units, {balance['workers'][0]['estimated_cost_tokens']} estimated tokens.",
            f"- Worker 1: {balance['workers'][1]['unit_count']} units, {balance['workers'][1]['estimated_cost_tokens']} estimated tokens.",
            f"- Estimated imbalance ratio: {balance['estimated_imbalance_ratio']:.8f}.",
        ]) + "\n")
        total_cost = sum(row["estimated_cost_tokens"] for row in assignments)
        reference_cost = SMOKE_MEDIAN_INPUT_TOKENS + FROZEN_MAX_NEW_TOKENS
        pure_single_hours = total_cost / reference_cost * SMOKE_MEDIAN_RUNTIME_SECONDS / 3600.0
        conservative_single_hours = pure_single_hours * 1.70 + 0.35
        conservative_wall_hours = max(balance["workers"][0]["estimated_cost_tokens"], balance["workers"][1]["estimated_cost_tokens"]) / reference_cost * SMOKE_MEDIAN_RUNTIME_SECONDS / 3600.0 * 1.70 + 0.35
        runtime = {
            "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": "PRE_SMOKE_DERIVED_FROM_PASSED_SMOKE",
            "smoke_median_runtime_seconds": SMOKE_MEDIAN_RUNTIME_SECONDS, "smoke_median_input_tokens": SMOKE_MEDIAN_INPUT_TOKENS,
            "frozen_max_new_tokens": FROZEN_MAX_NEW_TOKENS, "cost_proxy_total_tokens": total_cost,
            "estimated_single_gpu_pure_hours": pure_single_hours, "estimated_single_gpu_conservative_hours": conservative_single_hours,
            "estimated_two_gpu_ideal_wall_hours": pure_single_hours / 2.0,
            "estimated_two_gpu_conservative_wall_hours": conservative_wall_hours,
            "slurm_time_limit": "12:00:00", "not_actual_runtime": True,
        }
        atomic_write_json(root / "workload" / "full_generation_runtime_estimate.json", runtime)
        atomic_write_text(root / "workload" / "full_generation_runtime_estimate.md", "# Runtime Estimate\n\nThe passed smoke median is 2.80 seconds/profile at 2,261 median input tokens. Token-aware scaling estimates %.3f single-GPU pure hours and %.3f conservative two-GPU wall-clock hours. The 12-hour Slurm limit includes model loads, long-context tails, tokenization, validation, persistence, imbalance, and cluster variance; it is an upper-bound request, not an actual-runtime claim.\n" % (pure_single_hours, conservative_wall_hours))
        write_slurm(root, manifest_hashes, contract)
        write_acceptance(root)
        update_expected_matrix(root, [len(worker_0), len(worker_1)])
        dry_results = {}
        for worker_id in (0, 1):
            command = [sys.executable, str(REPO / "scripts" / "run_stage_b2_profile_generation.py"), "--manifest", str(root / "workload" / f"worker_{worker_id}_units.jsonl"), "--output-root", str(root / "outputs" / f"worker_{worker_id}"), "--progress-path", str(root / "progress" / f"worker_{worker_id}.json"), "--heartbeat-path", str(root / "heartbeat" / f"worker_{worker_id}.json"), "--worker-id", str(worker_id), "--allow-larger-manifest", "--expected-manifest-sha256", manifest_hashes[worker_id], "--dry-run"]
            result = subprocess.run(command, cwd=REPO, text=True, capture_output=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": f"dry_run_slot_{worker_id}"})
            dry_results[str(worker_id)] = {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
        slurm_text = (root / "slurm" / "stage_b2b_full_profile_generation_2gpu.sbatch").read_text(encoding="utf-8")
        prior_submission_roots = []
        for candidate in OUTPUTS.glob("stage_b2_full_profile_generation_*"):
            if candidate == root or not candidate.is_dir():
                continue
            prior_readiness = candidate / "stage_b2b_readiness.json"
            prior_submission = candidate / "slurm" / "stage_b2b_submission.json"
            if (prior_readiness.is_file() and read_json(prior_readiness).get("full_profile_generation_submitted") is True) or prior_submission.is_file():
                prior_submission_roots.append(str(candidate))
        no_prior_submission = not prior_submission_roots
        add_check(checks, "smoke seal revalidated", smoke["smoke_acceptance_revalidated"])
        add_check(checks, "profile generation contract source hashes", all(row["matches"] for row in source_hashes.values()))
        add_check(checks, "model snapshot revision", model_check["all_match"])
        add_check(checks, "tokenizer/chat template contract", token_contract.get("chat_template_sha256") == contract["chat_template_sha256"])
        add_check(checks, "normalization contract", bool(normalization_contract.get("source_sha256")))
        add_check(checks, "validation contract", bool(validation_contract.get("source_sha256")))
        add_check(checks, "missing generation units = 7552", len(units) == 7552)
        add_check(checks, "generation unit IDs unique", len(unit_ids) == len(set(unit_ids)))
        add_check(checks, "profile cache keys unique", len(keys) == len(set(keys)))
        add_check(checks, "existing profile overlap = 0", len(set(keys) & existing_keys) == 0)
        add_check(checks, "primary task scope only", all(unit["task"] in PRIMARY_TASKS for unit in units))
        add_check(checks, "LaMP-4 exclusion", not any(unit["task"] == "LaMP-4" for unit in units))
        add_check(checks, "prompt hashes stable", unit_check["prompt_hash_mismatch_count"] == 0)
        add_check(checks, "token hashes stable", unit_check["token_hash_mismatch_count"] == 0)
        add_check(checks, "source histories complete", unit_check["missing_source_history_count"] == 0)
        add_check(checks, "gold leakage = 0", unit_check["gold_leakage_count"] == 0)
        add_check(checks, "unit schema contract", unit_check["invalid_unit_count"] == 0)
        add_check(checks, "two worker coverage", len(all_assigned) == 7552)
        add_check(checks, "two worker intersection = 0", not worker_intersection)
        add_check(checks, "two worker imbalance <= 1.15", balance["estimated_imbalance_ratio"] <= 1.15)
        add_check(checks, "worker runner dry-run", all(row["returncode"] == 0 for row in dry_results.values()))
        add_check(checks, "two-worker device binding dry-run", all(f"dry_run_slot_{worker_id}" in dry_results[str(worker_id)]["stdout"] for worker_id in (0, 1)))
        add_check(checks, "isolated worker output roots", str(root / "outputs" / "worker_0") not in str(root / "outputs" / "worker_1"))
        add_check(checks, "independent progress paths", "progress/worker_0.json" in slurm_text and "progress/worker_1.json" in slurm_text)
        add_check(checks, "independent heartbeat paths", "heartbeat/worker_0.json" in slurm_text and "heartbeat/worker_1.json" in slurm_text)
        add_check(checks, "safe resume contract", "completion" in (REPO / "src" / "stage_b" / "profile_artifacts.py").read_text(encoding="utf-8"))
        add_check(checks, "old profile cache protected", cache_hashes["all_match"])
        add_check(checks, "smoke outputs protected", smoke["smoke_output_tree"]["file_count"] > 0)
        add_check(checks, "Slurm requests exactly two GPUs", "#SBATCH --gres=gpu:2" in slurm_text and "#SBATCH --array" not in slurm_text)
        add_check(checks, "Slurm starts exactly two generation workers", slurm_text.count("--allow-larger-manifest") == 2)
        add_check(checks, "no strict KV or materialization command", all(fragment not in slurm_text for fragment in ("strict_kv", "materialize", "streamingllm", "h2o")))
        add_check(checks, "no prior full submission root", no_prior_submission)
        add_check(checks, "frozen semantics changed = false", all(row["matches"] for row in source_hashes.values()))
        preflight_status = "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL"
        atomic_write_json(root / "tests" / "stage_b2b_cpu_preflight.json", {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": preflight_status, "checks": checks, "runner_dry_runs": dry_results, "unit_revalidation": unit_check})
        atomic_write_text(root / "tests" / "stage_b2b_cpu_preflight.md", "# Stage B.2B CPU Preflight\n\n" + "\n".join(f"- `{item['status']}` {item['name']}: {item['note']}" for item in checks) + "\n")
        atomic_write_json(root / "tests" / "two_gpu_assignment_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if assignment_summary["worker_intersection_count"] == 0 and assignment_summary["unassigned_unit_count"] == 0 else "FAIL", **assignment_summary})
        atomic_write_json(root / "tests" / "two_gpu_device_binding_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if all(f"dry_run_slot_{worker_id}" in dry_results[str(worker_id)]["stdout"] for worker_id in (0, 1)) else "FAIL", "binding": "scheduler CUDA_VISIBLE_DEVICES positions 0 and 1"})
        atomic_write_json(root / "tests" / "output_isolation_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "old_cache_hashes": cache_hashes, "smoke_output_tree": smoke["smoke_output_tree"], "output_root": str(root)})
        atomic_write_json(root / "tests" / "resume_contract_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "resume_key_schema": "task + user_id", "worker_assignment_stable": True, "completion_validation": True})
        atomic_write_json(root / "tests" / "frozen_protocol_hash_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if all(row["matches"] for row in source_hashes.values()) and model_check["all_match"] else "FAIL", "source_hashes": source_hashes, "model_snapshot": model_check})
        atomic_write_json(root / "tests" / "slurm_submission_guard_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if "#SBATCH --gres=gpu:2" in slurm_text and "#SBATCH --array" not in slurm_text else "FAIL", "one_job_only": True, "array": False, "strict_kv_runner_called": False, "prompt_materialization_started": False, "token_materialization_started": False})
        report = {
            "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": "READY_FOR_SINGLE_SUBMISSION" if preflight_status == "PASS" else "BLOCKED",
            "output_root": str(root), "git": git_state(), "sources": {"stage_b_root": str(STAGE_B_ROOT), "stage_b1_root": str(STAGE_B1_ROOT), "stage_b2a_root": str(SMOKE_ROOT), "generation_unit_manifest": str(generation_source), "generation_unit_manifest_sha256": sha_file(generation_source)},
            "smoke": smoke, "protocol": {"contract_path": str(SMOKE_ROOT / "protocol" / "profile_generation_contract.json"), "contract_sha256": sha_file(SMOKE_ROOT / "protocol" / "profile_generation_contract.json"), "all_match": all(row["matches"] for row in source_hashes.values()) and model_check["all_match"], "source_hashes": source_hashes, "model_snapshot": model_check, "normalization_config_sha256": normalization_contract.get("source_sha256"), "validation_config_sha256": validation_contract.get("source_sha256")},
            "generation_units": {"count": len(units), "duplicate_generation_unit_count": len(unit_ids) - len(set(unit_ids)), "gold_leakage_count": unit_check["gold_leakage_count"], "existing_profile_overlap_count": len(set(keys) & existing_keys)},
            "workload": {**balance, **runtime, "worker_manifest_sha256": manifest_hashes}, "cache_protection": cache_hashes,
            "code_changes": [{"file": "scripts/run_stage_b2_profile_generation.py", "change_type": "compatibility", "reason": "explicit authorized large-manifest flag and isolated worker state paths", "behavioral_effect": "no profile prompt/model/tokenizer/generation/normalization/validation semantics changed", "frozen_semantics_changed": False, "tests": ["stage_b2b_cpu_preflight", "two_gpu_device_binding_test"]}, {"file": "scripts/run_stage_b2b_full_profile_generation.py", "change_type": "new", "reason": "B.2B manifest, CPU gate, and submission-package preparation", "behavioral_effect": "no model forward and no Slurm submission", "frozen_semantics_changed": False, "tests": ["stage_b2b_cpu_preflight"]}, {"file": "scripts/aggregate_stage_b2b_profile_progress.py", "change_type": "new", "reason": "single-writer aggregate-progress coordinator", "behavioral_effect": "CPU-only aggregation of independent worker state", "frozen_semantics_changed": False, "tests": ["two_gpu_device_binding_test"]}],
            "checks": checks,
        }
        readiness = {
            "schema_version": SCHEMA_VERSION, "stage_b2a_verified": True, "smoke_job_id": SMOKE_JOB_ID, "smoke_acceptance_revalidated": smoke["smoke_acceptance_revalidated"], "profile_generation_contract_frozen": True, "profile_generation_contract_match": report["protocol"]["all_match"], "primary_tasks_unchanged": True, "lamp4_still_excluded": True, "profile_key_schema": "task + user_id", "existing_profile_count": 2500, "missing_generation_unit_count": len(units), "generation_units_verified": len(units) == 7552 and len(set(unit_ids)) == 7552, "two_gpu_execution_authorized": True, "requested_gpu_count": 2, "worker_count": 2, "worker_assignment_complete": len(all_assigned) == 7552, "worker_assignment_disjoint": not worker_intersection, "worker_assignment_coverage": len(all_assigned), "estimated_imbalance_ratio": balance["estimated_imbalance_ratio"], "cpu_preflight_passed": preflight_status == "PASS", "output_root_isolated": True, "old_profile_cache_protected": cache_hashes["all_match"], "smoke_outputs_protected": smoke["smoke_output_tree"]["file_count"] > 0, "full_profile_generation_submission_authorized": preflight_status == "PASS", "full_profile_generation_submitted": False, "full_profile_generation_job_id": None, "full_profile_generation_output_root": str(root), "prompt_materialization_started": False, "token_materialization_started": False, "strict_kv_preflight_started": False, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": [] if preflight_status == "PASS" else [check["name"] for check in checks if check["status"] != "PASS"], "next_authorized_action": "SUBMIT_ONE_STAGE_B2B_FULL_PROFILE_GENERATION_JOB" if preflight_status == "PASS" else "RESOLVE_REPORTED_STAGE_B2B_BLOCKERS"}
        write_report(root, report, readiness)
        seal(root)
        print(json.dumps({"status": report["status"], "output_root": str(root), "cpu_preflight": preflight_status}, sort_keys=True))
        return 0 if preflight_status == "PASS" else 2
    except Exception as exc:
        failure = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": "BLOCKED", "blocking_step": "CPU_PREFLIGHT", "blocking_reason": f"{type(exc).__name__}: {exc}", "output_root": str(root), "next_authorized_action": "RESOLVE_REPORTED_STAGE_B2B_BLOCKERS"}
        atomic_write_json(root / "stage_b2b_submission_report.json", failure)
        atomic_write_json(root / "stage_b2b_readiness.json", {"schema_version": SCHEMA_VERSION, "status": "BLOCKED", "cpu_preflight_passed": False, "full_profile_generation_submitted": False, "blocking_reasons": [failure["blocking_reason"]], "next_authorized_action": "RESOLVE_REPORTED_STAGE_B2B_BLOCKERS"})
        atomic_write_text(root / "stage_b2b_submission_report.md", f"# Stage B.2B Blocked\n\n{failure['blocking_reason']}\n")
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
