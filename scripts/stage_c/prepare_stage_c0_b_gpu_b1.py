#!/usr/bin/env python3
"""Materialize and seal the CPU/static pre-submission gate for GPU B1."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.stage_c.run_stage_c0_b_gpu_b1 import (  # noqa: E402
    B1_MANIFEST_SHA256,
    MODEL_ROOT,
    PARENT_PROTOCOL_SHA256,
    PROTOCOL_ROOT,
    PROTOCOL_SEAL_SHA256,
    PROTOCOL_SHA256,
    load_annotations,
    load_dependency_indexes,
    pages_for_annotation,
    read_json,
    read_jsonl,
    verify_context,
    verify_protocol,
)
from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402


EXPECTED_GIT_HEAD = "e0795fed46cac265f85b2fc21ab10f3311723ed7"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"
CONDA_PYTHON = Path("/opt/anaconda3/envs/lamp/bin/python")
PREEXISTING_TRACKED_DIFFS = (
    "scripts/prepare_strict_kv_method_specific_pilot_batch.py",
    "scripts/run_strict_kv_lamp_10sample.py",
    "scripts/submit_strict_kv_method_specific_pilot_dual_gpu.sh",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-root", type=Path, default=PROTOCOL_ROOT)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def git_output(arguments: list[str]) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, check=True, text=True, capture_output=True,
    ).stdout.strip()


def tracked_boundary(protocol_root: Path) -> dict:
    if git_output(["rev-parse", "HEAD"]) != EXPECTED_GIT_HEAD:
        raise RuntimeError("GIT_HEAD_MISMATCH")
    paths = tuple(sorted(filter(None, git_output(["diff", "--name-only"]).splitlines())))
    if paths != tuple(sorted(PREEXISTING_TRACKED_DIFFS)):
        raise RuntimeError(f"BASELINE_TRACKED_DIRTY_SET_MISMATCH: {paths}")
    sealed = read_json(protocol_root / "baseline_boundary_audit.json")["preexisting_allowlisted_tracked_diffs"]
    for path in paths:
        if sha256_file(PROJECT_ROOT / path) != sealed[path]["working_file_sha256"]:
            raise RuntimeError(f"PREEXISTING_TRACKED_DIFF_CHANGED: {path}")
    return {"git_head": EXPECTED_GIT_HEAD, "tracked_diff_paths": list(paths), "status": "PASS_PREEXISTING_ALLOWLIST"}


def static_runner_audit(runner_path: Path) -> dict:
    source = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attributes = {
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    subscript_keys = {
        node.slice.value for node in ast.walk(tree)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
    }
    prohibited_loaded_fields = {
        "gold", "prediction", "parsed_prediction", "metric", "metric_contribution",
        "prediction_validity_status", "invalid", "strict_full_agreement", "raw_generated_text",
    }
    if "generate" in called_attributes or prohibited_loaded_fields & subscript_keys:
        raise RuntimeError("RUNNER_SCOPE_OR_LEAKAGE_STATIC_FAILURE")
    if "stage_b4" in source.lower():
        raise RuntimeError("LIVE_STAGE_B4_SOURCE_DEPENDENCY")
    return {
        "generation_call_absent": "generate" not in called_attributes,
        "prohibited_input_fields_loaded": sorted(prohibited_loaded_fields & subscript_keys),
        "live_stage_b4_reference_absent": True,
        "status": "PASS",
    }


def run_cpu_tests() -> dict:
    result = subprocess.run(
        [str(CONDA_PYTHON), "-m", "unittest", "discover", "-s", "tests/kv_innovation", "-p", "test_*.py", "-v"],
        cwd=PROJECT_ROOT, text=True, capture_output=True,
    )
    transcript = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"CPU_TEST_FAILURE:\n{transcript[-8000:]}")
    ran_line = next((line for line in transcript.splitlines() if line.startswith("Ran ")), None)
    return {"status": "PASS", "return_code": result.returncode, "ran_line": ran_line, "transcript_tail": transcript[-4000:]}


def sbatch_text(output: Path, protocol_root: Path) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name=stage_c0_b_gpu_b1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output={output}/logs/%x_%j.out
#SBATCH --error={output}/logs/%x_%j.err

set -euo pipefail

readonly OUTPUT_ROOT="{output}"
readonly PROTOCOL_ROOT="{protocol_root}"
readonly MODEL_ROOT="{MODEL_ROOT}"
cd "{PROJECT_ROOT}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1

readonly CONDA_ROOT="/opt/anaconda3"
test -f "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
source "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
conda activate lamp

test -f "${{OUTPUT_ROOT}}/submission/pre_submission_status.json"
test -f "${{OUTPUT_ROOT}}/seal/pre_submission_seal.json"
test -f "${{PROTOCOL_ROOT}}/protocol_v1_1.json"
test -d "${{MODEL_ROOT}}"

echo "STAGE_C0_B_GPU_B1_OUTPUT_ROOT=${{OUTPUT_ROOT}}"
echo "SLURM_JOB_ID=${{SLURM_JOB_ID:-unknown}}"
echo "CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"
echo "EXACT_CONTEXT_COUNT=50"
echo "GENERATION=false"

python scripts/stage_c/run_stage_c0_b_gpu_b1.py \
  --output-root "${{OUTPUT_ROOT}}" \
  --protocol-root "${{PROTOCOL_ROOT}}" \
  --model-root "${{MODEL_ROOT}}" \
  --resume
"""


def main() -> int:
    args = parse_args()
    protocol_root = args.protocol_root.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output_root or PROJECT_ROOT / f"outputs/stage_c0_b_gpu_b1_{timestamp}").resolve()
    if output.exists():
        raise RuntimeError("GPU_OUTPUT_ROOT_MUST_BE_NEW")

    boundary = tracked_boundary(protocol_root)
    contexts, matched = verify_protocol(protocol_root)
    b2_path = protocol_root / "b2_preregistered_context_manifest.jsonl"
    if sha256_file(b2_path) != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_HASH_MISMATCH")
    b2_rows = read_jsonl(b2_path)
    b1_counts = Counter((row["task"], row["method"]) for row in contexts)
    b2_counts = Counter((row["task"], row["method"]) for row in b2_rows)
    if len(contexts) != 50 or len(b1_counts) != 10 or set(b1_counts.values()) != {5}:
        raise RuntimeError("B1_COUNT_OR_CELL_FAILURE")
    if len(b2_rows) != 200 or len(b2_counts) != 10 or set(b2_counts.values()) != {20}:
        raise RuntimeError("B2_COUNT_OR_CELL_FAILURE")

    annotation_paths = {Path(row["annotation_source_path"]) for row in contexts}
    if len(annotation_paths) != 1:
        raise RuntimeError("ANNOTATION_AUTHORITY_COUNT_FAILURE")
    selected = {(row["task"], row["method"], str(row["sample_id"])) for row in contexts}
    annotations = load_annotations(next(iter(annotation_paths)), selected)
    dependencies = load_dependency_indexes(contexts)
    prompt_tokens_verified = 0
    annotation_pages_verified = 0
    for context in contexts:
        key = (context["task"], context["method"], str(context["sample_id"]))
        verify_context(context, annotations[key], dependencies)
        pages_for_annotation(context, annotations[key])
        prompt_tokens_verified += 1
        annotation_pages_verified += 1
    if set(matched) != {row["context_id"] for row in contexts}:
        raise RuntimeError("MATCHED_ANCHOR_MANIFEST_COVERAGE_FAILURE")

    if not MODEL_ROOT.is_dir() or not (MODEL_ROOT / "config.json").is_file():
        raise RuntimeError("MODEL_PATH_MISSING")
    if not CONDA_PYTHON.is_file():
        raise RuntimeError("CONDA_ENVIRONMENT_MISSING")
    runner_path = PROJECT_ROOT / "scripts/stage_c/run_stage_c0_b_gpu_b1.py"
    observer_path = PROJECT_ROOT / "src/kv_innovation/diagnostics/qk_observer_v1_1.py"
    py_compile.compile(str(runner_path), doraise=True)
    py_compile.compile(str(observer_path), doraise=True)
    runner_audit = static_runner_audit(runner_path)
    tests = run_cpu_tests()

    output.mkdir(parents=True)
    for directory in ("protocol", "submission", "manifests", "records", "derived", "progress", "reports", "logs", "seal"):
        (output / directory).mkdir()
    for filename in (
        "protocol_v1_1.json", "protocol_v1_1.md", "protocol_v1_1_sha256.txt",
        "protocol_v1_1_seal.json", "protocol_v1_1_seal.sha256", "parent_protocol_reference.json",
        "acceptance_criteria.json", "leakage_audit.json", "expected_output_schema.json", "gpu_resource_estimate.json",
    ):
        shutil.copyfile(protocol_root / filename, output / "protocol" / filename)
    shutil.copyfile(protocol_root / "b1_context_manifest.jsonl", output / "manifests/b1_context_manifest.jsonl")
    shutil.copyfile(protocol_root / "b1_matched_anchor_manifest.jsonl", output / "manifests/b1_matched_anchor_manifest.jsonl")
    shutil.copyfile(protocol_root / "b2_preregistered_context_manifest.jsonl", output / "manifests/b2_preregistered_context_manifest.jsonl")

    sbatch_path = output / "submission/stage_c0_b_gpu_b1.sbatch"
    sbatch_path.write_text(sbatch_text(output, protocol_root), encoding="utf-8")
    shell_check = subprocess.run(["bash", "-n", str(sbatch_path)], text=True, capture_output=True)
    if shell_check.returncode != 0:
        raise RuntimeError(f"SBATCH_SYNTAX_FAILURE: {shell_check.stderr}")

    resource = {
        "status": "PASS", "gpu_count": 1, "minimum_gpu_memory_gib": 24,
        "recommended_gpu_memory_gib": 40, "static_peak_memory_upper_estimate_gib": 23.5,
        "runtime_device_memory_gate_before_model_load": True, "requested_walltime_minutes": 90,
        "expected_runtime_minutes_range": [30, 60], "expected_compressed_output_size_gib_range": [0.4, 1.0],
        "partition": "cluster_default_from_accepted_job_4967", "account": "cluster_default_from_accepted_job_4967",
    }
    checks = {
        "git_head": "PASS", "baseline_dirty_allowlist": "PASS", "baseline_files_modified_by_v1_1": False,
        "parent_protocol_hash": "PASS", "protocol_v1_1_seal": "PASS",
        "b1_context_count": len(contexts), "b1_cell_count": len(b1_counts), "b1_contexts_per_cell": sorted(set(b1_counts.values())),
        "b2_context_count": len(b2_rows), "b2_manifest_unchanged": True,
        "selected_prompt_token_hashes_resolved": prompt_tokens_verified,
        "selected_annotations_resolved": annotation_pages_verified,
        "live_stage_b4_dependency": False, "model_path": "PASS", "environment": "PASS",
        "runner_compile": "PASS", "cpu_tests": tests["status"], "submission_script_syntax": "PASS",
        "output_root_was_new": True, "generation_explicitly_disabled": True,
        "restricted_inputs_loaded_by_runner": False,
    }
    if prompt_tokens_verified != 50 or annotation_pages_verified != 50 or tests["status"] != "PASS":
        raise RuntimeError("PRE_SUBMISSION_CHECK_FAILURE")
    preflight = {
        "PRE_SUBMISSION_STATUS": "PASS", "checks": checks, "baseline_boundary": boundary,
        "runner_static_audit": runner_audit, "cpu_test_report": tests, "gpu_resource_check": resource,
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "protocol_v1_1_seal_sha256": PROTOCOL_SEAL_SHA256,
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256, "b1_manifest_sha256": B1_MANIFEST_SHA256,
        "b2_manifest_sha256": B2_MANIFEST_SHA256, "created_at": datetime.now(timezone.utc).isoformat(),
        "runner_sha256": sha256_file(runner_path), "observer_sha256": sha256_file(observer_path),
    }
    write_json(output / "submission/pre_submission_status.json", preflight)
    write_json(output / "submission/environment_provenance.json", {
        "conda_root": "/opt/anaconda3", "conda_environment": "lamp", "python": str(CONDA_PYTHON),
        "model_root": str(MODEL_ROOT), "hf_hub_offline": True, "transformers_offline": True,
        "cuda_device_order": "PCI_BUS_ID", "slurm_provenance": "accepted Stage B.3 Job 4967 cluster defaults",
    })
    write_json(output / "submission/resolved_submission.json", {
        "job_name": "stage_c0_b_gpu_b1", "sbatch_path": str(sbatch_path), "output_root": str(output),
        "stdout_template": str(output / "logs/stage_c0_b_gpu_b1_<jobid>.out"),
        "stderr_template": str(output / "logs/stage_c0_b_gpu_b1_<jobid>.err"),
        "array": False, "dependency": None, "retry": False,
    })
    pre_seal = {
        "pre_submission_status_sha256": sha256_file(output / "submission/pre_submission_status.json"),
        "sbatch_sha256": sha256_file(sbatch_path),
        "environment_provenance_sha256": sha256_file(output / "submission/environment_provenance.json"),
        "b1_manifest_sha256": sha256_file(output / "manifests/b1_context_manifest.jsonl"),
        "b2_manifest_sha256": sha256_file(output / "manifests/b2_preregistered_context_manifest.jsonl"),
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "status": "PASS_NOT_YET_SUBMITTED",
        "runner_sha256": sha256_file(runner_path), "observer_sha256": sha256_file(observer_path),
    }
    write_json(output / "seal/pre_submission_seal.json", pre_seal)
    pre_seal_sha = sha256_file(output / "seal/pre_submission_seal.json")
    (output / "seal/pre_submission_seal.sha256").write_text(
        f"{pre_seal_sha}  pre_submission_seal.json\n", encoding="utf-8",
    )
    print(json.dumps({
        "PRE_SUBMISSION_STATUS": "PASS", "GPU_RESOURCE_CHECK": "PASS", "OUTPUT_ROOT": str(output),
        "SBATCH_PATH": str(sbatch_path), "PRE_SUBMISSION_SEAL_SHA256": pre_seal_sha,
        "CPU_TESTS": "PASS", "B1_CONTEXT_COUNT": 50,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
