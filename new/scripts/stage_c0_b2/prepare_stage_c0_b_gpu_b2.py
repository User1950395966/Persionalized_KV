#!/usr/bin/env python3
"""Prepare the isolated, outcome-blind B2 GPU submission package."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys

NEW_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NEW_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402
from scripts.stage_c0_b2.run_stage_c0_b_gpu_b2 import (  # noqa: E402
    B2_MANIFEST_SHA256,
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

CONDA_PYTHON = Path("/opt/anaconda3/envs/lamp/bin/python")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-root", type=Path, default=PROTOCOL_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def run_cpu_tests() -> dict:
    result = subprocess.run(
        [str(CONDA_PYTHON), "-m", "unittest", "discover", "-s", str(NEW_ROOT / "tests" / "stage_c0_b2"), "-p", "test_*.py"],
        cwd=PROJECT_ROOT, text=True, capture_output=True,
    )
    transcript = result.stdout + result.stderr
    if result.returncode:
        raise RuntimeError(f"CPU_TEST_FAILURE:\n{transcript[-8000:]}")
    return {"status": "PASS", "return_code": result.returncode,
            "transcript_tail": transcript[-4000:]}


def sbatch_text(output: Path, protocol_root: Path) -> str:
    runner = NEW_ROOT / "scripts/stage_c0_b2/run_stage_c0_b_gpu_b2.py"
    return f'''#!/bin/bash
#SBATCH --job-name=stage_c0_b_gpu_b2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output={output}/logs/%x_%j.out
#SBATCH --error={output}/logs/%x_%j.err
set -euo pipefail
readonly OUTPUT_ROOT="{output}"
readonly PROTOCOL_ROOT="{protocol_root}"
readonly MODEL_ROOT="{MODEL_ROOT}"
cd "{PROJECT_ROOT}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate lamp
test -f "${{OUTPUT_ROOT}}/submission/pre_submission_status.json"
test -f "${{OUTPUT_ROOT}}/seal/pre_submission_seal.json"
test -f "${{PROTOCOL_ROOT}}/protocol_v1_1.json"
test -d "${{MODEL_ROOT}}"
python "{runner}" --output-root "${{OUTPUT_ROOT}}" --protocol-root "${{PROTOCOL_ROOT}}" --model-root "${{MODEL_ROOT}}" --resume
'''


def main() -> int:
    args = parse_args()
    protocol_root = args.protocol_root.resolve()
    output = args.output_root.resolve()
    if output.exists():
        raise RuntimeError("B2_OUTPUT_ROOT_MUST_BE_NEW")
    contexts, _matched = verify_protocol(protocol_root)
    if len(contexts) != 200:
        raise RuntimeError("B2_CONTEXT_COUNT_MISMATCH")
    counts = Counter((row["task"], row["method"]) for row in contexts)
    if len(counts) != 10 or set(counts.values()) != {20}:
        raise RuntimeError(f"B2_CELL_BALANCE_FAILURE: {counts}")
    if sha256_file(protocol_root / "b2_preregistered_context_manifest.jsonl") != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_HASH_MISMATCH")
    selected = {(row["task"], row["method"], str(row["sample_id"])) for row in contexts}
    annotation_paths = {Path(row["annotation_source_path"]) for row in contexts}
    if len(annotation_paths) != 1:
        raise RuntimeError("ANNOTATION_AUTHORITY_COUNT_FAILURE")
    expected_annotation_hashes = {
        (row["task"], row["method"], str(row["sample_id"])): row["annotation_sha256"]
        for row in contexts
    }
    annotations = load_annotations(next(iter(annotation_paths)), selected, expected_annotation_hashes)
    dependencies = load_dependency_indexes(contexts)
    for context in contexts:
        key = (context["task"], context["method"], str(context["sample_id"]))
        tokens = verify_context(context, annotations[key], dependencies)
        if len(tokens) != int(context["prompt_token_count"]):
            raise RuntimeError(f"TOKEN_COUNT_FAILURE: {context['context_id']}")
        pages_for_annotation(context, annotations[key])
    if not MODEL_ROOT.is_dir() or not (MODEL_ROOT / "config.json").is_file():
        raise RuntimeError("MODEL_PATH_MISSING")
    runner_path = NEW_ROOT / "scripts/stage_c0_b2/run_stage_c0_b_gpu_b2.py"
    py_compile.compile(str(runner_path), doraise=True)
    tests = run_cpu_tests()
    output.mkdir(parents=True)
    for directory in ("protocol", "submission", "manifests", "records", "derived", "progress", "reports", "logs", "seal"):
        (output / directory).mkdir()
    for filename in ("protocol_v1_1.json", "protocol_v1_1.md", "protocol_v1_1_sha256.txt",
                     "protocol_v1_1_seal.json", "protocol_v1_1_seal.sha256", "parent_protocol_reference.json",
                     "acceptance_criteria.json", "leakage_audit.json", "expected_output_schema.json", "gpu_resource_estimate.json"):
        shutil.copyfile(protocol_root / filename, output / "protocol" / filename)
    shutil.copyfile(protocol_root / "b2_preregistered_context_manifest.jsonl", output / "manifests/b2_preregistered_context_manifest.jsonl")
    sbatch_path = output / "submission/stage_c0_b_gpu_b2.sbatch"
    sbatch_path.write_text(sbatch_text(output, protocol_root), encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sbatch_path)], capture_output=True, text=True)
    if syntax.returncode:
        raise RuntimeError(f"SBATCH_SYNTAX_FAILURE: {syntax.stderr}")
    preflight = {
        "PRE_SUBMISSION_STATUS": "PASS", "stage": "C0-B2", "context_count": 200,
        "cell_counts": {f"{task}/{method}": count for (task, method), count in sorted(counts.items())},
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "protocol_v1_1_seal_sha256": PROTOCOL_SEAL_SHA256,
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256, "b1_manifest_sha256": B1_MANIFEST_SHA256,
        "b2_manifest_sha256": B2_MANIFEST_SHA256, "generation": False, "new_predictions": False,
        "gold_used": False, "metric_used": False, "invalidity_used": False,
        "runner_sha256": sha256_file(runner_path), "cpu_tests": tests, "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "submission/pre_submission_status.json", preflight)
    write_json(output / "submission/environment_provenance.json", {
        "conda_environment": "lamp", "python": str(CONDA_PYTHON), "model_root": str(MODEL_ROOT),
        "hf_hub_offline": True, "transformers_offline": True, "output_root_isolated_under_new": True,
    })
    write_json(output / "submission/resolved_submission.json", {
        "job_name": "stage_c0_b_gpu_b2", "sbatch_path": str(sbatch_path), "output_root": str(output),
        "array": False, "dependency": None, "retry": False,
    })
    seal = {
        "pre_submission_status_sha256": sha256_file(output / "submission/pre_submission_status.json"),
        "sbatch_sha256": sha256_file(sbatch_path), "b2_manifest_sha256": B2_MANIFEST_SHA256,
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "runner_sha256": sha256_file(runner_path),
        "status": "PASS_NOT_YET_SUBMITTED",
    }
    write_json(output / "seal/pre_submission_seal.json", seal)
    seal_sha = sha256_file(output / "seal/pre_submission_seal.json")
    (output / "seal/pre_submission_seal.sha256").write_text(f"{seal_sha}  pre_submission_seal.json\n", encoding="utf-8")
    print(json.dumps({"PRE_SUBMISSION_STATUS": "PASS", "OUTPUT_ROOT": str(output),
                      "SBATCH_PATH": str(sbatch_path), "PRE_SUBMISSION_SEAL_SHA256": seal_sha}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
