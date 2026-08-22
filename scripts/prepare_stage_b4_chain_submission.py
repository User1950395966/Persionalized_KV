#!/usr/bin/env python3
"""Prepare or finalize the additive Stage B.4 sequential-chain package."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import grp
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

from src.stage_b4.chain import (
    CORRECTED_VALIDATOR_SHA256,
    ORIGINAL_SUBMISSION_SEAL_SHA256,
    SHARD_PLAN_SHA256,
    atomic_write_json,
    audit_mapping,
    initial_state,
    load_chain_mapping,
    sha256_file,
    utc_now,
)
from src.stage_b4.prelaunch import verify_submission_seal


REPO_ROOT = Path("/home/xiaopli2/rzh/model_lamp")
FULL_ROOT = REPO_ROOT / "outputs/stage_b4_full_data_strict_kv_20260729152143"
ORIGINAL_AUDIT_ROOT = REPO_ROOT / "outputs/stage_b4_full_data_submission_audit_20260729152143"
PYTHON = Path("/opt/anaconda3/envs/lamp/bin/python")


def _write_text(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


def _jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _git(command: list[str]) -> str:
    result = subprocess.run(["git", *command], cwd=REPO_ROOT, check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout


def _environment_report() -> dict:
    env_root = Path("/opt/anaconda3/envs/lamp")
    root_stat = env_root.stat()
    group_name = grp.getgrgid(root_stat.st_gid).gr_name
    check = subprocess.run([
        str(PYTHON), "-c",
        "import json,sys,torch,transformers; print(json.dumps({"
        "'python_path':sys.executable,'python_version':sys.version.split()[0],"
        "'pytorch_version':torch.__version__,'cuda_build':torch.version.cuda,"
        "'transformers_version':transformers.__version__,"
        "'compiled_arch_flags':torch._C._cuda_getArchFlags()}))",
    ], check=True, text=True, stdout=subprocess.PIPE)
    versions = json.loads(check.stdout)
    frozen = json.loads((FULL_ROOT / "resource_audit/environment_manifest.json").read_text(encoding="utf-8"))
    expected = {
        "python_version": frozen["python_version"], "pytorch_version": frozen["pytorch_version"],
        "cuda_build": frozen["cuda_runtime"], "transformers_version": frozen["transformers_version"],
    }
    exact = all(str(versions[key]) == str(value) for key, value in expected.items())
    admin_shared = root_stat.st_uid != os.getuid() and group_name == "ds" and bool(root_stat.st_mode & stat.S_IXGRP)
    return {
        "schema_version": 1, "server": "B", "preferred_conda_root": "/home/xiaopli2/miniconda",
        "preferred_conda_root_exists": Path("/home/xiaopli2/miniconda").exists(),
        "fallback_conda_root": "/opt/anaconda3", "conda_environment": "lamp",
        "fallback_environment_owner_uid": root_stat.st_uid, "fallback_environment_group": group_name,
        "fallback_environment_mode": oct(stat.S_IMODE(root_stat.st_mode)),
        "administrator_provided_shared_environment": admin_shared,
        **versions, "sm120_support": "sm_120" in str(versions["compiled_arch_flags"]).split(),
        "frozen_job4967_environment": expected, "model_path": frozen["model_path"],
        "tokenizer_path": frozen["tokenizer_path"],
        "environment_compatibility_status": "PASS" if exact and admin_shared and "sm_120" in str(versions["compiled_arch_flags"]).split() else "BLOCKED",
        "basis": "Job 4967 completed under the same shared group-managed /opt/anaconda3/envs/lamp environment",
    }


def _prelaunch_script() -> str:
    return f'''#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from src.stage_b4.chain import verify_chain_seal
from src.stage_b4.prelaunch import verify_submission_seal
from src.stage_b4.global_stop import write_global_stop

parser = argparse.ArgumentParser()
parser.add_argument("--correction-root", required=True)
parser.add_argument("--full-data-root", required=True)
args = parser.parse_args()
try:
    report = {{"chain": verify_chain_seal(Path(args.correction_root)), "parent": verify_submission_seal(Path(args.full_data_root))}}
except Exception as exc:
    write_global_stop(Path(args.full_data_root) / "control/GLOBAL_STOP.json", reason="runtime_source_seal_mismatch", detail=f"{{type(exc).__name__}}: {{exc}}", shard_id=None)
    raise
print(json.dumps(report, sort_keys=True))
'''


def _resume_tool() -> str:
    return f'''#!/usr/bin/env python3
import json
import sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from src.stage_b4.chain import read_json, resume_command

root = Path(__file__).resolve().parents[1]
state = read_json(root / "control/chain_state.json")
next_index = state.get("successor_index")
if type(next_index) is not int:
    raise SystemExit("No paused successor index is recorded")
if state.get("successor_submission_status") not in {{"PAUSED_SUBMIT_LIMIT", "FAILED_AFTER_RETRIES", "SUBMISSION_UNCERTAIN"}}:
    raise SystemExit("Chain is not in a manually resumable state")
print(resume_command(sbatch_path=root / "submission/submit_full_data_chain.sbatch", next_index=next_index))
'''


def _chain_sbatch(root: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=stage_b4_chain
#SBATCH --partition=LocalQ
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output={root}/reports/logs/%x_%j.out
#SBATCH --error={root}/reports/logs/%x_%j.err

set -euo pipefail
readonly REPO_ROOT="{REPO_ROOT}"
readonly FULL_DATA_ROOT="{FULL_ROOT}"
readonly CORRECTION_ROOT="{root}"
readonly CONDA_ROOT="/opt/anaconda3"
: "${{CHAIN_INDEX:?CHAIN_INDEX must be exported}}"
cd "${{REPO_ROOT}}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
test -f "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
source "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
conda activate lamp
"{PYTHON}" "${{CORRECTION_ROOT}}/submission/prelaunch_verify_chain.py" --correction-root "${{CORRECTION_ROOT}}" --full-data-root "${{FULL_DATA_ROOT}}"
"{PYTHON}" -m scripts.run_stage_b4_full_data_chain --full-data-root "${{FULL_DATA_ROOT}}" --correction-root "${{CORRECTION_ROOT}}" --chain-index "${{CHAIN_INDEX}}"
'''


def _smoke_python() -> str:
    return '''#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess

def now(): return datetime.now(timezone.utc).isoformat()
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    os.replace(tmp, path)
def read(path): return json.loads(path.read_text(encoding="utf-8"))

def run_step(root, sbatch_path, step):
    state_path = root / "state/chain_smoke_state.json"
    lock_path = root / "state/chain_smoke_lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = read(state_path) if state_path.is_file() else {"successor_submission_count": 0, "job_ids": [], "max_chain_submitted_jobs": 0}
        job_id = os.environ.get("SLURM_JOB_ID", "")
        if job_id and job_id not in state["job_ids"]: state["job_ids"].append(job_id)
        state["max_chain_submitted_jobs"] = max(state["max_chain_submitted_jobs"], len(state["job_ids"]))
        if step == 0:
            write(root / "state/step0.json", {"status": "PASS", "job_id": job_id, "timestamp_utc": now()})
            if state.get("successor_job_id"):
                write(state_path, state)
                return 0
            result = subprocess.run(["sbatch", "--parsable", "--dependency=afterok:" + job_id,
                "--export=ALL,SMOKE_STEP=1", str(sbatch_path)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode:
                state["compute_node_sbatch_supported"] = False
                state["submission_error"] = (result.stderr or result.stdout).strip()
                write(state_path, state)
                return 3
            successor = result.stdout.strip().split(";", 1)[0]
            state["successor_job_id"] = successor
            state["successor_submission_count"] += 1
            state["compute_node_sbatch_supported"] = True
            state["job_ids"].append(successor)
            state["max_chain_submitted_jobs"] = max(state["max_chain_submitted_jobs"], len(set(state["job_ids"])))
            write(state_path, state)
            return 0
        if step == 1:
            prior = read(root / "state/step0.json")
            if prior.get("status") != "PASS": return 4
            write(root / "state/CHAIN_SMOKE_COMPLETE.json", {"status": "PASS", "step0_job_id": prior["job_id"], "step1_job_id": job_id, "timestamp_utc": now()})
            state["step1_status"] = "PASS"
            write(state_path, state)
            return 0
        return 2

def validate(root, report_path):
    state = read(root / "state/chain_smoke_state.json")
    complete = read(root / "state/CHAIN_SMOKE_COMPLETE.json")
    report = {"schema_version": 1, "compute_node_sbatch_supported": state.get("compute_node_sbatch_supported") is True,
        "chain_smoke_step0": "PASS" if (root / "state/step0.json").is_file() else "FAIL",
        "chain_smoke_step1": complete.get("status", "FAIL"),
        "chain_smoke_duplicate_successor_count": max(0, int(state.get("successor_submission_count", 0)) - 1),
        "chain_smoke_max_submitted_jobs": int(state.get("max_chain_submitted_jobs", 0)),
        "chain_smoke_job_ids": state.get("job_ids", []),
        "status": "PASS" if state.get("compute_node_sbatch_supported") is True and complete.get("status") == "PASS" and state.get("successor_submission_count") == 1 and state.get("max_chain_submitted_jobs", 99) <= 2 else "FAIL"}
    write(report_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1

parser = argparse.ArgumentParser()
parser.add_argument("--smoke-root", required=True)
parser.add_argument("--sbatch-path")
parser.add_argument("--run-step", type=int, choices=(0,1))
parser.add_argument("--validate", action="store_true")
parser.add_argument("--report")
args = parser.parse_args()
root = Path(args.smoke_root).resolve()
if args.validate: raise SystemExit(validate(root, Path(args.report)))
raise SystemExit(run_step(root, Path(args.sbatch_path).resolve(), args.run_step))
'''


def _smoke_sbatch(root: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=stage_b4_chain_smoke
#SBATCH --partition=LocalQ
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:03:00
#SBATCH --output={root}/smoke/logs/%x_%j.out
#SBATCH --error={root}/smoke/logs/%x_%j.err
set -euo pipefail
: "${{SMOKE_STEP:?SMOKE_STEP must be exported}}"
"{PYTHON}" "{root}/smoke/validate_chain_smoke.py" --smoke-root "{root}/smoke" --sbatch-path "{root}/smoke/submit_chain_smoke.sbatch" --run-step "${{SMOKE_STEP}}"
'''


def _prepare(root: Path) -> None:
    if root.exists():
        raise SystemExit(f"correction root already exists: {root}")
    for name in (
        "baseline", "chain", "submission", "tests", "smoke/logs", "runtime_contract",
        "source_seal", "failure_control", "reports/logs", "reports/shard_validation",
        "seals", "provenance", "validators", "control",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = _environment_report()
    if env["environment_compatibility_status"] != "PASS":
        raise SystemExit("environment compatibility did not pass")
    verify_submission_seal(FULL_ROOT)
    plan_path = FULL_ROOT / "manifests/calibrated_shard_plan.jsonl"
    if sha256_file(plan_path) != SHARD_PLAN_SHA256:
        raise SystemExit("frozen shard plan hash mismatch")
    parent_seal = FULL_ROOT / "seals/full_data_submission_seal.json"
    if sha256_file(parent_seal) != ORIGINAL_SUBMISSION_SEAL_SHA256:
        raise SystemExit("parent submission seal mismatch")
    mapping_source = FULL_ROOT / "submission/array_index_to_shard_id.json"
    mapping_payload = json.loads(mapping_source.read_text(encoding="utf-8"))
    mapping_payload.update({"submission_mode": "SEQUENTIAL_SELF_CHAINING", "chain_index_range": "0-56", "shards_per_job": 1})
    mapping_path = root / "runtime_contract/chain_index_to_shard_id.json"
    atomic_write_json(mapping_path, mapping_payload)
    mapping = load_chain_mapping(mapping_path)
    plan_rows = _jsonl(plan_path)
    audit = audit_mapping(mapping, plan_rows)
    prior_closure = json.loads((ORIGINAL_AUDIT_ROOT / "shard_audit/shard_plan_closure.json").read_text(encoding="utf-8"))
    audit.update({
        "full_logical_unit_count": 40208, "expected_total_records": 120624,
        "planned_shard_count": 57, "shard_plan_sha256": SHARD_PLAN_SHA256,
        "execution_key_closure_status": prior_closure["status"],
        "missing_execution_keys": prior_closure["missing_execution_keys"],
        "duplicate_execution_keys": prior_closure["duplicate_execution_keys"],
        "logical_unit_execution_group_indivisible": prior_closure["logical_unit_execution_group_indivisible"],
        "max_estimated_shard_hours": prior_closure["shard_runtime_hours"]["max"],
        "time_limit_hours": 16, "all_shards_below_time_limit": prior_closure["shard_runtime_hours"]["max"] < 16,
        "shard_level_validator_bound": True,
    })
    atomic_write_json(root / "reports/chain_audit.json", audit)
    atomic_write_json(root / "baseline/original_array_submission.json", {
        "schema_version": 1, "original_array_submission_status": "BLOCKED_BY_ASSOC_MAX_SUBMIT_JOB_LIMIT",
        "original_array_spec": "0-56%1", "original_sbatch_called": True,
        "original_slurm_job_submitted": False, "original_failure": "AssocMaxSubmitJobLimit",
        "explanation": "%1 limits running concurrency but all 57 array elements count as submitted jobs",
        "original_sbatch_path": str(FULL_ROOT / "submission/submit_full_data_array.sbatch"),
        "original_submission_seal_sha256": ORIGINAL_SUBMISSION_SEAL_SHA256,
        "original_submission_seal_status": "SUPERSEDED_FOR_ORCHESTRATION_ONLY",
        "scientific_protocol_superseded": False, "shard_plan_superseded": False,
    })
    atomic_write_json(root / "baseline/environment_compatibility.json", env)
    atomic_write_json(root / "runtime_contract/chain_runtime_contract.json", {
        "schema_version": 1, "submission_mode": "SEQUENTIAL_SELF_CHAINING", "chain_index_range": "0-56",
        "shards_per_job": 1, "workers_per_job": 2, "gpu_per_job": 2, "cpu_per_job": 8,
        "memory_per_job": "128G", "time_limit": "16:00:00", "slurm_array": False,
        "max_running_jobs": 1, "max_expected_submitted_jobs_during_handoff": 2,
        "full_logical_unit_count": 40208, "expected_total_records": 120624,
        "shard_plan_sha256": SHARD_PLAN_SHA256, "scientific_runtime_semantics_changed": False,
        "single_shard_executor": str(REPO_ROOT / "scripts/run_stage_b4_full_data_array.py"),
        "shard_validator": str(REPO_ROOT / "src/stage_b4/shard_validator.py"),
        "corrected_validator_sha256": CORRECTED_VALIDATOR_SHA256,
    })
    atomic_write_json(root / "failure_control/chain_failure_contract.json", {
        "schema_version": 1,
        "global_stop_triggers": ["seal mismatch", "paired contract mismatch", "missing or duplicate execution key", "strict-full reference violation", "fallback", "parser execution error", "KV invariant violation", "wrong H2O prefill mode", "corrupt record", "OOM", "unrecoverable filesystem failure", "shard validator failure"],
        "global_stop_non_triggers": ["parsed_but_invalid_prediction", "metric decrease", "compressed prediction differs from strict-full", "submit-limit pause", "successor submission failure after a valid shard"],
        "automatic_clear_allowed": False,
    })
    atomic_write_json(root / "failure_control/safe_resume_contract.json", {
        "schema_version": 1, "completed_valid_execution_keys_skipped": True,
        "unfinished_execution_keys_retained": True, "duplicate_append_prevented": True,
        "corrupt_record_rejected": True, "strict_full_reference_preserved": True,
        "prompt_or_token_rebuild_on_resume": False,
    })
    atomic_write_json(root / "provenance/git_state.json", {
        "git_commit": _git(["rev-parse", "HEAD"]).strip(), "git_status_short": _git(["status", "--short"]),
        "git_diff_name_status": _git(["diff", "--name-status"]), "created_at_utc": utc_now(),
    })
    shutil.copy2(REPO_ROOT / "src/stage_b3/postrun_validator_v2.py", root / "validators/postrun_validator_v2.py")
    shutil.copy2(REPO_ROOT / "src/stage_b4/shard_validator.py", root / "validators/shard_validator.py")
    _write_text(root / "submission/prelaunch_verify_chain.py", _prelaunch_script(), executable=True)
    _write_text(root / "submission/resume_chain.py", _resume_tool(), executable=True)
    _write_text(root / "submission/submit_full_data_chain.sbatch", _chain_sbatch(root), executable=True)
    _write_text(root / "submission/resolved_initial_submission_command.txt", f"sbatch --export=ALL,CHAIN_INDEX=0 {root}/submission/submit_full_data_chain.sbatch\n")
    _write_text(root / "smoke/validate_chain_smoke.py", _smoke_python(), executable=True)
    _write_text(root / "smoke/run_chain_smoke.sh", f'''#!/bin/bash
set -euo pipefail
"{PYTHON}" "{root}/smoke/validate_chain_smoke.py" --smoke-root "{root}/smoke" --sbatch-path "{root}/smoke/submit_chain_smoke.sbatch" --run-step "${{SMOKE_STEP}}"
''', executable=True)
    _write_text(root / "smoke/submit_chain_smoke.sbatch", _smoke_sbatch(root), executable=True)
    _write_text(root / "smoke/resolved_smoke_submission_command.txt", f"sbatch --parsable --export=ALL,SMOKE_STEP=0 {root}/smoke/submit_chain_smoke.sbatch\n")
    atomic_write_json(root / "submission/submission_manifest.json", {
        "schema_version": 1, "status": "PREPARED_PENDING_TESTS_AND_SMOKE", "sbatch_called": False,
        "slurm_job_submitted": False, "full_data_model_run_started": False,
        "submission_mode": "SEQUENTIAL_SELF_CHAINING", "chain_index_range": "0-56",
        "chain_sbatch_path": str(root / "submission/submit_full_data_chain.sbatch"),
        "manual_initial_submission_command": f"sbatch --export=ALL,CHAIN_INDEX=0 {root}/submission/submit_full_data_chain.sbatch",
    })
    print(root)


def _finalize(root: Path) -> None:
    smoke_report = root / "smoke/chain_smoke_validation_report.json"
    test_report = root / "tests/chain_cpu_gate_report.json"
    if json.loads(smoke_report.read_text(encoding="utf-8")).get("status") != "PASS":
        raise SystemExit("chain smoke has not passed")
    if json.loads(test_report.read_text(encoding="utf-8")).get("status") != "PASS":
        raise SystemExit("CPU gate has not passed")
    environment = json.loads((root / "baseline/environment_compatibility.json").read_text(encoding="utf-8"))
    if environment.get("environment_compatibility_status") != "PASS":
        raise SystemExit("environment compatibility has not passed")
    submission_manifest_path = root / "submission/submission_manifest.json"
    submission_manifest = json.loads(submission_manifest_path.read_text(encoding="utf-8"))
    submission_manifest["status"] = "PREPARED_NOT_SUBMITTED"
    submission_manifest["tests_status"] = "PASS"
    submission_manifest["chain_smoke_status"] = "PASS"
    atomic_write_json(submission_manifest_path, submission_manifest)
    source_paths = [
        FULL_ROOT / "seals/full_data_submission_seal.json",
        FULL_ROOT / "seals/full_data_submission_seal_sha256.txt",
        FULL_ROOT / "manifests/calibrated_shard_plan.jsonl",
        FULL_ROOT / "submission/array_index_to_shard_id.json",
        root / "runtime_contract/chain_index_to_shard_id.json",
        root / "runtime_contract/chain_runtime_contract.json",
        root / "failure_control/chain_failure_contract.json",
        root / "failure_control/safe_resume_contract.json",
        root / "baseline/environment_compatibility.json",
        root / "submission/submit_full_data_chain.sbatch",
        root / "submission/prelaunch_verify_chain.py",
        root / "submission/resume_chain.py",
        root / "submission/submission_manifest.json",
        root / "smoke/submit_chain_smoke.sbatch",
        root / "smoke/run_chain_smoke.sh",
        root / "smoke/validate_chain_smoke.py",
        smoke_report, test_report,
        root / "validators/postrun_validator_v2.py",
        root / "validators/shard_validator.py",
        REPO_ROOT / "src/stage_b4/chain.py",
        REPO_ROOT / "src/stage_b4/shard_validator.py",
        REPO_ROOT / "scripts/run_stage_b4_full_data_chain.py",
        REPO_ROOT / "scripts/validate_stage_b4_shard.py",
        REPO_ROOT / "scripts/prepare_stage_b4_chain_submission.py",
        REPO_ROOT / "tests/kv/test_stage_b4_chain_submission.py",
        REPO_ROOT / "scripts/run_stage_b4_full_data_array.py",
        REPO_ROOT / "src/stage_b4/runtime_contract.py",
        REPO_ROOT / "src/stage_b4/global_stop.py",
        REPO_ROOT / "src/stage_b4/prelaunch.py",
        REPO_ROOT / "src/stage_b3/runtime_artifact_consumer.py",
        REPO_ROOT / "scripts/run_stage_b3_strict_kv_preflight.py",
        REPO_ROOT / "src/kv/strict_streamingllm.py",
        REPO_ROOT / "src/kv/strict_h2o.py",
        REPO_ROOT / "src/kv/h2o_prefill_core.py",
        REPO_ROOT / "src/kv/strict_backend/generation_loop.py",
        REPO_ROOT / "src/stage_b3/postrun_validator_v2.py",
    ]
    files = [{"path": str(path.resolve()), "sha256": sha256_file(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in source_paths]
    atomic_write_json(root / "source_seal/runtime_source_manifest.json", {"schema_version": 1, "files": files})
    seal = {
        "schema_version": 1, "created_at_utc": utc_now(), "submission_mode": "SEQUENTIAL_SELF_CHAINING",
        "original_submission_seal_sha256": ORIGINAL_SUBMISSION_SEAL_SHA256,
        "original_submission_seal_status": "SUPERSEDED_FOR_ORCHESTRATION_ONLY",
        "shard_plan_sha256": SHARD_PLAN_SHA256, "shard_plan_changed": False,
        "scientific_protocol_changed": False, "logical_unit_count": 40208,
        "execution_key_count": 120624, "planned_shard_count": 57,
        "chain_index_range": "0-56", "shards_per_job": 1,
        "corrected_validator_sha256": CORRECTED_VALIDATOR_SHA256,
        "environment_compatibility_status": "PASS", "chain_smoke_status": "PASS",
        "files": files,
    }
    seal_path = root / "seals/chain_submission_seal.json"
    atomic_write_json(seal_path, seal)
    seal_sha = sha256_file(seal_path)
    _write_text(root / "seals/chain_submission_seal_sha256.txt", f"{seal_sha}  {seal_path}\n")
    atomic_write_json(root / "control/chain_state.json", initial_state(
        chain_id=root.name, seal_sha256=seal_sha, shard_plan_sha256=SHARD_PLAN_SHA256,
    ))
    _write_text(root / "control/chain_lock", "")
    _write_text(root / "control/chain_jobs.jsonl", "")
    atomic_write_json(root / "reports/finalization_report.json", {
        "status": "PASS", "chain_submission_seal_sha256": seal_sha,
        "sealed_file_count": len(files), "finalized_at_utc": utc_now(),
    })
    print(seal_sha)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction-root")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)
    if args.finalize:
        if not args.correction_root:
            raise SystemExit("--finalize requires --correction-root")
        _finalize(Path(args.correction_root).resolve())
        return 0
    if args.correction_root:
        root = Path(args.correction_root).resolve()
    else:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M%S")
        root = REPO_ROOT / "outputs" / f"stage_b4_full_data_chain_submission_{stamp}"
    _prepare(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
