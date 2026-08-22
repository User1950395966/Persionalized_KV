#!/usr/bin/env python3
"""Record the single authorized B1 sbatch response and seal the submission."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if not args.job_id.isdigit():
        raise RuntimeError("INVALID_SLURM_JOB_ID")
    status = json.loads((root / "submission/pre_submission_status.json").read_text(encoding="utf-8"))
    if status.get("PRE_SUBMISSION_STATUS") != "PASS":
        raise RuntimeError("PRE_SUBMISSION_NOT_PASS")
    manifest_path = root / "submission/submission_manifest.json"
    seal_path = root / "seal/submission_seal.json"
    if manifest_path.exists() or seal_path.exists():
        raise RuntimeError("SUBMISSION_ALREADY_SEALED")
    manifest = {
        "SLURM_SUBMISSION_STATUS": "SUBMITTED", "slurm_job_id": args.job_id,
        "job_name": "stage_c0_b_gpu_b1", "output_root": str(root),
        "stdout": str(root / f"logs/stage_c0_b_gpu_b1_{args.job_id}.out"),
        "stderr": str(root / f"logs/stage_c0_b_gpu_b1_{args.job_id}.err"),
        "sbatch_path": str(root / "submission/stage_c0_b_gpu_b1.sbatch"),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "job_count": 1, "array": False, "gpu_b2_submitted": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    seal = {
        "submission_manifest_sha256": sha256_file(manifest_path),
        "pre_submission_seal_sha256": sha256_file(root / "seal/pre_submission_seal.json"),
        "sbatch_sha256": sha256_file(root / "submission/stage_c0_b_gpu_b1.sbatch"),
        "protocol_v1_1_sha256": status["protocol_v1_1_sha256"],
        "b1_manifest_sha256": status["b1_manifest_sha256"],
        "slurm_job_id": args.job_id,
    }
    seal_path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    seal_sha = sha256_file(seal_path)
    (root / "seal/submission_seal.sha256").write_text(f"{seal_sha}  submission_seal.json\n", encoding="utf-8")
    print(json.dumps({**manifest, "submission_seal_sha256": seal_sha}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
