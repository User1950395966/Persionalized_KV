#!/usr/bin/env python3
"""Submit exactly one sealed Stage C0-B2 GPU job."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

NEW_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NEW_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    root = parse_args().output_root.resolve()
    if NEW_ROOT not in root.parents:
        raise RuntimeError("B2_OUTPUT_ROOT_MUST_RESIDE_UNDER_NEW")
    sbatch_path = root / "submission/stage_c0_b_gpu_b2.sbatch"
    preflight_path = root / "submission/pre_submission_status.json"
    seal_path = root / "seal/pre_submission_seal.json"
    manifest_path = root / "submission/submission_manifest.json"
    if manifest_path.exists():
        raise RuntimeError("B2_ALREADY_SUBMITTED_OR_MANIFEST_PRESENT")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (preflight.get("PRE_SUBMISSION_STATUS") != "PASS"
            or seal.get("status") != "PASS_NOT_YET_SUBMITTED"
            or seal.get("pre_submission_status_sha256") != sha256_file(preflight_path)
            or seal.get("sbatch_sha256") != sha256_file(sbatch_path)):
        raise RuntimeError("B2_PRE_SUBMISSION_SEAL_MISMATCH")
    result = subprocess.run(["sbatch", str(sbatch_path)], cwd=PROJECT_ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"SBATCH_SUBMISSION_FAILURE: {result.stderr.strip()}")
    match = re.fullmatch(r"Submitted batch job (\d+)\s*", result.stdout)
    if not match:
        raise RuntimeError(f"UNPARSEABLE_SBATCH_OUTPUT: {result.stdout!r}")
    job_id = match.group(1)
    manifest = {
        "SLURM_SUBMISSION_STATUS": "SUBMITTED", "stage": "C0-B2", "slurm_job_id": job_id,
        "job_name": "stage_c0_b_gpu_b2", "output_root": str(root), "sbatch_path": str(sbatch_path),
        "stdout": str(root / f"logs/stage_c0_b_gpu_b2_{job_id}.out"),
        "stderr": str(root / f"logs/stage_c0_b_gpu_b2_{job_id}.err"),
        "context_count": 200, "generation": False, "new_predictions": False,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
