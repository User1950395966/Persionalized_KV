"""Verify the immutable Stage B.4 submission seal before any model load."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


class PrelaunchVerificationError(RuntimeError):
    """Raised when a sealed submission input has changed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_submission_seal(output_root: Path) -> dict:
    output_root = output_root.resolve()
    seal_path = output_root / "seals/full_data_submission_seal.json"
    seal_sha_path = output_root / "seals/full_data_submission_seal_sha256.txt"
    if not seal_path.is_file() or not seal_sha_path.is_file():
        raise PrelaunchVerificationError("submission seal or detached SHA-256 is missing")
    expected_seal_sha = seal_sha_path.read_text(encoding="utf-8").split()[0]
    actual_seal_sha = sha256_file(seal_path)
    if expected_seal_sha != actual_seal_sha:
        raise PrelaunchVerificationError(
            f"submission seal identity mismatch: expected={expected_seal_sha} actual={actual_seal_sha}"
        )
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    mismatches = []
    for entry in seal.get("files", []):
        path = Path(str(entry["path"]))
        actual = sha256_file(path) if path.is_file() else None
        if actual != entry.get("sha256"):
            mismatches.append({"path": str(path), "expected": entry.get("sha256"), "actual": actual})
    if mismatches:
        raise PrelaunchVerificationError(f"sealed submission files changed: {mismatches[:5]}")
    if seal.get("logical_unit_count") != 40208 or seal.get("execution_key_count") != 120624:
        raise PrelaunchVerificationError("sealed full-data matrix is not 40,208 x 3")
    if seal.get("planned_shard_count") != 57 or seal.get("array_spec") != "0-56%1":
        raise PrelaunchVerificationError("sealed shard/array contract mismatch")
    return {
        "status": "PASS",
        "submission_seal_sha256": actual_seal_sha,
        "verified_file_count": len(seal.get("files", [])),
        "logical_unit_count": 40208,
        "execution_key_count": 120624,
        "planned_shard_count": 57,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--activate-global-stop-on-failure", action="store_true")
    args = parser.parse_args(argv)
    output_root = Path(args.output_root)
    try:
        report = verify_submission_seal(output_root)
    except Exception as exc:
        if args.activate_global_stop_on_failure:
            from src.stage_b4.global_stop import write_global_stop
            write_global_stop(
                output_root / "control/GLOBAL_STOP.json",
                reason="runtime_source_seal_mismatch",
                detail=f"{type(exc).__name__}: {exc}",
                shard_id=None,
            )
        raise
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
