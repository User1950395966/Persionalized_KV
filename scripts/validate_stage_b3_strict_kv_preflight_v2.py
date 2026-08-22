#!/usr/bin/env python3
"""Run the versioned, read-only Stage B.3 post-run validator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.stage_b3.postrun_validator_v2 import canonical_json, validate, verify_baseline_hashes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, help="Completed immutable Stage B.3 root to read")
    parser.add_argument("--report-path", required=True, help="New report destination outside --output-root")
    parser.add_argument("--baseline-artifact-manifest", help="Correction-root baseline artifact manifest")
    parser.add_argument("--baseline-record-hashes", help="Correction-root baseline per-record hashes")
    parser.add_argument("--hash-check-report-path", help="New baseline-comparison report outside --output-root")
    args = parser.parse_args(argv)
    output_root = Path(args.output_root).resolve()
    report_path = Path(args.report_path).resolve()
    if output_root == report_path or output_root in report_path.parents:
        parser.error("--report-path must be outside the immutable --output-root")
    baseline_args = (args.baseline_artifact_manifest, args.baseline_record_hashes, args.hash_check_report_path)
    if any(baseline_args) and not all(baseline_args):
        parser.error("all three baseline hash-check arguments are required together")
    report = validate(output_root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if all(baseline_args):
        hash_report_path = Path(args.hash_check_report_path).resolve()
        if output_root == hash_report_path or output_root in hash_report_path.parents:
            parser.error("--hash-check-report-path must be outside the immutable --output-root")
        hashes = verify_baseline_hashes(Path(args.baseline_artifact_manifest), Path(args.baseline_record_hashes))
        hash_report_path.parent.mkdir(parents=True, exist_ok=True)
        hash_report_path.write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if hashes["status"] != "PASS":
            report["status"] = "FAIL"
            report["failure_count"] += 1
            report["failures"].append({"check": "read_only_hash_check", "detail": hashes})
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(canonical_json(report))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
