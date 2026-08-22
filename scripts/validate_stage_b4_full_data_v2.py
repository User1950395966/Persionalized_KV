#!/usr/bin/env python3
"""Stage B.4 full-data validator with optional failure-file semantics.

The frozen v1 validator unconditionally opens per-worker ``failures.jsonl``
files.  Successful workers do not create those optional files, so v1 raises
before validating otherwise complete results.  V2 changes only that reader
contract: an absent failure file means zero failures, while every existing
file and every non-failure artifact is still read with the strict parser.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import validate_stage_b4_full_data as v1
from src.stage_b4.runtime_contract import read_jsonl as strict_read_jsonl


VALIDATOR_NAME = "stage_b4_full_data_postrun_validator_v2_optional_failure_files"
VALIDATOR_VERSION = 2
SEMANTIC_CHANGE_ID = "stage_b4_absent_optional_failure_file_means_zero_failures"


def _is_optional_failure_path(path: Path) -> bool:
    return path.name == "failures.jsonl" and (
        path.parent.name == "failures" or path.parent.parent.name == "workers"
    )


def _read_jsonl(path: Path) -> list[dict]:
    if _is_optional_failure_path(path) and not path.is_file():
        return []
    return strict_read_jsonl(path)


def validate(output_root: Path) -> dict:
    original_reader = v1.read_jsonl
    v1.read_jsonl = _read_jsonl
    try:
        report = v1.validate(output_root)
    finally:
        v1.read_jsonl = original_reader
    report.update({
        "validator_name": VALIDATOR_NAME,
        "validator_version": VALIDATOR_VERSION,
        "semantic_change_id": SEMANTIC_CHANGE_ID,
        "semantic_parent_validator": v1.VALIDATOR_NAME,
        "semantic_parent_version": v1.VALIDATOR_VERSION,
        "optional_failure_file_semantics": "absent means zero failures; present malformed files fail closed",
    })
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = validate(args.output_root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
