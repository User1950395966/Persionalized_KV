#!/usr/bin/env python3
"""CLI wrapper for the manifest-derived Stage B.4 shard validator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.stage_b4.chain import atomic_write_json
from src.stage_b4.shard_validator import validate_shard


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-root", required=True)
    parser.add_argument("--shard-id", required=True, type=int)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    report = validate_shard(Path(args.full_data_root), args.shard_id)
    if args.report:
        atomic_write_json(Path(args.report), report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
