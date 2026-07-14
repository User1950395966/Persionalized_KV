"""Run the KV robustness checker with an optional read-only mode."""
from __future__ import annotations

import argparse
import json
import os

from scripts.check_kv_robustness_pilot_v2 import evaluate, write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check KV robustness artifacts.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--no-write", action="store_true", help="Inspect without changing the output directory.")
    args = parser.parse_args(argv)
    report = evaluate(args.output_dir)
    if not args.no_write:
        write_report(args.output_dir, report)
    print(json.dumps({
        "status": report.get("status"),
        "output_dir": os.path.abspath(args.output_dir),
        "failed_items": len(report.get("failed_items", [])),
    }, ensure_ascii=True))
    if report.get("status") == "FAIL":
        raise SystemExit("KV robustness pilot check failed")


if __name__ == "__main__":
    main()
