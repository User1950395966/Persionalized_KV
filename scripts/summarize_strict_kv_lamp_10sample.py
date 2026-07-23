"""Re-render a compact strict 10-sample LaMP sanity summary from saved artifacts."""
from __future__ import annotations

import argparse
import os

from src.utils.io import read_json, write_csv


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize an existing strict 10-sample LaMP sanity output.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    root = os.path.abspath(args.output_dir)
    aggregate_path = os.path.join(root, "aggregate_results.json")
    check_path = os.path.join(root, "strict_kv_lamp_10sample_check.json")
    if not os.path.exists(aggregate_path) or not os.path.exists(check_path):
        raise FileNotFoundError("aggregate_results.json and strict_kv_lamp_10sample_check.json are required")
    rows = read_json(aggregate_path)
    check = read_json(check_path)
    write_csv(os.path.join(root, "aggregate_results_resummarized.csv"), rows, list(rows[0].keys()) if rows else ["task"])
    status = check.get("status")
    print(f"status={status} rows={len(rows)} output_dir={root}")
    return 0 if check.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
