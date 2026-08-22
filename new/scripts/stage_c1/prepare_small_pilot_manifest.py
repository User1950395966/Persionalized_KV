#!/usr/bin/env python3
"""Materialize the deterministic, outcome-blind Stage C1 small-pilot manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


NEW_ROOT = Path(__file__).resolve().parents[2]
B2_ROOT = NEW_ROOT / "outputs/stage_c0_b2_20260815_preflight"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b2-manifest", type=Path, default=B2_ROOT / "manifests/b2_preregistered_context_manifest.jsonl")
    parser.add_argument("--output", type=Path, default=NEW_ROOT / "manifests/stage_c1/small_pilot_manifest.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.b2_manifest.resolve()
    if sha256_file(source) != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_SHA256_MISMATCH")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 200 or len({row["context_id"] for row in rows}) != 200:
        raise RuntimeError("B2_MANIFEST_COUNT_OR_IDENTITY_FAILURE")
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["task"], row["method"]), []).append(row)
    selected = []
    for cell, members in sorted(grouped.items()):
        members = sorted(members, key=lambda row: (int(row["cell_rank"]), row["context_id"]))
        if len(members) != 20:
            raise RuntimeError(f"B2_CELL_SIZE_FAILURE: {cell}")
        for row in members[:10]:
            selected.append({
                "context_id": row["context_id"],
                "task": row["task"],
                "method": row["method"],
                "sample_id": row["sample_id"],
                "cell_rank": row["cell_rank"],
                "preregistered_split": "C1_SMALL_PILOT",
                "source_b2_manifest_sha256": B2_MANIFEST_SHA256,
                "selection_rule": "first_10_by_frozen_cell_rank_with_context_id_tiebreak",
                "gold_used": False,
                "new_predictions": False,
                "generation": False,
            })
    selected.sort(key=lambda row: (row["task"], row["method"], int(row["cell_rank"]), row["context_id"]))
    if len(selected) != 100 or len({row["context_id"] for row in selected}) != 100:
        raise RuntimeError("C1_SMALL_PILOT_COUNT_OR_IDENTITY_FAILURE")
    if args.output.resolve().parent != (NEW_ROOT / "manifests/stage_c1").resolve():
        raise RuntimeError("MANIFEST_OUTPUT_ISOLATION_FAILURE")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    seal = {
        "manifest": str(args.output.resolve()),
        "manifest_sha256": sha256_file(args.output),
        "context_count": len(selected),
        "cell_count": len(grouped),
        "contexts_per_cell": 10,
        "source_b2_manifest_sha256": B2_MANIFEST_SHA256,
        "selection_rule": "first_10_by_frozen_cell_rank_with_context_id_tiebreak",
        "gold_used": False,
        "new_predictions": False,
        "generation": False,
    }
    seal_path = args.output.with_suffix(".seal.json")
    seal_path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
