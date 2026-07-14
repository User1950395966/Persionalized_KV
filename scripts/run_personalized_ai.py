"""Slurm-launched runner for Personalized AI baseline reproduction."""
from __future__ import annotations

import argparse
import os

from src.personalized_ai.baseline_registry import BASELINES, run_baseline
from src.personalized_ai.train_utils import load_config, make_output_root, setup_context, write_yaml
from src.utils.io import write_json


def parse_args():
    ap = argparse.ArgumentParser(description="Run Personalized AI baselines.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--mode", choices=["strict_peft", "inference_approx"], default=None)
    ap.add_argument("--max_target_users", type=int, default=None)
    ap.add_argument("--max_sharer_users", type=int, default=None)
    ap.add_argument("--max_anchor_users", type=int, default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.run_id:
        cfg.setdefault("output", {})["run_id"] = args.run_id
    if args.max_samples is not None:
        cfg.setdefault("data", {})["max_samples"] = args.max_samples
    for key in ("max_target_users", "max_sharer_users", "max_anchor_users"):
        val = getattr(args, key)
        if val is not None:
            cfg.setdefault("splits", {})[key] = val
    if args.mode:
        cfg.setdefault("runtime", {})["mode"] = args.mode
    mode = cfg.get("runtime", {}).get("mode", "strict_peft")
    methods = args.methods or cfg.get("methods", list(BASELINES.keys()))
    out_dir = make_output_root(cfg, default_prefix="personalized_ai")
    ctx = setup_context(cfg, out_dir)
    rows = []
    failures = []
    for method in methods:
        ctx.logger.log(f"running method={method} mode={mode}")
        try:
            rows.append(run_baseline(method, ctx, mode))
        except Exception as exc:
            failures.append({"method": method, "error": str(exc)})
            ctx.logger.log(f"FAILED method={method}: {exc}")
            if bool(cfg.get("runtime", {}).get("fail_fast", False)):
                raise
    write_yaml(os.path.join(out_dir, "run_config.yaml"), cfg)
    write_json(os.path.join(out_dir, "run_status.json"), {
        "mode": mode,
        "methods": methods,
        "num_completed": len(rows),
        "failures": failures,
        "output_dir": out_dir,
    })
    print(f"personalized_ai_output={out_dir}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
