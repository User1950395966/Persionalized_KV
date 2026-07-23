"""Evaluate bounded strict-KV prerequisites before a later Stage C submission."""
from __future__ import annotations

import argparse
import os

from src.kv.strict_backend.readiness import StrictReadinessState, evaluate_readiness
from src.utils.io import ensure_dir, read_json, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Check strict Stage C prerequisites without submitting Stage C.")
    parser.add_argument("--smoke-output", required=True)
    parser.add_argument("--h2o-output", required=True)
    parser.add_argument("--streaming-output", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def evaluate_gate(smoke: dict, h2o: dict, streaming: dict) -> dict:
    smoke_passed = smoke.get("status") == "SMOKE_PASS"
    h2o_status = str(h2o.get("status", ""))
    streaming_status = str(streaming.get("status", ""))
    readiness = evaluate_readiness(
        model_integrated=True,
        calibration_passed=True,
        micro_sanity_passed=True,
        smoke_passed=smoke_passed,
        h2o_sidechannel_status=h2o_status,
        streaming_long_status=streaming_status,
    )
    checks = {
        "smoke_pass": smoke_passed,
        "h2o_evict_or_score_equivalent": h2o_status in {"SCORE_ALLCLOSE", "EVICTION_EQUIVALENT"},
        "h2o_stage_c_eligible": bool(h2o.get("stage_c_eligible")),
        "streaming_long_pass": streaming_status == "STREAMING_LONG_PASS",
        "formal_strict_names_locked": not bool(smoke.get("formal_strict_names_unlocked")) and not bool(h2o.get("formal_strict_names_unlocked")) and not bool(streaming.get("formal_strict_names_unlocked")),
        "strict_reproduction_still_locked": not bool(smoke.get("strict_reproduction_ready")) and not bool(h2o.get("strict_reproduction_ready")) and not bool(streaming.get("strict_reproduction_ready")),
    }
    status = "PASS" if all(checks.values()) and readiness == StrictReadinessState.READY_FOR_STAGE_C_10SAMPLE_LAMP else "FAIL"
    return {
        "status": status,
        "readiness_state": readiness.value,
        "checks": checks,
        "stage_c_submission_allowed": status == "PASS",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    smoke_path = os.path.join(os.path.abspath(args.smoke_output), "smoke_report.json")
    h2o_path = os.path.join(os.path.abspath(args.h2o_output), "h2o_sidechannel_validation.json")
    streaming_path = os.path.join(os.path.abspath(args.streaming_output), "strict_streamingllm_long_context.json")
    smoke = read_json(smoke_path)
    h2o = read_json(h2o_path)
    streaming = read_json(streaming_path)
    result = evaluate_gate(smoke, h2o, streaming)
    output_dir = os.path.abspath(args.output_dir)
    ensure_dir(output_dir)
    output_path = os.path.join(output_dir, "strict_stage_c_readiness.json")
    write_json(output_path, {
        **result,
        "inputs": {"smoke_report": smoke_path, "h2o_report": h2o_path, "streaming_report": streaming_path},
    })
    gate_status = result["status"]
    readiness_state = result["readiness_state"]
    print(f"status={gate_status} readiness={readiness_state} output={output_path}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
