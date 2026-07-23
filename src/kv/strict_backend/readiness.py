"""Strict-KV readiness states and conservative transition rules."""
from __future__ import annotations

from enum import Enum


class StrictReadinessState(str, Enum):
    CANDIDATE_ONLY = "CANDIDATE_ONLY"
    MODEL_INTEGRATED = "MODEL_INTEGRATED"
    CALIBRATION_FAILED = "CALIBRATION_FAILED"
    MICRO_SANITY_FAILED = "MICRO_SANITY_FAILED"
    # Retained only to read historical reports such as the Qwen micro sanity.
    READY_FOR_LAMP10 = "READY_FOR_LAMP10"
    READY_FOR_10SAMPLE_LAMP_SANITY = "READY_FOR_10SAMPLE_LAMP_SANITY"
    SMOKE_PASS = "SMOKE_PASS"
    SMOKE_FAILED = "SMOKE_FAILED"
    READY_FOR_STAGE_C_10SAMPLE_LAMP = "READY_FOR_STAGE_C_10SAMPLE_LAMP"
    READY_FOR_STRICT_VALIDATION = "READY_FOR_STRICT_VALIDATION"
    PREFLIGHT_FAILED = "PREFLIGHT_FAILED"
    STAGE_C_SUBMITTED = "STAGE_C_SUBMITTED"
    STAGE_C_RUN_FAILED = "STAGE_C_RUN_FAILED"
    STAGE_C_SANITY_FAILED = "STAGE_C_SANITY_FAILED"
    READY_FOR_STRICT_REPRODUCTION_AUDIT = "READY_FOR_STRICT_REPRODUCTION_AUDIT"
    STRICT_REPRODUCTION_READY = "STRICT_REPRODUCTION_READY"


LEGACY_READINESS_ALIASES = {
    StrictReadinessState.READY_FOR_LAMP10.value: StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY.value,
}


def normalize_readiness_state(value: str | StrictReadinessState) -> StrictReadinessState:
    """Map historical readiness labels to the unambiguous current terminology."""
    raw = value.value if isinstance(value, StrictReadinessState) else str(value)
    raw = LEGACY_READINESS_ALIASES.get(raw, raw)
    return StrictReadinessState(raw)


def evaluate_readiness(
    *,
    model_integrated: bool,
    calibration_passed: bool | None,
    micro_sanity_passed: bool | None,
    lamp10_passed: bool = False,
    lamp_10sample_sanity_passed: bool | None = None,
    smoke_passed: bool | None = None,
    h2o_sidechannel_status: str | None = None,
    streaming_long_status: str | None = None,
    paper_algorithm_audit_passed: bool = False,
    full_experiment_checks_passed: bool = False,
) -> StrictReadinessState:
    """Evaluate readiness without allowing micro sanity to imply strict readiness."""
    if not model_integrated:
        return StrictReadinessState.CANDIDATE_ONLY
    if calibration_passed is False:
        return StrictReadinessState.CALIBRATION_FAILED
    if calibration_passed is None:
        return StrictReadinessState.MODEL_INTEGRATED
    if micro_sanity_passed is False:
        return StrictReadinessState.MICRO_SANITY_FAILED
    if micro_sanity_passed is None:
        return StrictReadinessState.MODEL_INTEGRATED
    # ``lamp10_passed`` remains accepted so older callers do not break. New
    # callers use the task-unambiguous 10-sample LaMP sanity wording.
    lamp_sanity_passed = lamp10_passed if lamp_10sample_sanity_passed is None else lamp_10sample_sanity_passed
    if lamp_sanity_passed:
        if paper_algorithm_audit_passed and full_experiment_checks_passed:
            return StrictReadinessState.STRICT_REPRODUCTION_READY
        return StrictReadinessState.READY_FOR_STRICT_VALIDATION
    if smoke_passed is False:
        return StrictReadinessState.SMOKE_FAILED
    if smoke_passed is None:
        return StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY
    h2o_ok = str(h2o_sidechannel_status or "") in {"SCORE_ALLCLOSE", "EVICTION_EQUIVALENT"}
    streaming_ok = str(streaming_long_status or "") == "STREAMING_LONG_PASS"
    if h2o_ok and streaming_ok:
        return StrictReadinessState.READY_FOR_STAGE_C_10SAMPLE_LAMP
    return StrictReadinessState.SMOKE_PASS
