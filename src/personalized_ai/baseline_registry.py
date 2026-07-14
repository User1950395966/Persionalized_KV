"""Registry for Personalized AI baseline runners."""
from __future__ import annotations

from typing import Callable, Dict


def _oppu_kv(ctx, mode: str):
    from src.personalized_ai import oppu

    return oppu.run(ctx, placement="kv", mode=mode)


def _oppu_mlp(ctx, mode: str):
    from src.personalized_ai import oppu

    return oppu.run(ctx, placement="mlp", mode=mode)


def _per_pcs(ctx, mode: str):
    from src.personalized_ai import per_pcs

    return per_pcs.run(ctx, mode=mode)


def _mta(ctx, mode: str):
    from src.personalized_ai import mta

    return mta.run(ctx, mode=mode)


def _proper_stage1(ctx, mode: str):
    from src.personalized_ai import proper

    return proper.run(ctx, stage="proper_stage1", mode=mode)


def _proper_stage2(ctx, mode: str):
    from src.personalized_ai import proper

    return proper.run(ctx, stage="proper_stage2", mode=mode)


def _proper_stage3(ctx, mode: str):
    from src.personalized_ai import proper

    return proper.run(ctx, stage="proper_stage3", mode=mode)


BASELINES: Dict[str, Callable] = {
    "oppu_kv": _oppu_kv,
    "oppu_mlp": _oppu_mlp,
    "per_pcs": _per_pcs,
    "mta": _mta,
    "proper_stage1": _proper_stage1,
    "proper_stage2": _proper_stage2,
    "proper_stage3": _proper_stage3,
}


def run_baseline(name: str, ctx, mode: str):
    if name not in BASELINES:
        raise ValueError(f"Unknown Personalized AI baseline {name!r}. Available: {sorted(BASELINES)}")
    return BASELINES[name](ctx, mode)
