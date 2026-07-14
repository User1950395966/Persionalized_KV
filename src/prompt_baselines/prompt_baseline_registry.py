"""Registry for prompt-based personalization baselines."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from src.prompt_baselines.icl import build_icl_prompt
from src.prompt_baselines.pag import (
    build_majority_profile_pag_prompt,
    build_pag_baseline_prompt,
    build_proper_style_pag_prompt,
)
from src.prompt_baselines.prompt_templates import build_instruction_prompt
from src.prompt_baselines.rag import build_rag_prompt


@dataclass(frozen=True)
class PromptMethodSpec:
    raw_name: str
    method: str
    display_name: str
    overrides: dict


def _no_profile(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return {
        "prompt": build_instruction_prompt(task, sample, cfg, history_text=""),
        "selected_history_ids": [],
        "retrieved_history_ids": [],
        "history_candidate_ids": [],
        "retrieval_scores": [],
        "history_text": "",
        "profile": "",
        "profile_prompt": "",
        "history_source": "none",
    }


def _icl(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_icl_prompt(sample, task, cfg)


def _rag(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_rag_prompt(sample, task, cfg)


def _pag(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_majority_profile_pag_prompt(sample, task, cfg, profiles or {})


def _majority_profile_pag(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_majority_profile_pag_prompt(sample, task, cfg, profiles or {})


def _proper_style_pag(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_proper_style_pag_prompt(sample, task, cfg, profiles or {})


def _pag_rag(sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    return build_pag_baseline_prompt(sample, task, cfg, profiles or {}, use_rag=True)


PROMPT_BASELINES: Dict[str, Callable[[dict, str, dict, dict | None], dict]] = {
    "no_profile": _no_profile,
    "icl": _icl,
    "rag": _rag,
    "pag": _pag,
    "majority_profile_pag": _majority_profile_pag,
    "proper_style_pag": _proper_style_pag,
    "pag_rag": _pag_rag,
}


def resolve_prompt_method(name: str, cfg: dict | None = None) -> PromptMethodSpec:
    cfg = cfg or {}
    raw = str(name).strip().lower()
    overrides = {}
    if raw in {"no_profile", "none"}:
        return PromptMethodSpec(raw, "no_profile", "no_profile", overrides)
    if raw in {"icl_random", "icl_random_k", "random_icl"}:
        overrides["icl_strategy"] = "random"
        return PromptMethodSpec(raw, "icl", "icl_random", overrides)
    if raw in {"icl_recent", "icl_recent_k", "recent_icl"}:
        overrides["icl_strategy"] = "recent"
        return PromptMethodSpec(raw, "icl", "icl_recent", overrides)
    if raw == "icl":
        strategy = str(cfg.get("icl_strategy", "recent")).lower()
        if strategy not in {"random", "recent"}:
            raise ValueError(f"Unknown ICL strategy: {strategy}")
        return PromptMethodSpec(raw, "icl", f"icl_{strategy}", {"icl_strategy": strategy})
    if raw == "rag":
        return PromptMethodSpec(raw, "rag", "rag", overrides)
    if raw == "pag":
        return PromptMethodSpec(raw, "majority_profile_pag", "majority_profile_pag", overrides)
    if raw in {"majority_profile_pag", "weak_profile_pag"}:
        return PromptMethodSpec(raw, "majority_profile_pag", "majority_profile_pag", overrides)
    if raw in {"proper_style_pag", "rich_profile_rag_pag"}:
        overrides["proper_style_pag_k"] = int(cfg.get("proper_style_pag_k", cfg.get("proper_style_pag_retrieval_k", 1)) or 1)
        return PromptMethodSpec(raw, "proper_style_pag", "proper_style_pag", overrides)
    if raw in {"pag_rag", "pag+rag", "pag-rag"}:
        return PromptMethodSpec(raw, "pag_rag", "pag_rag", overrides)
    raise ValueError(f"Unknown prompt_method: {name}")


def canonical_prompt_method(name: str, cfg: dict | None = None) -> str:
    return resolve_prompt_method(name, cfg).display_name


def build_prompt(spec: PromptMethodSpec, sample: dict, task: str, cfg: dict, profiles: dict | None = None) -> dict:
    merged = dict(cfg)
    merged.update(spec.overrides)
    builder = PROMPT_BASELINES[spec.method]
    row = builder(sample, task, merged, profiles)
    row["prompt_method"] = spec.display_name
    row["prompt_method_base"] = spec.method
    return row
