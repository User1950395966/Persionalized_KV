"""Prompt-based personalization baselines for LaMP + KV compression."""

from src.prompt_baselines.prompt_baseline_registry import (
    PROMPT_BASELINES,
    build_prompt,
    canonical_prompt_method,
    resolve_prompt_method,
)

__all__ = [
    "PROMPT_BASELINES",
    "build_prompt",
    "canonical_prompt_method",
    "resolve_prompt_method",
]
