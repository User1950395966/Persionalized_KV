"""Diagnostics that are deliberately separate from paper-facing KV policies."""

from .invalid_outputs import (
    INVALID_STATUSES,
    extract_invalid_cases,
    first_divergence,
    pair_records,
)
from .regions import (
    COMPRESSIBLE_REGION_NAMES,
    PromptRegionMap,
    build_prompt_region_map,
    protected_token_indices,
    region_retention,
)

__all__ = [
    "COMPRESSIBLE_REGION_NAMES",
    "INVALID_STATUSES",
    "PromptRegionMap",
    "build_prompt_region_map",
    "extract_invalid_cases",
    "first_divergence",
    "pair_records",
    "protected_token_indices",
    "region_retention",
]
