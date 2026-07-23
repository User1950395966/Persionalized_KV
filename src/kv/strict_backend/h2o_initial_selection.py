"""Strict-backend export for deterministic H2O initial selection."""
from src.kv.h2o_prefill_core import H2OInitialSelection, select_heavy_recent_indices

__all__ = ["H2OInitialSelection", "select_heavy_recent_indices"]
