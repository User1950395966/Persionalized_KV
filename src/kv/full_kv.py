"""full_kv baseline.

Paper/source: no-compression upper-bound baseline for KV-cache experiments.
Implemented mechanism: keep the full KV cache unchanged during prefill and decode.
Assumptions: HuggingFace model returns standard past_key_values.
Limitations: highest memory use; no cache eviction.
"""
from __future__ import annotations

from src.kv.base_cache import KVCachePolicy


class FullKVPolicy(KVCachePolicy):
    def __init__(self, **kwargs):
        super().__init__(method="full_kv", **kwargs)
