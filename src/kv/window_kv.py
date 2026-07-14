"""window_kv baseline.

Paper/source: naive sliding-window KV-cache baseline.
Implemented mechanism: keep only the most recent budget tokens' KV cache.
Assumptions: sequence dimension is -2 for all key/value tensors.
Limitations: drops all initial sink tokens and all older heavy-hitter tokens.
"""
from __future__ import annotations

from src.kv.base_cache import KVCachePolicy, gather_past_by_indices


class WindowKVPolicy(KVCachePolicy):
    def __init__(self, kv_budget: int = 1024, **kwargs):
        self.kv_budget = int(kv_budget)
        super().__init__(method="window_kv", kv_budget=kv_budget, **kwargs)

    def _compress(self, past_key_values):
        seq = self._validate_past(past_key_values, context="window_before_compress")
        if seq <= self.kv_budget:
            self._validate_past(past_key_values, budget=self.kv_budget, context="window_within_budget")
            self.retained_kv_len = seq
            return past_key_values
        keep = list(range(seq - self.kv_budget, seq))
        past_key_values = gather_past_by_indices(
            past_key_values,
            keep,
            budget=self.kv_budget,
            expected_num_layers=self.expected_num_layers,
        )
        self.position_ids = [self.position_ids[i] for i in keep]
        self.keep_positions = list(self.position_ids)
        self.retained_kv_len = len(keep)
        return past_key_values

    def compress_prefill(self, past_key_values, attentions=None, input_ids=None):
        self._init_positions_from_past(past_key_values)
        return self._compress(past_key_values)

    def update_decode(self, past_key_values, attentions=None, input_ids=None, step=None):
        self._append_latest_position(past_key_values)
        return self._compress(past_key_values)
