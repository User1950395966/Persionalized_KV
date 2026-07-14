"""H2O shared-index approximation.

This keeps heavy hitters plus recent tokens using accumulated attention scores,
but averages attention across layers and heads and applies one shared keep-index
set to every layer. Report it as h2o_shared / h2o_approx, not strict H2O.
"""
from __future__ import annotations

from typing import Dict, List

import torch

from src.kv.base_cache import KVCachePolicy, gather_past_by_indices, past_key_value_layers


class H2OPolicy(KVCachePolicy):
    def __init__(self, kv_budget: int = 1024, heavy_ratio: float = 0.5, recent_ratio: float = 0.5, **kwargs):
        # kv_budget 对应 H2O 论文中的 KV cache budget：
        # 即推理过程中最多允许保留多少个 token 的 KV cache。
        self.kv_budget = int(kv_budget)

        # heavy_ratio 对应 H2O 中 Heavy Hitter 部分的预算比例：
        # 用于保留累计 attention score 较高的历史 token。
        self.heavy_ratio = float(heavy_ratio)

        # recent_ratio 对应 H2O 中 Recent Token 部分的预算比例：
        # 用于保留最近生成/最近出现的 token，保证局部上下文连续性。
        self.recent_ratio = float(recent_ratio)

        # 将 heavy_ratio 和 recent_ratio 归一化，
        # 对应论文中将有限 cache budget 分配给 heavy hitters 和 recent tokens 两类 token。
        total = self.heavy_ratio + self.recent_ratio
        if total <= 0:
            self.heavy_ratio, self.recent_ratio = 0.5, 0.5
        else:
            self.heavy_ratio /= total
            self.recent_ratio /= total

        # score_by_position 存储每个历史 token 的累计 attention score。
        # 这对应 H2O 论文中的 accumulated attention scores：
        # token 被后续生成过程关注得越多，分数越高，越可能成为 heavy hitter。
        self.score_by_position: Dict[int, float] = {}

        # last_debug 用于记录当前 H2O 近似策略的调试信息，
        # 方便实验报告中说明当前实现并非 strict H2O，而是 shared-index approximation。
        self.last_debug = {}

        # 记录 HuggingFace 返回的 attention shape，
        # 用于检查当前模型是否真的返回了可用于 H2O 统计的 attentions。
        self.last_attention_shape = None

        # method="h2o_shared" 明确说明这是共享 keep indices 的 H2O 近似版本，
        # 而不是论文原始严格实现。
        super().__init__(method="h2o_shared", kv_budget=kv_budget, requires_attentions=True, **kwargs)

        # Missing attention tensors must invalidate this policy instead of
        # silently falling back to deterministic tie-breaking.
        self.attn_backend = None
        self._attention_calls = 0
        self._valid_attention_calls = 0
        self._attention_layer_counts: List[int] = []
        self._attention_shape_summaries: List[List[int]] = []

    def reset(self):
        # 重置父类 KV cache policy 的状态。
        super().reset()

        # 清空累计 attention score。
        # 对应一次新的生成任务开始时，H2O 的历史 token 重要性统计需要重新开始。
        self.score_by_position = {}

        # 清空调试信息。
        self.last_debug = {}

        # 清空 attention shape 记录。
        self.last_attention_shape = None
        self._attention_calls = 0
        self._valid_attention_calls = 0
        self._attention_layer_counts = []
        self._attention_shape_summaries = []

    def set_attention_backend(self, backend: str) -> None:
        self.attn_backend = str(backend or "")

    def _attention_validation(self) -> dict:
        values = [float(value) for value in self.score_by_position.values()]
        if values:
            nonzero_rate = sum(abs(value) > 0.0 for value in values) / len(values)
            average = sum(values) / len(values)
            score_std = (sum((value - average) ** 2 for value in values) / len(values)) ** 0.5
        else:
            nonzero_rate = 0.0
            score_std = 0.0
        short_sequence_exception = self.original_seq_len <= 2
        has_attention_stats = self._attention_calls > 0 and bool(self._attention_layer_counts)
        valid_attention_stats = (
            has_attention_stats
            and self._valid_attention_calls == self._attention_calls
            and (short_sequence_exception or (nonzero_rate > 0.0 and score_std > 0.0))
        )
        return {
            "attn_backend": self.attn_backend,
            "has_attention_stats": has_attention_stats,
            "valid_attention_stats": valid_attention_stats,
            "num_attention_layers": max(self._attention_layer_counts, default=0),
            "attention_shape_summary": {
                "observed_shapes": self._attention_shape_summaries[:4],
                "attention_calls": self._attention_calls,
                "valid_attention_calls": self._valid_attention_calls,
            },
            "heavy_score_nonzero_rate": round(nonzero_rate, 8),
            "heavy_score_std": round(score_std, 8),
            "short_sequence_exception": short_sequence_exception,
        }

    def assert_attention_stats_valid(self) -> None:
        summary = self._attention_validation()
        if not summary["has_attention_stats"]:
            raise RuntimeError("h2o_shared requires non-empty attention statistics")
        if not summary["valid_attention_stats"]:
            raise RuntimeError(
                "h2o_shared attention statistics are invalid: "
                f"nonzero_rate={summary['heavy_score_nonzero_rate']} std={summary['heavy_score_std']}"
            )

    def _budgets(self):
        # recent_budget 对应 H2O 中 recent tokens 的保留窗口大小。
        # 至少保留 1 个 recent token，避免 recent 区域为空。
        recent_budget = max(1, int(self.kv_budget * self.recent_ratio))

        # heavy_budget 对应 H2O 中 heavy hitters 的保留数量。
        # 总预算 kv_budget 被拆成 heavy_budget + recent_budget。
        heavy_budget = max(0, self.kv_budget - recent_budget)

        return heavy_budget, recent_budget

    def _init_scores(self):
        # 为当前 KV cache 中的每个 position 初始化累计 attention score。
        # 对应 H2O 对每个历史 token 维护一个重要性分数。
        for pos in self.position_ids:
            self.score_by_position.setdefault(int(pos), 0.0)

    def _attention_vector(self, attentions, key_len: int):
        # 该函数从 HuggingFace 返回的 attentions 中提取当前 step 对历史 key tokens 的 attention 分布。
        # H2O 论文使用 attention score 作为 token 重要性估计。
        self.last_attention_shape = None
        self._attention_calls += 1
        if attentions is None:
            raise RuntimeError("h2o_shared requires output_attentions=True, but attentions were None")
        try:
            attention_layers = list(attentions)
        except TypeError as exc:
            raise RuntimeError("h2o_shared received a non-iterable attention output") from exc
        if not attention_layers:
            raise RuntimeError("h2o_shared received an empty attention output")

        vals = []
        valid_layer_count = 0
        for layer_index, layer_attn in enumerate(attention_layers):
            # HuggingFace decoder attention 通常为 [batch, heads, query_len, key_len]。
            # 如果该层没有返回 attention 或维度不符合预期，则跳过。
            if layer_attn is None:
                continue
            if not isinstance(layer_attn, torch.Tensor) or layer_attn.dim() != 4:
                raise RuntimeError(f"h2o_shared attention layer {layer_index} has invalid shape")
            if layer_attn.shape[0] < 1 or layer_attn.shape[1] < 1 or layer_attn.shape[2] < 1:
                raise RuntimeError(f"h2o_shared attention layer {layer_index} is empty")
            if int(layer_attn.shape[-1]) < key_len:
                raise RuntimeError(
                    f"h2o_shared attention key length {layer_attn.shape[-1]} is shorter than cache length {key_len}"
                )

            # 记录第一层有效 attention 的 shape，便于后续 debug。
            if self.last_attention_shape is None:
                self.last_attention_shape = list(layer_attn.shape)
            if list(layer_attn.shape) not in self._attention_shape_summaries:
                self._attention_shape_summaries.append(list(layer_attn.shape))

            # 这里取 layer_attn[0, :, -1, :key_len]：
            # batch 维度固定取第 0 个样本；
            # heads 维度保留所有 head；
            # query 维度取最后一个 query token；
            # key 维度取当前 KV cache 中所有 key token。
            #
            # 对应 H2O decode 阶段：
            # 使用当前生成 token 对历史 token 的 attention 来更新历史 token 的重要性。
            #
            # 注意：这里对所有 head 求 mean(dim=0)，属于实现近似。
            # strict H2O 可以更细粒度地按 layer/head 维护分数；
            # 当前代码是 mean_across_heads。
            vector = layer_attn[0, :, -1, :key_len].detach().float().mean(dim=0)
            if vector.numel() != key_len or not torch.isfinite(vector).all():
                raise RuntimeError("h2o_shared attention vector is empty or non-finite")
            vals.append(vector)
            valid_layer_count += 1

        if not vals:
            raise RuntimeError("h2o_shared received no usable attention layers")

        # 对所有 layer 的 attention vector 再求平均。
        # 这对应当前实现的 shared-index approximation：
        # 将不同层的 attention score 平均成一个全局 token 分数。
        #
        # 这不是 strict H2O 的 layer-wise / head-wise 独立选择，
        # 而是跨层、跨头平均后得到统一分数。
        vector = torch.stack(vals, dim=0).mean(dim=0)
        if vector.numel() != key_len:
            raise RuntimeError("h2o_shared attention score length does not match the KV cache")
        if key_len > 2 and not torch.any(vector != 0):
            raise RuntimeError("h2o_shared attention scores are all zero for a non-trivial sequence")
        self._valid_attention_calls += 1
        self._attention_layer_counts.append(valid_layer_count)
        return vector

    def _update_scores_from_attention(self, attentions) -> None:
        # key_len 是当前 KV cache 中 token 数量。
        key_len = len(self.position_ids)

        # 获取当前 step 的 attention vector。
        # 该 vector 中每个元素对应一个历史 position 的当前 attention contribution。
        attn = self._attention_vector(attentions, key_len)
        if attn is None:
            return

        # 将当前 step 的 attention contribution 累加到 score_by_position。
        # 这对应 H2O 论文中的 accumulated attention score：
        # 每个 token 的重要性不是单步 attention，而是随 decode 过程持续累积。
        for idx, pos in enumerate(self.position_ids[: int(attn.shape[0])]):
            self.score_by_position[int(pos)] = self.score_by_position.get(int(pos), 0.0) + float(attn[idx].item())

    def _debug_base(self):
        # 计算 heavy / recent 两部分预算，用于记录实验语义。
        heavy_budget, recent_budget = self._budgets()

        return {
            # 明确说明该方法是 H2O shared-index 近似，
            # 即使用 H2O 的 heavy hitter + recent 思想，
            # 但不是论文 strict implementation。
            "method_semantics": "h2o_shared_index_approx",

            # attention score 来源：
            # 对应 H2O 的核心依据，即推理过程中返回的 attention statistics。
            "attention_score_source": "accumulated decode attentions returned by HuggingFace output_attentions",

            # 当前实现对 layer 维度求平均。
            # 这是近似点之一，不是严格 layer-wise H2O。
            "attention_score_layer_reduction": "mean_across_layers",

            # 当前实现对 head 维度求平均。
            # 这是近似点之一，不是严格 head-wise H2O。
            "attention_score_head_reduction": "mean_across_heads",

            # 所有层共享同一组 keep indices。
            # 这是 h2o_shared / h2o_approx 与 strict H2O 的关键区别。
            "shared_keep_indices_across_layers": True,

            # 表示当前没有做 layer/head 独立 token selection。
            "layer_head_independent_selection": False,

            # heavy_budget 对应 heavy hitters 的 cache 预算。
            "heavy_budget": heavy_budget,

            # recent_budget 对应 recent tokens 的 cache 预算。
            "recent_budget": recent_budget,

            # 总 KV cache budget。
            "kv_budget": self.kv_budget,
        }

    def _kv_shapes(self, past_key_values):
        # 从 past_key_values 中取出每层 KV。
        # 用于 debug 当前压缩前后 KV cache 的 shape 是否符合预期。
        layers = past_key_value_layers(past_key_values)
        if not layers:
            return None, None

        # 返回第 0 层 key/value 的 shape。
        # 对于 GQA/MQA/标准 MHA，需要确认 seq_len 维度是否与 gather_past_by_indices 一致。
        return list(layers[0][0].shape), list(layers[0][1].shape)

    def _compress(self, past_key_values):
        # 校验当前 past_key_values 的 sequence length。
        # seq 对应当前 KV cache 中已经缓存的 token 数。
        seq = self._validate_past(past_key_values, context="h2o_shared_before_compress")

        # 记录压缩前 key/value shape。
        key_shape, value_shape = self._kv_shapes(past_key_values)

        # 初始化 debug 信息，明确记录当前实现与 H2O 论文机制的对应关系和近似点。
        debug = self._debug_base()
        debug.update({
            "key_shape_before": key_shape,
            "value_shape_before": value_shape,
            "attention_shape": self.last_attention_shape,
        })

        # 如果当前 KV cache 长度没有超过预算，则不需要 eviction。
        # 对应 H2O 中：只有 cache 超过 budget 时才触发 token eviction。
        if seq <= self.kv_budget:
            self._validate_past(past_key_values, budget=self.kv_budget, context="h2o_shared_within_budget")
            self.retained_kv_len = seq

            # 当前所有 positions 都被保留。
            self.keep_positions = list(self.position_ids)

            debug.update({
                "current_cache_len": seq,
                "pre_prune_cache_seq_len": seq,
                "cache_seq_len": seq,

                # 未触发压缩时，没有实际 recent/heavy eviction selection。
                "recent_indices": [],
                "heavy_indices": [],

                # keep_indices 为当前所有 position。
                "keep_indices": list(self.position_ids),

                "num_heavy": 0,
                "num_recent": 0,
                "retained_length": seq,
                "num_kept_tokens": seq,
                "num_evicted_tokens": 0,
                "budget_satisfied": seq <= self.kv_budget,
                "key_shape": key_shape,
                "value_shape": value_shape,
            })
            self.last_debug = debug
            return past_key_values

        # 如果超过预算，则触发 H2O-style eviction。
        # 先划分 heavy 和 recent 两类预算。
        heavy_budget, recent_budget = self._budgets()

        # recent_local 对应 H2O 中的 recent tokens：
        # 直接保留最近 recent_budget 个 token，保证短期上下文连续性。
        recent_local = list(range(max(0, seq - recent_budget), seq))
        recent_set = set(recent_local)

        # heavy_candidates 是除 recent tokens 之外的候选历史 token。
        # H2O 中 heavy hitter 主要从较早历史 token 中选择，recent token 已经被单独保留。
        heavy_candidates = [i for i in range(seq) if i not in recent_set]

        candidate_scores = [self.score_by_position.get(int(self.position_ids[i]), 0.0) for i in heavy_candidates]
        if candidate_scores and not any(abs(score) > 0.0 for score in candidate_scores):
            raise RuntimeError("h2o_shared cannot select heavy hitters from all-zero attention scores")

        # 按累计 attention score 从高到低排序，选择 top-heavy_budget 个 token。
        # 这对应 H2O 的 Heavy Hitter Oracle 思想：
        # attention 累计分数越高，说明该 token 在生成过程中越重要，越应该保留。
        heavy_ranked = sorted(
            heavy_candidates,
            key=lambda i: self.score_by_position.get(int(self.position_ids[i]), 0.0),
            reverse=True,
        )[:heavy_budget]

        # 合并 heavy hitters 和 recent tokens。
        # 这对应 H2O 的核心 cache retention 结构：
        # keep = heavy hitters + recent tokens。
        keep = sorted(set(heavy_ranked + recent_local))

        # 如果由于去重或边界情况导致 keep 数量不足，则继续从 heavy_candidates 中补足。
        # 这保证最终尽可能使用满 kv_budget。
        if len(keep) < min(self.kv_budget, seq):
            existing = set(keep)
            for i in sorted(heavy_candidates, key=lambda j: self.score_by_position.get(int(self.position_ids[j]), 0.0), reverse=True):
                if i not in existing:
                    keep.append(i)
                    existing.add(i)
                if len(keep) >= min(self.kv_budget, seq):
                    break
            keep = sorted(keep)

        # 将局部 cache index 转换为全局 position id。
        # position id 用于记录被保留 token 的原始位置。
        keep_positions = [int(self.position_ids[i]) for i in keep]

        debug.update({
            "current_cache_len": seq,
            "pre_prune_cache_seq_len": seq,

            # recent_indices 记录被 recent window 保留的 token positions。
            # 对应 H2O 的 recent tokens。
            "recent_indices": [int(self.position_ids[i]) for i in recent_local],

            # heavy_indices 记录被 accumulated attention score 选中的 token positions。
            # 对应 H2O 的 heavy hitters。
            "heavy_indices": [int(self.position_ids[i]) for i in heavy_ranked],

            # keep_indices 是最终保留的 token positions。
            # 对应 H2O eviction 后留下的 KV cache token 集合。
            "keep_indices": keep_positions,

            "num_heavy": len(heavy_ranked),
            "num_recent": len(recent_local),
            "retained_length": len(keep),
            "num_kept_tokens": len(keep),
            "num_evicted_tokens": seq - len(keep),
        })

        # 真正执行 KV cache 压缩：
        # 只保留 keep 中指定 index 对应的 key/value。
        # 这对应 H2O 的 KV cache eviction 操作。
        #
        # 注意：当前 keep indices 对所有 layer 共享，
        # 因此这是 shared-index approximation，而不是每层独立选择。
        past_key_values = gather_past_by_indices(
            past_key_values,
            keep,
            budget=self.kv_budget,
            expected_num_layers=self.expected_num_layers,
        )

        # 更新当前 cache 中保留的 position ids。
        # 后续 decode step 的 attention score 会继续基于这些 position 累计。
        self.position_ids = keep_positions

        # 记录当前保留位置。
        self.keep_positions = list(self.position_ids)

        # 记录压缩后实际保留的 KV 长度。
        self.retained_kv_len = len(keep)

        # 再次校验压缩后的 past_key_values 是否满足预算。
        debug["cache_seq_len"] = self._validate_past(
            past_key_values, budget=self.kv_budget, context="h2o_shared_after_compress"
        )

        # 记录压缩后 key/value shape。
        key_shape_after, value_shape_after = self._kv_shapes(past_key_values)
        debug["key_shape"] = key_shape_after
        debug["value_shape"] = value_shape_after

        # 记录预算是否满足。
        debug["budget_satisfied"] = debug["cache_seq_len"] <= self.kv_budget

        # 保存 debug 信息，方便实验日志输出。
        self.last_debug = debug

        return past_key_values

    def compress_prefill(self, past_key_values, attentions=None, input_ids=None):
        # prefill 阶段：模型已经处理完整输入 prompt，生成初始 past_key_values。
        # H2O 需要在初始 cache 超过预算时进行第一次压缩。
        self._init_positions_from_past(past_key_values)

        # 初始化每个 position 的累计 attention score。
        self._init_scores()

        # 使用 prefill 返回的 attentions 初始化 token 重要性。
        # 注意：当前 _attention_vector 取最后一个 query token 的 attention，
        # 因此这是 prefill 阶段的近似实现。
        self._update_scores_from_attention(attentions)

        # 根据 heavy hitter + recent token 规则执行压缩。
        return self._compress(past_key_values)

    def update_decode(self, past_key_values, attentions=None, input_ids=None, step=None):
        # decode 阶段：每生成一个新 token 后，past_key_values 会增长。
        # 这里将最新 token 的 position 加入 position_ids。
        self._append_latest_position(past_key_values)

        # 为新加入的 position 初始化累计 attention score。
        self._init_scores()

        # 使用当前 decode step 的 attention 更新所有历史 token 的累计分数。
        # 对应 H2O 的 local statistics：
        # 根据当前可见 attention 统计近似未来 token 重要性。
        self._update_scores_from_attention(attentions)

        # 如果 cache 超过预算，则执行 H2O-style eviction。
        return self._compress(past_key_values)

    def stats(self) -> dict:
        # 获取父类统计信息。
        out = super().stats()

        # 追加 H2O shared-index approximation 的方法统计。
        out.update({
            # 方法名明确标记为 h2o_shared，而不是 strict H2O。
            "method": "h2o_shared",

            # heavy_ratio / recent_ratio 对应 H2O 中 heavy hitters 与 recent tokens 的预算分配。
            "heavy_ratio": self.heavy_ratio,
            "recent_ratio": self.recent_ratio,

            # 当前累计 tracking 过 attention score 的 token 数。
            "heavy_score_tracked_tokens": len(self.score_by_position),

            # 说明所有层共享同一组 keep indices。
            # 这是当前实现相对 strict H2O 的主要近似。
            "shared_keep_indices_across_layers": True,
        })
        out.update(self._attention_validation())
        out.update({
            "heavy_indices_count": len(self.last_debug.get("heavy_indices", []) or []),
            "recent_indices_count": len(self.last_debug.get("recent_indices", []) or []),
        })
        return out