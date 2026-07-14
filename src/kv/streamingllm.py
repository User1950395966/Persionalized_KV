"""StreamingLLM approximation using HuggingFace KV pruning.

This keeps attention sinks plus recent KV entries, but it does not implement
StreamingLLM's pre-RoPE key cache and rolling positional re-indexing. Report it
as streamingllm_approx / streamingllm_hf_prune, not strict StreamingLLM.
"""
from __future__ import annotations

from src.kv.base_cache import KVCachePolicy, gather_past_by_indices, past_key_value_layers


class StreamingLLMPolicy(KVCachePolicy):
    def __init__(self, kv_budget: int = 1024, sink_size: int = 4, recent_size=None, **kwargs):
        # sink_size 对应 StreamingLLM 论文中的 attention sinks：
        # 论文观察到序列最前面的少量 token 会持续获得较高 attention，
        # 即使它们与当前语义不一定直接相关，也对维持 attention 分布稳定非常重要。
        # StreamingLLM 通常保留最前面的几个 sink tokens，例如前 4 个 token。
        self.sink_size = int(sink_size)

        # kv_budget 对应推理时允许保留的 KV cache 总预算。
        # 在 StreamingLLM 思路中，这个预算主要被拆成两部分：
        # 1. 开头的 attention sinks；
        # 2. 最近窗口 recent tokens。
        self.kv_budget = int(kv_budget)

        # 如果没有显式传入 recent_size，则用 kv_budget - sink_size 作为 recent window 大小。
        # 这对应 StreamingLLM 的核心结构：
        # 固定保留 attention sinks，同时保留最近一段 token 作为 sliding window。
        if recent_size is None:
            self.recent_size = max(0, self.kv_budget - self.sink_size)

            # 标记 recent_size 不是用户显式指定的，而是由 kv_budget 自动推导。
            self.recent_size_explicit = False
        else:
            # 如果用户显式指定 recent_size，则 recent window 大小直接使用该值。
            self.recent_size = int(recent_size)

            # 标记 recent_size 是显式指定。
            self.recent_size_explicit = True

            # 显式指定 recent_size 时，总预算被重设为 sink_size + recent_size。
            # 对应 StreamingLLM 的保留结构：attention sinks + recent window。
            self.kv_budget = self.sink_size + self.recent_size

        # last_debug 用于记录压缩前后保留了哪些 token、
        # 是否进行了 RoPE re-index 等信息。
        # 当前实现明确是 HuggingFace KV pruning approximation。
        self.last_debug = {}

        # method="streamingllm_approx" 明确说明：
        # 当前代码只实现 attention sinks + recent KV pruning，
        # 没有实现 StreamingLLM 论文中的完整位置重映射机制。
        super().__init__(method="streamingllm_approx", kv_budget=self.kv_budget, **kwargs)

    def reset(self):
        # 重置父类中的 KV policy 状态，例如 position_ids、keep_positions 等。
        super().reset()

        # 清空 debug 信息。
        self.last_debug = {}

    def _kv_shapes(self, past_key_values):
        # 将 HuggingFace past_key_values 解析为逐层 KV。
        # 用于检查压缩前后 key/value tensor 的 shape 是否符合预期。
        layers = past_key_value_layers(past_key_values)
        if not layers:
            return None, None

        # 返回第 0 层 key/value 的 shape。
        # 对 StreamingLLM approximation 来说，重点检查 seq_len 维度是否被正确裁剪。
        return list(layers[0][0].shape), list(layers[0][1].shape)

    def _compress(self, past_key_values):
        # 校验当前 past_key_values，并得到当前 KV cache 的序列长度 seq。
        # seq 表示当前缓存中 token 的数量。
        seq = self._validate_past(past_key_values, context="streamingllm_before_compress")

        # StreamingLLM-style 的有效预算：
        # attention sinks 数量 + recent sliding window 数量。
        budget = self.sink_size + self.recent_size

        # 记录压缩前 KV shape，用于 debug 和实验报告。
        key_shape, value_shape = self._kv_shapes(past_key_values)

        # 如果当前 KV cache 长度没有超过预算，则不需要裁剪。
        # 对应 StreamingLLM 中窗口还未溢出时，保留全部已有 KV。
        if seq <= budget:
            self._validate_past(past_key_values, budget=budget, context="streamingllm_within_budget")

            # keep 为当前所有 local KV indices。
            keep = list(range(seq))

            # 当前保留长度就是原始 seq。
            self.retained_kv_len = seq

            # 所有 position_ids 都被保留。
            self.keep_positions = list(self.position_ids)

            self.last_debug = {
                # 明确当前方法语义：
                # 这是基于 HuggingFace 已经计算好的 KV tensor 做 pruning 的近似版本。
                "method_semantics": "streamingllm_hf_prune_approx",

                # 原始 position ids。
                "original_positions": list(self.position_ids),

                # 当前没有裁剪，因此 kept_indices 等于所有 position ids。
                "kept_indices": list(self.position_ids),

                # cache_position_before 表示裁剪前本地 cache index。
                "cache_position_before": list(range(seq)),

                # cache_position_after 表示裁剪后本地 cache index。
                # 未裁剪时与 before 相同。
                "cache_position_after": list(range(seq)),

                # 裁剪前 position ids。
                "position_ids_before": list(self.position_ids),

                # 裁剪后 position ids。
                "position_ids_after": list(self.position_ids),

                # 是否进行了 RoPE 位置重映射。
                # strict StreamingLLM 需要处理 rolling positional re-indexing；
                # 当前 HuggingFace pruning 实现没有做。
                "whether_rope_reindexed": False,

                # 当前实现不是 strict StreamingLLM 的原因：
                # HuggingFace past_key_values 中的 key 通常已经包含 RoPE 后的位置信息，
                # 当前代码只是裁剪这些已经编码位置的 KV tensor，
                # 没有实现论文中更严格的 pre-RoPE key cache 与 rolling re-index。
                "reason_not_strict": "KV tensors are pruned after RoPE in HuggingFace cache; pre-RoPE rolling reindex is not implemented.",

                # attention sinks 数量。
                "sink_size": self.sink_size,

                # recent sliding window 数量。
                "recent_size": self.recent_size,

                # 有效 KV 预算。
                "effective_kv_budget": budget,

                # 当前保留 token 数。
                "num_kept_tokens": len(keep),

                # 当前 cache 长度。
                "cache_seq_len": seq,

                # 裁剪前 cache 长度。
                "pre_prune_cache_seq_len": seq,

                # 未裁剪，因此 evicted token 数为 0。
                "num_evicted_tokens": 0,

                # 是否满足预算。
                "budget_satisfied": seq <= budget,

                # KV shape。
                "key_shape": key_shape,
                "value_shape": value_shape,
            }
            return past_key_values

        # sink 对应 StreamingLLM 论文中的 attention sinks：
        # 永远保留序列开头的 sink_size 个 token。
        # 这些 token 作为 attention sink，有助于维持长序列生成时的 attention 分布稳定。
        sink = list(range(min(self.sink_size, seq)))

        # recent_start 是 recent window 的起点。
        # recent window 对应 StreamingLLM 中保留最近 token 的滑动窗口。
        recent_start = max(0, seq - self.recent_size)

        # recent 对应最近 recent_size 个 token 的 local KV indices。
        # 这保证模型在生成时仍然能访问最近上下文。
        recent = list(range(recent_start, seq))

        # 最终保留 attention sinks + recent window。
        # 这正是 StreamingLLM 的核心保留模式：
        # keep = initial sink tokens + most recent tokens。
        keep = sorted(set(sink + recent))

        # 记录裁剪前的全局 position ids。
        before_positions = list(self.position_ids)

        # 将 local keep indices 映射为原始 position ids。
        # 注意这些 position ids 没有被重新编号。
        kept_positions = [self.position_ids[i] for i in keep]

        # 真正执行 KV cache pruning：
        # 只保留 keep 中指定的 key/value entries。
        #
        # 这对应 StreamingLLM 的“保留 attention sinks + recent tokens”的思想，
        # 但实现方式是直接裁剪 HuggingFace past_key_values。
        #
        # 重要区别：
        # strict StreamingLLM 还涉及 pre-RoPE key cache 和 rolling positional re-indexing；
        # 当前代码没有实现这些，因此只能报告为 streamingllm_approx / streamingllm_hf_prune。
        past_key_values = gather_past_by_indices(
            past_key_values,
            keep,
            budget=budget,
            expected_num_layers=self.expected_num_layers,
        )

        # 记录裁剪后的 KV shape。
        key_shape_after, value_shape_after = self._kv_shapes(past_key_values)

        # 更新当前 position_ids 为保留下来的原始 positions。
        # 注意：这里没有将 positions 重新映射为连续位置，
        # 因此 whether_rope_reindexed=False。
        self.position_ids = kept_positions

        # 记录当前保留的 position ids。
        self.keep_positions = list(self.position_ids)

        # 记录裁剪后实际保留的 KV 长度。
        self.retained_kv_len = len(keep)

        self.last_debug = {
            # 明确当前方法语义：
            # 使用 StreamingLLM 的 sink + recent 保留结构，
            # 但通过 HuggingFace KV pruning 实现。
            "method_semantics": "streamingllm_hf_prune_approx",

            # 裁剪前原始 positions。
            "original_positions": before_positions,

            # 裁剪后保留的 positions。
            "kept_indices": list(self.position_ids),

            # 本地 KV cache 中被保留的 indices。
            # sink 部分来自开头，recent 部分来自末尾。
            "local_keep_indices": keep,

            # 裁剪前本地 cache positions。
            "cache_position_before": list(range(seq)),

            # 裁剪后本地 cache positions。
            # 当前只是 tensor 被 gather 后重新排列成本地连续 index，
            # 不代表 RoPE position 被重新编码。
            "cache_position_after": list(range(len(keep))),

            # 裁剪前 position ids。
            "position_ids_before": before_positions,

            # 裁剪后 position ids。
            # 注意这些仍然是原始 position ids，而不是 rolling re-index 后的新位置。
            "position_ids_after": list(self.position_ids),

            # 当前没有实现 StreamingLLM 的 RoPE 重映射。
            "whether_rope_reindexed": False,

            # 说明当前不是 strict StreamingLLM 的原因。
            "reason_not_strict": "KV tensors are pruned after RoPE in HuggingFace cache; pre-RoPE rolling reindex is not implemented.",

            # attention sinks 数量。
            "sink_size": self.sink_size,

            # recent window 数量。
            "recent_size": self.recent_size,

            # 有效预算。
            "effective_kv_budget": budget,

            # 裁剪后保留 token 数量。
            "num_kept_tokens": len(keep),

            # 裁剪后 cache 长度。
            "cache_seq_len": len(keep),

            # 裁剪前 cache 长度。
            "pre_prune_cache_seq_len": seq,

            # 被移除的 token 数量。
            "num_evicted_tokens": seq - len(keep),

            # 是否满足预算。
            "budget_satisfied": len(keep) <= budget,

            # 裁剪前 KV shape。
            "key_shape_before": key_shape,
            "value_shape_before": value_shape,

            # 裁剪后 KV shape。
            "key_shape": key_shape_after,
            "value_shape": value_shape_after,
        }
        return past_key_values

    def compress_prefill(self, past_key_values, attentions=None, input_ids=None):
        # prefill 阶段：模型处理完整输入 prompt 后得到初始 KV cache。
        # StreamingLLM approximation 在这里初始化 position_ids，
        # 然后如果 prompt KV 长度超过预算，就保留 sink + recent。
        self._init_positions_from_past(past_key_values)

        # 执行 StreamingLLM-style 的 sink + recent KV pruning。
        return self._compress(past_key_values)

    def update_decode(self, past_key_values, attentions=None, input_ids=None, step=None):
        # decode 阶段：每生成一个新 token 后，KV cache 增长。
        # 这里将最新 token 的 position 加入 position_ids。
        self._append_latest_position(past_key_values)

        # 每一步都检查是否超过 sink + recent 的预算；
        # 若超过，则裁剪为 attention sinks + recent window。
        return self._compress(past_key_values)

    def stats(self) -> dict:
        # 获取父类统计信息。
        out = super().stats()

        # 添加 StreamingLLM approximation 的关键信息。
        out.update({
            # 当前方法名：明确不是 strict StreamingLLM。
            "method": "streamingllm_approx",

            # attention sinks 数量，对应论文中开头保留的 sink tokens。
            "sink_size": self.sink_size,

            # recent window 大小，对应论文中滑动窗口保留的最近 tokens。
            "recent_size": self.recent_size,

            # 总有效预算 = sink_size + recent_size。
            "effective_kv_budget": self.sink_size + self.recent_size,

            # 当前实现没有做 RoPE rolling re-index。
            "whether_rope_reindexed": False,
        })
        return out