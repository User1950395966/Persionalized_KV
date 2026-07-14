KV Cache Baseline Implementation Notes

Overview

当前仓库实现了两个经典 KV Cache Compression Baseline：

* H2O (NeurIPS 2023)
* StreamingLLM (ICLR 2024)

需要特别说明：

当前实现均为论文思想的工程近似版本（approximation），而非论文中的 strict implementation。

实验报告中应分别标记为：

Current Name	Recommended Report Name
H2OPolicy	h2o_shared / h2o_approx
StreamingLLMPolicy	streamingllm_approx / streamingllm_hf_prune

避免直接宣称复现了论文原始方法。

⸻

1. H2O

Paper:

H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models

Core Idea:

* 利用累计 Attention Score 识别 Heavy Hitters
* 同时保留 Recent Tokens
* 在固定 KV Budget 下执行 Eviction

当前实现保留了这一核心思想。

⸻

已实现部分

Heavy Hitters

当前代码维护：

score_by_position[position]

并在每个 decode step 中累计：

score += current_attention

对应论文中的：

accumulated attention scores

⸻

Recent Tokens

当前实现保留：

recent_budget

个最新 token。

对应论文中的：

recent token window

⸻

Heavy + Recent Selection

当前保留：

keep = Heavy Hitters + Recent Tokens

对应论文中的核心 Eviction Policy。

⸻

与论文不同之处

1. Shared Index Selection

当前实现：

所有 Layer 共用一组 Keep Indices

即：

keep = [...]
gather_past_by_indices(...)

对全部 Layer 使用同一组 token。

论文并未要求这样做。

严格实现更接近：

Layer-wise Selection

或者

Per-layer Heavy Hitters

⸻

2. Mean Across Layers

当前：

attention_score
= mean(all_layers)

即：

torch.stack(...).mean(0)

论文中并未规定必须跨层平均。

严格实现应考虑：

Layer-specific statistics

⸻

3. Mean Across Heads

当前：

mean(all_heads)

严格实现可能需要：

Head-wise statistics

或至少保留不同 Head 的贡献。

⸻

4. Prefill Attention Approximation

当前：

layer_attn[:, :, -1, :]

仅使用最后一个 Query Token 的 Attention。

对于长 Prompt：

Prompt 内大量 Token 的贡献被忽略

严格实现应考虑：

全部 Query Positions

的统计。

⸻

5. Dynamic Submodular Optimization

论文理论部分将问题建模为：

Dynamic Submodular Maximization

当前实现：

Top-K by accumulated attention score

属于简单贪心近似。

尚未实现论文中的理论框架。

⸻

当前结论

当前版本：

Heavy Hitters + Recent Tokens
+
Shared Indices
+
Layer/Head Averaging

因此建议标记：

h2o_shared
h2o_approx

而不是 strict H2O。

⸻

2. StreamingLLM

Paper:

StreamingLLM: Efficient Streaming Language Models with Attention Sinks

Core Idea:

* 保留最前面的 Attention Sinks
* 保留最近窗口
* 通过特殊的位置处理实现无限长度 Streaming

⸻

已实现部分

Attention Sinks

当前：

sink = first sink_size tokens

对应论文中的：

Attention Sink Tokens

通常为最前面几个 Token。

⸻

Recent Window

当前：

recent = last recent_size tokens

对应论文中的：

Sliding Window

⸻

Sink + Recent Structure

当前：

keep = sink + recent

对应论文主要思想。

⸻

与论文不同之处

1. No Pre-RoPE KV Cache

论文实现中：

Key Cache 存储在 RoPE 之前

这样才能动态重映射位置。

当前实现：

直接裁剪 HuggingFace Past Key Values

KV 已经完成 RoPE 编码。

因此：

无法严格实现论文的位置变换。

⸻

2. No Rolling Position Re-index

论文核心机制：

Rolling Position Re-indexing

随着窗口滑动：

Token Position 被重新映射

当前实现：

position_ids = original_position_ids

完全保留原始位置。

即：

whether_rope_reindexed = False

⸻

3. No Infinite Streaming Mechanism

论文支持：

Unlimited Context Streaming

理论上长度无限增长。

当前实现：

KV Pruning After RoPE

属于普通 Cache Compression。

并不能严格等价于论文的 Streaming 机制。

⸻

4. HuggingFace Cache Pruning Approximation

当前：

gather_past_by_indices(...)

本质上是：

Post-RoPE KV Pruning

而非：

StreamingLLM Original Architecture

⸻

当前结论

当前版本：

Attention Sinks
+
Recent Window
+
HuggingFace KV Pruning

建议标记：

streamingllm_approx
streamingllm_hf_prune

而不是 strict StreamingLLM。

⸻

Future Work

H2O

优先级：

1. Layer-wise Heavy Hitters
2. Head-wise Statistics
3. Better Prefill Attention Aggregation
4. Dynamic Submodular Objective

⸻

StreamingLLM

优先级：

1. Pre-RoPE KV Cache
2. Rolling Position Re-indexing
3. True Infinite Streaming
4. Original StreamingLLM Architecture

⸻

Reproducibility Statement

本仓库当前实现的目标是：

统一 KV Cache Compression Benchmark

保证：

* 相同 HuggingFace Generation Loop
* 相同 KV Budget
* 相同 Evaluation Pipeline

便于与：

* H2O
* StreamingLLM
* ThinKV
* MiniCache
* DuoAttention

等方法进行公平实验比较。

因此当前实现优先保证：

可运行
可比较
可扩展

而非严格复刻论文底层推理架构。