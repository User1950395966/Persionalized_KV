# Strict KV Dual-Worker Shared Prefill Audit

## Verdict

`shared_prefill_mode = off` is the only supported mode. The two-GPU runner
uses context-level parallelism: each worker loads an independent Qwen model on
one allocated GPU and runs all seven policy settings for its assigned context.

## Safe Reuse

The runner may reuse frozen CPU-side values within a context: prompt text,
prompt hash, prompt token IDs, attention metadata, parser/task metadata, and
frozen retrieval/profile-cache outputs. Strict full is also run once per
context and its completed prediction is used solely as the existing comparison
reference for compressed-policy records.

## Not Shared

No GPU `past_key_values`, attention probabilities, H2O score states, logits,
or mutable cache objects are shared. Strict full retains the complete cache;
StreamingLLM has sink/recent retention and position semantics; H2O requires
paper-style full-prompt score accumulation followed by per-layer/per-KV-head,
budget-specific heavy/recent selection. Cropping strict-full cache tensors is
not proven equivalent to either compressed policy.

## Gate For Any Future Feature

Any non-`off` mode would require exact A/B validation over all five pilot
tasks, both prompt methods, and budgets 96/192/384. It must preserve generated
token IDs, parsed predictions, metrics, H2O scores and keep indices,
StreamingLLM retained indices and positions, eviction counts, and
no-compression identity. This audit does not authorize such an implementation.
