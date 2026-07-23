# Strict KV Baseline Reproduction Plan

## Background

The prompt-baseline mainline must be supplied locally through `FROZEN_V2_REFERENCE_ROOT`.

That local reference run fixes the LaMP sample sets, prompt methods, profile caches, model, decoding
settings, and task metrics. It remains the prompt-side reference for all later KV
work. The next research question is whether paper-faithful KV eviction policies
remain effective under the same personalized prompts and samples.

The previous KV robustness pilot was an integration study, not a strict paper
reproduction. It established that the full-KV pipeline can reproduce the frozen
v2 scores and that sample locking and drop calculation work. It also exposed the
implementation and backend issues that must be solved before paper-facing strict
baselines are run.

## Why approximate pilot is insufficient

The existing policies deliberately use approximate names and semantics:

- `streamingllm_approx != strict StreamingLLM`
- `h2o_shared != strict H2O`

`streamingllm_approx` gathers already-rotated HuggingFace KV tensors using shared
sink-plus-recent indices. It does not cache pre-RoPE keys or reapply RoPE after
rolling cache-relative position assignment.

`h2o_shared` averages attention statistics across layers and heads and then
applies one shared keep-index set to every layer. A prior SDPA integration attempt did not expose usable attention tensors. A separate eager attempt did not match the frozen SDPA reference, and high-context H2O cases exceeded the available memory budget.

The old approximate results should not be reported as strict paper reproduction.

## Frozen full_kv reference

The frozen v2 reference remains authoritative for prompt construction, sample
identity, task semantics, and SDPA full-KV scores. It must not be modified.

For strict KV evaluation, score comparability depends on the final attention
implementation:

1. If a side-channel collector leaves the frozen SDPA full-KV computation and
   outputs unchanged, strict-policy results may be compared with the frozen v2
   reference after an exact full-KV calibration.
2. If strict integration changes the attention backend or numerical path, create
   `full_kv_strict_backend` and rerun all compared policies under that exact path.
   Compression drop must then use this new same-backend full-KV reference, while
   retaining frozen-v2 sample and prompt locks.
3. Eager H2O output must never be compared directly with the frozen SDPA scores.

Recommended approach: first attempt a model-specific side-channel collector that
computes only reduced attention statistics while the model output remains on the
same SDPA path. If exact full-KV calibration fails, use a separately named,
same-backend strict reference for every policy.

## StreamingLLM paper summary

Paper source: StreamingLLM, especially Sections 3.1 and 3.2.

The paper observes that autoregressive models allocate substantial attention to
initial tokens even when those tokens are not semantically important. These
tokens act as attention sinks. Plain window attention fails when those initial
KV entries are evicted because removing a large contribution to the softmax
denominator changes the attention distribution sharply.

StreamingLLM retains two cache regions:

- several initial attention-sink tokens, commonly four for the evaluated vanilla
  Llama-style models;
- the most recent rolling tokens within the remaining cache budget.

The paper assigns positions according to order within the current cache, not the
tokens' original text positions. Its example maps cached original tokens
`[0, 1, 2, 3, 6, 7, 8]` and the next token to cache-relative positions
`[0, 1, 2, 3, 4, 5, 6, 7]`.

For RoPE models, the paper caches keys before rotary transformation and applies
the position transformation to rolling-cache keys at each decode phase. A strict
implementation therefore requires more than pruning post-RoPE HuggingFace cache
tensors.

## H2O paper summary

Paper source: H2O, especially
Sections 3.2 and 4.1, Appendix A, Appendix B.2, Appendix C.9, and Appendix D.6.

H2O defines heavy hitters as tokens with high accumulated attention scores. Its
deployable policy uses local statistics available from previous decode steps,
because future/global attention is unavailable. It retains heavy-hitter KV plus
recent KV. The paper's implementation uses equal `K + K` regions by default:
the first `K` cache slots hold heavy hitters and the last `K` slots form a recent
circular queue.

Once the cache is full, adding one token evicts at most one old item at each
decode step. The oldest recent token becomes eligible for the heavy region, one
heavy candidate is removed, and the newest token enters the recent region. The
paper uses cumulative, not age-averaged, scores; its averaging experiment reduced
quality.

Selection is independent across attention heads and layers. Cross-layer or
cross-head shared indices are explicitly a different design. Each batch element
must also maintain independent state.

## Current implementation gap

### Generation loop

The current `HFLMWrapper` performs a normal HuggingFace prefill, then calls a
policy on returned `past_key_values`. It does not expose pre-RoPE keys, explicit
rolling RoPE reapplication, per-head cache indices, or monotonic versus
cache-relative position control. The strict policies need a custom generation
loop and model-specific attention/cache integration.

### StreamingLLM gap

The current policy preserves the correct sink/recent index shape but gathers
post-RoPE keys and leaves original positions encoded in them. It therefore lacks
the paper's cache-relative position handling.

### H2O gap

The current policy requests full HuggingFace attention outputs and reduces them
across all layers and heads. This is both semantically non-strict and memory
intensive. Its shared gather helper cannot represent different retained token
sets for different layers and KV heads.

### Qwen2.5 architecture gap

The local Qwen2.5-7B-Instruct model has 28 layers, 28 query heads, and 4 KV heads.
Strict H2O selection must operate on physical KV heads. Attention mass from the
seven query heads mapped to each KV head are reduced by the mean of their
softmax attention probabilities. Mean and sum have the same token ranking for
equal-size groups, while mean avoids a score scale that changes with group size. This Qwen-specific adaptation
must be validated before a strict claim.

## Strict StreamingLLM implementation checklist

- [x] Paper-grounded sink-plus-recent retention planner.
- [x] Cache-relative retained positions and next-query position planner.
- [x] Invariants for sink retention, recent retention, and budget.
- [x] Explicit candidate name and paper-final readiness flag.
- [x] Fail-loud guard when pre-RoPE key storage or RoPE reapplication is absent.
- [ ] Qwen attention module exposes or stores pre-RoPE keys.
- [ ] Rolling keys are re-rotated for current cache-relative positions each step.
- [ ] Queries receive the matching cache-relative position.
- [ ] Values and attention masks remain aligned after rolling eviction.
- [ ] Short prompts below budget exactly match same-backend full KV.
- [ ] Long synthetic generation remains stable past multiple evictions.
- [ ] No call path silently delegates to `streamingllm_approx`.
- [ ] Same-backend full-KV calibration passes before LaMP score comparison.

HuggingFace default `generate()` is not sufficient for the current integration.
A custom loop or a model-specific cache/attention implementation is required.

If full integration remains incomplete, retain two tiers:

- `strict_streamingllm`: enabled only after every strict checklist item passes;
- `streamingllm_sink_recent_approx` / existing `streamingllm_approx`: clearly
  reported as post-RoPE sink-plus-recent pruning.

## Strict H2O implementation checklist

- [x] Per-layer, per-KV-head cumulative score state prototype.
- [x] Independent per-layer/per-head heavy selection prototype.
- [x] Recent-token retention, budget, and at-most-one-eviction checks.
- [x] Non-empty, finite, non-constant attention-stat validation.
- [x] Per-head KV gather primitive for synthetic tensors.
- [x] Explicit candidate name and paper-final readiness flag.
- [ ] Model attention emits reduced per-layer/per-KV-head decode scores.
- [ ] GQA query-head-to-KV-head reduction is validated.
- [ ] Prefill cumulative scores are computed exactly or by a validated bounded
      online-softmax reduction, not only from the final prompt query.
- [ ] Each batch element has independent score and index state.
- [ ] The runtime cache supports different indices by layer and KV head.
- [ ] Absolute decode position IDs remain monotonic after eviction.
- [ ] No cross-layer shared fallback is possible.
- [ ] No zero-score or early-token tie fallback is possible.
- [ ] Same-backend full-KV calibration passes.
- [ ] Long-prompt memory remains bounded without storing full attention matrices.

The existing `h2o_shared` must remain available only under its approximate name;
it must not be patched or aliased into `strict_h2o`.

## Backend / attention implementation constraints

StreamingLLM and H2O need different position behavior:

- strict StreamingLLM uses positions within the current rolling cache and must
  reapply RoPE to cached pre-RoPE keys;
- strict H2O retains original token positions, so decode `position_ids` and
  `cache_position` must remain monotonic even though physical cache length is
  bounded.

For H2O, requesting `output_attentions=True` from eager attention materializes
large prompt attention tensors and changes the backend. The preferred collector
is a side channel inside Qwen attention:

1. Keep the normal output computation on one chosen backend.
2. During decode, use only the current query and cached keys to compute a
   `[batch, kv_heads, key_length]` score vector per layer.
3. For GQA, reduce query-head scores into their physical KV-head groups.
4. During prefill, use bounded query blocks plus online softmax normalization to
   accumulate per-key attention mass without retaining a full
   `[layers, heads, prompt, prompt]` tensor.
5. Gather K/V independently per layer and KV head.

The collector must be tested for numerical equivalence when disabled. If hooks
or custom attention change logits or generated tokens, all strict policies and
their full-KV anchor must be rerun under the same strict backend.

## Memory risk analysis

Full prefill attentions scale quadratically with prompt length and multiply by
layers and query heads. This caused the old eager path to be unsuitable and
contributed to LaMP-3 OOM risk. Strict H2O must store only:

- bounded KV tensors;
- cumulative score vectors of shape approximately
  `[batch, layers, kv_heads, retained_length]`;
- one decode attention vector per active layer, or bounded prefill blocks;
- per-layer/per-head retained-position indices.

The implementation must release temporary score blocks layer by layer. Sanity
tests should record peak memory and fail if a full square attention tensor is
observed beyond a small synthetic-only threshold.

## Sanity tests before LaMP

Run in this order:

1. CPU synthetic planner tests with a prompt below budget.
2. Long sink/recent tests across repeated StreamingLLM evictions.
3. StreamingLLM capability guard tests proving that missing pre-RoPE support
   fails loudly.
4. H2O synthetic tests with different heavy tokens per layer and KV head.
5. H2O tests for cumulative updates, recent retention, at-most-one eviction,
   non-zero/non-constant scores, and budget compliance.
6. Per-head KV gather shape/content tests.
7. Tiny Qwen logit calibration below budget.
8. Tiny Qwen long-context cache tests above budget.

No candidate may silently fall back to an old approximate policy.

## Minimal LaMP pilot plan

Only after model-level synthetic tests pass:

- tasks: LaMP-2 and one generation task, preferably LaMP-5;
- samples: 10 frozen-v2 sample IDs per task;
- methods: `rag` and `proper_style_pag`;
- policies: `full_kv_strict_backend`, one strict candidate at a time;
- deterministic decoding with the frozen prompt/profile configuration;
- save per-sample prompt hash, prediction, retained indices, position trace,
  score diagnostics, backend identity, and peak memory.

Candidate checks must pass before metrics are interpreted.

## Full LaMP experiment plan

1. Complete paper and architecture checklist.
2. Pass synthetic and 10-sample sanity.
3. Run a locked 100-sample pilot across selected methods and tasks.
4. Verify same-backend full-KV reproducibility and memory bounds.
5. Run the frozen 500-sample matrix only after both strict policies pass.
6. Run full dev or paper-final experiments only after the 500-sample
   reproduction is accepted.

The full matrix must never mix frozen SDPA scores with numerically different
eager/custom-backend compressed scores.

## What can be claimed in paper

Currently supportable claims:

- the frozen v2 prompt baseline is reproducible;
- `streamingllm_approx` is a sink-plus-recent HuggingFace KV-pruning
  approximation;
- the old `h2o_shared` pilot is invalid for frozen-v2 anchored H2O claims;
- strict candidate planners implement paper-derived state and invariants at the
  synthetic algorithm level.

After all strict checks pass, the corresponding method can be described as a
strict reproduction on Qwen2.5, with the GQA adaptation and backend/reference
protocol stated explicitly.

## What cannot be claimed yet

- `streamingllm_approx` cannot be called strict StreamingLLM.
- `h2o_shared` cannot be called strict H2O or used for frozen-v2 compression
  drops.
- The new candidates cannot yet be called paper-final strict baselines because
  model-level cache and attention integration is not complete.
- Eager H2O results cannot be compared directly with frozen SDPA full KV.
- Synthetic policy checks alone do not establish LaMP quality, throughput, or
  long-context robustness.
