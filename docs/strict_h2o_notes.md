# Strict H2O Notes

Source: the H2O paper, primarily
Sections 3.2 and 4.1, Appendix A, Appendix B.2, Appendix C.9, and Appendix D.6.

## Paper requirements

- Heavy hitters are KV entries with high cumulative attention mass.
- Deployable H2O uses local statistics from prior decode steps rather than
  unavailable future/global attention.
- Keep heavy hitters together with recent tokens.
- The paper's implementation normally divides the cache evenly into `K` heavy
  and `K` recent entries.
- Once full, each decode step changes at most one retained item per head/layer.
- The recent region is updated as a circular queue; the oldest recent item can
  compete for the heavy region as the newest item enters recent storage.
- Cumulative scores are intentional. The paper reports worse results from
  age-averaged scores.
- Token selection is independent across layers and heads.

## Qwen2.5 GQA adaptation

Qwen2.5-7B-Instruct has 28 query heads but only 4 physical KV heads. A KV entry
can only be retained or evicted independently at KV-head granularity. The
candidate therefore expects attention mass reduced from each seven-query-head
group into its corresponding KV head. The implemented candidate takes the mean of
softmax attention probabilities. Mean and sum rank tokens identically for equal
group sizes, while mean avoids group-size-dependent score scaling. This architecture adaptation requires model-level validation before
a strict reproduction claim.

## Memory-safe score collection

Do not request and retain full prefill attention tensors. The preferred design
is a side-channel collector in the Qwen attention path:

- decode: compute only current-query attention mass over retained keys and emit
  `[batch, kv_heads, key_length]` per layer;
- prefill: process bounded query blocks with online softmax normalization and
  accumulate per-key mass, releasing each block immediately;
- state: retain only cumulative vectors aligned with bounded per-head KV slots.

The normal model output should remain on a single chosen backend. If the side
channel alters full-KV logits or predictions, establish a separately named
`full_kv_strict_backend` reference and compare all strict policies only within
that backend.

## Candidate scope

`h2o_strict_candidate` implements per-layer/per-KV-head cumulative state,
independent heavy/recent selection, one-item eviction, diagnostic validation,
and per-head tensor gather for synthetic inputs. It does not yet patch Qwen
attention or generate LaMP predictions.

`h2o_shared` remains unchanged. It is an approximate shared-index policy and its
old results are invalid for frozen-v2 H2O drops.

## Required model-level validation

- attention statistics are present, finite, non-zero, and non-constant;
- prefill statistics represent all relevant causal queries, not only the final
  prompt query;
- retained identities can differ across layers and physical KV heads;
- heavy identities differ from trivial early-token tie fallback when synthetic
  scores require it;
- recent identities are always retained;
- each full-cache decode evicts at most one identity per layer/head;
- absolute Qwen decode positions remain monotonic after physical eviction;
- no full square attention matrix is retained for long prompts;
- same-backend full-KV calibration passes before score comparison;
- missing statistics or unsupported cache layout fails loudly.
