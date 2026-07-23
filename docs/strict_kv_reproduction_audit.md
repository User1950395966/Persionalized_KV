# Strict KV Reproduction Audit

## Scope and evidence

This audit freezes the reporting vocabulary for the Qwen2.5 strict-KV
correctness backend. It compares the local papers, the project design notes,
the current implementation and testable design constraints. It does not
unlock either formal registry name.

Primary sources:

- the StreamingLLM paper, especially Sections 3.1-3.2 and the RoPE implementation discussion on paper pages 4-6.
- the H2O paper, especially Sections 3.2 and 4.1, Appendix A, Appendix B.2, Appendix C.9, and Appendix D.6.
- `docs/strict_kv_baseline_reproduction_plan.md`
- `docs/strict_streamingllm_notes.md`
- `docs/strict_h2o_notes.md`
- `docs/qwen_strict_kv_integration_audit.md`
- `src/kv/strict_backend/cache_state.py`
- `src/kv/strict_backend/qwen_attention_adapter.py`
- `src/kv/strict_backend/generation_loop.py`
- `src/kv/strict_backend/score_collector.py`
- `src/kv/strict_streamingllm.py` and `src/kv/strict_h2o.py`

Classification vocabulary is limited to `paper-exact reproduction`,
`paper-faithful adaptation`, `Qwen/GQA-specific adaptation`, `engineering
approximation`, `unresolved`, and `not implemented` at checklist level. The
final verdict uses the requested uppercase verdict vocabulary.

## StreamingLLM audit

| Item | Paper requirement | Current implementation and code location | Evidence | Classification | Remaining risk |
|---|---|---|---|---|---|
| Attention sinks | Retain a small number of initial tokens whose attention-sink behavior stabilizes window attention. | Fixed initial logical identities in `StreamingLLMStrictCandidate.plan`; enforced again in `QwenStrictKVCache._finish_step`. | Candidate unit tests, Qwen micro sanity, and 4546 long-context validation. | paper-faithful adaptation | Sink count is model/config dependent. |
| Sink count | Paper commonly uses four sinks for vanilla Llama-style models. | Default `sink_size=4`, explicit and configurable. | Config and trace metadata. | paper-faithful adaptation | Four is not proven universally optimal for Qwen2.5. |
| Sink selection | Use the first `sink_size` token identities, not score-selected tokens. | `range(sink_size)` in the planner. | Retained-position traces. | paper-exact reproduction | Chat-template special tokens occupy some sink slots; this is documented, not hidden. |
| Recent window | Retain the most recent `budget - sink_size` identities. | `recent_size=kv_budget-sink_size`; rolling source indices are recomputed every token. | Candidate unit tests and an optional local long-context validation. | paper-exact reproduction | None for batch-one greedy decoding. |
| Budget split | Sink plus recent entries fill the bounded cache. | Fixed sink/recent partition; cache validates `length <= budget`. | Stage C and long-context checks. | paper-exact reproduction | No budget tuning claim is made. |
| Pre-RoPE keys | Cache keys before rotary transformation. | `QwenStrictAttentionAdapter` captures `k_proj` output as `pre_rope_key`; `StrictLayerCache.pre_rope_keys` stores it. | Cache shape/no-compression tests. | Qwen/GQA-specific adaptation | Implementation is project-local rather than the paper authors' code. |
| RoPE reapplication | Reapply RoPE after rolling cache positions change. | `apply_rope_to_cached_keys` is called on every active cache view using fresh cache-relative positions. | Qwen micro and long-context position tests. | paper-faithful adaptation | Numerical equivalence to every paper model implementation is not claimed. |
| Rolling positions | Assign positions by order in the active cache, not original text position. | Active keys use contiguous `0..retained-1`; the query uses `retained-1` after append. | Planner tests and trace `rope_position`. | paper-exact reproduction | Qwen's default RoPE parameters differ from Llama checkpoints in the paper. |
| Sink positions | Sink identities remain first in the active-cache position order. | Gather order is sink identities followed by recent identities. | Trace and source-index checks. | paper-exact reproduction | None within supported mode. |
| Recent positions | Recent identities are monotonic and follow sinks. | Planner sorts identities and validates the exact plan. | 4546 long-context validation. | paper-exact reproduction | None within supported mode. |
| Cache-relative position | Query/key positions are derived from the bounded physical layout. | Explicit `position_ids`; no reliance on HuggingFace cache length defaults. | Qwen integration audit and long trace. | Qwen/GQA-specific adaptation | Transformers API changes require re-audit on upgrade. |
| Prompt prefill | Streaming policy must operate while a long prompt streams through the cache. | Prompt is processed tokenwise through the same rolling planner. | Stage C prompts and 4546 long prompt. | paper-faithful adaptation | Tokenwise prefill is a correctness path, not a throughput implementation. |
| Decode eviction timing | On overflow, evict the oldest non-sink rolling entry as the current token enters. | Planner runs in `begin_step`; gather occurs before attention for the appended token. | Every overflow trace records one eviction. | paper-faithful adaptation | Exact kernel scheduling differs from paper systems code. |
| Evictions per step | One rolling identity leaves on each one-token overflow step. | Fail-loud check requires exactly one. | Unit and 4546 validation. | paper-exact reproduction | Bulk prompt APIs are intentionally unsupported. |
| Generation loop | Long generation must continue using the bounded cache. | Independent tokenwise greedy loop in `StrictQwenGenerationBackend.generate`. | Micro, Stage B/C, and long-context runs. | engineering approximation | It is intentionally slow and not the paper's optimized serving loop. |
| Attention mask | Retained keys are all causal predecessors for batch one. | No model mask is passed in the tokenwise no-padding path; no future key exists. | No-padding Qwen calibration and side-channel mask tests. | Qwen/GQA-specific adaptation | Padding and batch greater than one are unsupported. |
| Qwen RoPE variant | Adapt position handling to the target model's RoPE implementation. | Uses Qwen2.5 default RoPE, theta 1,000,000, head dimension 128. | Integration audit and local config. | Qwen/GQA-specific adaptation | The paper did not evaluate this exact RoPE/model pair. |
| Batch and beam support | Paper method is general, but implementation claims must state runtime scope. | Batch size one only; greedy decoding only; beam search not implemented. | Constructor/cache checks and experiment config. | not implemented | Formal broad serving claims are blocked. |
| GQA/MQA | Retention must remain physically valid for KV heads. | Streaming layout is shared because all physical KV heads use the same sink/recent identities. | Cache synchronization tests. | Qwen/GQA-specific adaptation | Paper does not separately specify Qwen GQA behavior. |
| Performance reporting | Separate correctness, cache footprint, latency, and throughput. | Traces report runtime and bounded slots, but use a tokenwise Python backend. | Stage C schema. | engineering approximation | Latency/throughput cannot be compared with optimized paper implementations. |

### StreamingLLM answers and verdict

- The implementation genuinely stores pre-RoPE keys; it does not gather
  already-rotated HuggingFace keys and relabel them.
- Position handling follows the paper's active-cache ordering. The plumbing is
  Qwen-specific, while the retention and rolling-position algorithm is not
  changed.
- Qwen2.5 RoPE/GQA support is an architecture adaptation and prevents the label
  `paper-exact reproduction` for the complete software stack.
- Verdict: `STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION`.
- `recommended_registry_name`: `streamingllm_strict_candidate` until an
  independent audit and official-implementation parity check are complete.
- `recommended_paper_name`: "StreamingLLM reproduction adapted to Qwen2.5
  RoPE/GQA (correctness backend)".
- `unlock_recommended`: false.

## H2O audit

| Item | Paper requirement | Current implementation and code location | Evidence | Classification | Remaining risk |
|---|---|---|---|---|---|
| Heavy-hitter score | Rank retained keys by cumulative normalized attention mass. | `H2OStrictCandidate.update_from_decode_scores` accumulates softmax probability vectors. | Candidate tests and side-channel validation. | paper-faithful adaptation | GQA reduction is not specified by the paper. |
| Attention probability | Use normalized attention, not raw logits. | Float32 softmax in `collect_current_query_scores`. | Candidate unit and local validation checks. | paper-exact reproduction | Reference was the same Qwen tensor path, not the authors' kernels. |
| Score accumulation | Add each current query's mass to surviving historical entries. | Old scores plus current probabilities; new entry starts with its current mass. | Unit tests and synchronized state validation. | paper-faithful adaptation | Early prompt eviction changes which later prompt queries can score removed keys. |
| Prefill accumulation | Appendix A computes prompt attention and then selects heavy plus recent entries. | Current production candidate processes prompt tokens online and evicts immediately after the budget is exceeded. No square matrix is materialized. | Cache `_finalize_h2o` and Stage C first-eviction traces. | unresolved | This is the principal algorithmic mismatch and blocks formal naming. |
| Decode accumulation | Use locally available current-query attention and update online. | Memory-bounded current-query side channel per layer/KV head. | Candidate unit and local validation checks. | paper-faithful adaptation | None for supported batch-one path. |
| Heavy budget | Keep `K` heavy entries. | Explicit `heavy_budget`; Stage C uses 24. | Config and state checks. | paper-exact reproduction | Budget selection is experimental, not canonical across tasks. |
| Recent budget | Keep `K` recent entries by default. | Explicit `recent_budget`; Stage C uses 24. | Config and state checks. | paper-exact reproduction | None for the selected split. |
| Partition | Heavy and recent partitions are disjoint and fill the budget. | Recent positions excluded from heavy candidates; sum must equal budget. | Unit tests. | paper-exact reproduction | Protected-region oracle is diagnostic and separate. |
| Eviction timing | Replace an entry when the bounded cache overflows. | Selection follows current-query scoring in each tokenwise step. | Position trace and state diagnostics. | paper-faithful adaptation | Prefill timing differs from Appendix A. |
| Evictions per step | In decode, at most one retained item is replaced per layer/head. | Fail-loud one-item check after the cache reaches budget. | Unit, micro, Stage C. | paper-exact reproduction | Initial paper-style post-prefill bulk selection is not implemented. |
| Layer-wise selection | Maintain independent local statistics by layer. | One score/state vector for each of 28 layers. | Stage C layout diversity. | paper-faithful adaptation | None within supported model. |
| Head-wise selection | Select independently per attention head. | Selection is per physical KV head. | Stage C per-head layout diversity. | Qwen/GQA-specific adaptation | Qwen has fewer KV heads than query heads. |
| GQA mapping | Paper does not define grouped-query reduction. | Seven contiguous query heads map to each of four physical KV heads. | Integration audit and mapping test. | Qwen/GQA-specific adaptation | No paper-exact mapping exists for this architecture. |
| Mean reduction | A physical KV entry needs one score from its query-head group. | Mean of the seven query-head softmax probabilities. Mean and sum preserve ranking for equal group sizes. | Candidate unit and local validation checks. | engineering approximation | This is a natural GQA extension, not a paper-specified choice. |
| Tie breaking | Selection must be deterministic. | Sort by descending score, then ascending logical index. | Candidate tests. | engineering approximation | Paper does not prescribe this tie rule. |
| Score gather | Surviving score state must follow surviving identities. | Selected score vectors are gathered with selected positions. | State validation. | paper-exact reproduction | None within supported path. |
| K/V/score/position sync | All state tensors use identical head-wise indices. | `logical_positions_to_local_indices` and synchronized gathers; fail-loud equality checks. | Gather tests and Stage C checks. | paper-faithful adaptation | None within supported path. |
| Batch and beam support | Runtime scope must be explicit. | Batch size one and greedy only; beam search unsupported. | Cache checks/config. | not implemented | Broad serving claims are blocked. |
| Memory safety | Avoid retaining a full square prompt attention matrix. | Current-query vector only, float32 reduced state `[layer, kv_head, key]`. | Score collector and memory diagnostics. | Qwen/GQA-specific adaptation | Paper-style full-prompt prefill accumulation remains unresolved. |
| Backend parity | Score collection must not force eager generation. | Model output stays SDPA; scores are a side channel. | Candidate unit tests and same-backend calibration checks. | Qwen/GQA-specific adaptation | Strict full and one-shot frozen SDPA are not logit-equivalent. |
| Performance reporting | Do not equate bounded slots with speedup. | Correctness backend reports slots and runtime separately. | Stage C report contract. | engineering approximation | No optimized H2O kernel or throughput claim exists. |

### H2O answers and verdict

- Mean GQA aggregation is a natural, validated Qwen extension and an
  engineering choice, not paper-exact behavior. Equal query-group sizes make
  mean and sum ranking-equivalent within each physical KV head.
- Decode score collection and per-layer/per-KV-head selection are
  paper-faithful for the supported model path.
- Prefill is not paper-faithful yet: it evicts online during prompt ingestion
  instead of accumulating full-prompt causal attention before initial
  heavy/recent selection.
- Verdict: `CORRECTNESS_CANDIDATE`.
- `recommended_registry_name`: `h2o_strict_candidate`.
- `recommended_paper_name`: "online-tokenwise H2O correctness candidate with
  Qwen GQA adaptation".
- `unlock_recommended`: false.

## Backend and fairness audit

1. Frozen v2 uses original one-shot Qwen2.5 SDPA prefill. The strict backend
   uses tokenwise SDPA and project attention/cache adapters.
2. Calibration found token-exact generated sequences on the fixed calibration
   prompts, but logits are not allclose. Token identity does not establish logit
   equivalence.
3. `full_kv_strict_backend` is the only direct reference for either strict
   compression candidate because all three policies share the same tokenwise
   execution path.
4. Frozen v2 remains a prompt, sample, and historical SDPA anchor. Its
   `backend_delta` is diagnostic only.
5. `compression_delta` is computed only against `full_kv_strict_backend`, with
   metric direction handled explicitly.
6. KV footprint can be reported as retained KV slots or analytically converted
   cache bytes. It does not establish allocator reduction, latency improvement,
   or throughput improvement.
7. Runtime from this Python tokenwise correctness backend may be reported as
   diagnostic cost only. It is not comparable with optimized StreamingLLM/H2O
   serving implementations.
8. Task performance from a later adequately sized same-backend experiment can
   be reported with the adaptation names above. Stage C has ten samples and is
   sanity evidence only.

### Frozen reporting vocabulary

- `backend_delta`: original/frozen SDPA versus strict full, diagnostic only.
- `compression_delta`: compressed candidate versus strict full on identical
  prompts, tokens, generation config, and backend.
- `KV footprint reduction`: reduction in retained KV entries/bytes; no speed
  implication.
- `latency` and `throughput`: correctness-backend diagnostics unless a separate
  optimized and fair systems benchmark is completed.
- `task performance`: report only with sample size, metric direction, backend,
  budget, and candidate/adaptation name stated.

## Audit verdict

| Method | Verdict | Recommended registry name | Recommended paper name | Unlock recommended | Blocking items |
|---|---|---|---|---|---|
| StreamingLLM | `STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION` | `streamingllm_strict_candidate` | StreamingLLM reproduction adapted to Qwen2.5 RoPE/GQA (correctness backend) | false | Independent parity review; unsupported batch/beam; no optimized systems implementation. |
| H2O | `CORRECTNESS_CANDIDATE` | `h2o_strict_candidate` | online-tokenwise H2O correctness candidate with Qwen GQA adaptation | false | Paper-style prefill accumulation/initial selection; GQA aggregation is not paper-defined; unsupported batch/beam. |

Formal `strict_streamingllm` and `strict_h2o` remain locked. This audit cannot
set `STRICT_REPRODUCTION_READY`.
