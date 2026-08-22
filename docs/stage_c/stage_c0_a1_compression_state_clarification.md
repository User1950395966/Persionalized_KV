# Stage C.0-A.1 Compression-State Clarification

Authority: sealed Stage A parser-v1 `compression_analysis.csv`; population is all 3,000 compressed-policy records.

## Frozen Taxonomy

The four mutually exclusive states are:

| State | Sealed condition | Count |
|---|---|---:|
| `PREFILL_COMPRESSED_ONLY` | `prefill_compressed=true`, `decode_compressed=false` | 0 |
| `PREFILL_AND_DECODE_COMPRESSED` | both fields true | 2,736 |
| `DECODE_ONLY_COMPRESSED` | prefill false, decode true | 36 |
| `NEVER_COMPRESSED` | both fields false | 228 |

`ACTUALLY_COMPRESSED` is the union of the first three states: `2,772`. `DECODE_ONLY_COMPRESSED` is therefore strictly a subset of `ACTUALLY_COMPRESSED`, not a third stratum beside `ACTUALLY_COMPRESSED` and `NO_COMPRESSION`.

## Decode-Only Definition

All 36 records jointly satisfy:

```text
ever_compressed = true
prefill_compressed = false
decode_compressed = true
prompt_over_budget = false
prefill_evicted_tokens = 0
decode_eviction_count > 0
```

This proves that their prompt fit at prefill, then generated tokens caused the cache to cross budget during decode. Prompt lengths are 359--380 tokens, generated lengths are 15--32, and final cache length is 384.

All decode-only records are `LaMP-7 × proper_style_pag × budget 384`: 18 H2O and 18 StreamingLLM records. LaMP-5 has none. This is descriptive evidence that generation horizon can matter, but it does not show that a long horizon alone determines the state.

## Observation Time

- StreamingLLM region retention uses the `position_trace` entry whose logical position is `prompt_length - 1`.
- H2O region retention uses `initial_prefill_selection` at logical position `prompt_length - 1`; when prompt length does not exceed budget, C0-A represents the prompt-end layout as the intact prompt.

Thus both policies are measured at end of prefill/generation start, before any generated token enters KV. For decode-only samples C0-A prompt-region retention is 1.0 and cannot explain later decode-time eviction. Decode-time semantic retention was not available and is not inferred.

Structured authority: `outputs/stage_c0_b_protocol_freeze_20260811_021020/tables/c0_a1_compression_state_taxonomy.{csv,json}`.
