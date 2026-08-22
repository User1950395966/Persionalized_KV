# Stage C.0-B Sampling Protocol

The formal 500-context universe is ranked separately in every task-method cell using only:

```text
SHA256(seed U+001F task U+001F method U+001F sample_id)
seed = stage_c0_b_preregistered_v1_20260811
```

Hex digests are ascending; `sample_id` is the deterministic collision tie break.

- ranks 1--5: B1, 50 contexts total;
- ranks 6--25: B2, 200 contexts total;
- ranks 26--50: same-cell technical fallback pool, 250 contexts total.

All 500 contexts passed CPU preflight: formal and B1R prompt text are identical, token arrays are identical, hashes match, dependency identity matches, annotations map, and required exact anchors exist.

Technical exclusion is limited to missing/corrupt frozen artifacts, prompt/token hash mismatch, unrecoverable exact annotation, or empty required anchor. Replacement is the first eligible fallback rank in the same cell; manual choice is forbidden and the exclusion must be sealed before GPU execution.

B2 is frozen before B1. A resource-only reduction may use the same equal-length prefix of ranks 6--25 in every cell, only if decided without access to entropy, overlap, task effects, or any H2/H3 result, and recorded in a sealed amendment.

Manifests:

- `outputs/stage_c0_b_protocol_freeze_20260811_021020/sampling_order.jsonl`
- `outputs/stage_c0_b_protocol_freeze_20260811_021020/b1_context_manifest.jsonl`
- `outputs/stage_c0_b_protocol_freeze_20260811_021020/b2_preregistered_context_manifest.jsonl`
- `outputs/stage_c0_b_protocol_freeze_20260811_021020/technical_fallback_pool.jsonl`
