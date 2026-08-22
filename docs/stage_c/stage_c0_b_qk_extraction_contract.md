# Stage C.0-B Q/K Extraction Contract

Read-only architecture audit:

```text
model = /home/xiaopli2/models/Qwen2.5-7B-Instruct
model config SHA256 = 7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c
Transformers = 5.9.0
Torch = 2.12.0+cu130
layers = 28
query heads = 28
KV heads = 4
query heads per KV head = 7
head dim = 128
RoPE theta = 1000000
```

Installed Qwen source SHA256 is `99fa98c5676604cf6ef505892b70fda5c1c4cd835971459f38d61090cccab1e4`. It proves the order:

```text
hidden states -> q_proj/k_proj -> [B,H,S,128] -> apply_rotary_pos_emb
-> cache/attention; KV repeat-interleave is 7 contiguous query heads per KV head
```

Therefore `q_head // 7 -> kv_head` is frozen and validated.

## Future B1 Hook

The future implementation must live under `src/kv_innovation/`. A non-mutating `Qwen2Attention` pre-hook may project the existing hidden state, use the supplied position embeddings, derive layer-local summaries, return `None`, and release temporary tensors. Baseline attention source may not be modified.

The CPU-only interface and shape validator are frozen in `src/kv_innovation/diagnostics/qk_hook_contract.py`; they contain no model loader or forward entry point.

One prompt-prefill forward uses the frozen token IDs. No output token is generated. The first context in every task-method cell must compare ordinary and hooked prefill final logits in float32 (`max_abs <= 1e-5`, `max_rel <= 1e-4`) while also proving unchanged token IDs, config, and cache semantics. Failure makes B1 `TECHNICALLY_INVALID` and stops the run.

Primary Q/K space is `POST_ROPE_SHARED_GENERATION_BOUNDARY`; sensitivity is `PRE_ROPE_POSITION_FREE`. Both must be derived in the same forward and stored under explicit labels. Silent substitution of hook position or representation space is forbidden.
