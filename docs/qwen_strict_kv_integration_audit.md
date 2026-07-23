# Qwen2.5 Strict KV Integration Audit

## Scope

This audit records the actual model, tokenizer, attention, RoPE, mask, and cache
call paths used by this repository against a locally configured Qwen model. It records the target integration contract rather than a generic Qwen description.

Environment inspected against the active local Python environment:

- model: `$MODEL_PATH`
- Transformers: `5.9.0`
- Qwen, cache, and SDPA implementation paths: resolved from the active environment at runtime

The generated Transformers Qwen source must not be edited. Strict integration
belongs in this project under `src/kv/strict_backend/`.

## Project model loading entry

The existing approximate path loads Qwen in
`src/models/hf_lm_wrapper.py::HFLMWrapper.__init__`.

Concrete behavior:

1. `AutoTokenizer.from_pretrained(..., local_files_only=True,
   trust_remote_code=True)` loads the tokenizer.
2. `AutoModelForCausalLM.from_pretrained(...)` loads the model.
3. `torch_dtype`, `device_map`, and `attn_implementation` are passed through
   model configuration.
4. The wrapper records the resolved backend from
   `model.config._attn_implementation`.
5. The frozen prompt baseline explicitly uses SDPA even though the wrapper's
   standalone fallback default is eager.

The strict backend will use the same local model and tokenizer but will not call
the old policy `compress_prefill` / `update_decode` path.

## Prompt tokenization

`src/models/hf_lm_wrapper.py::HFLMWrapper._encode_prompt` first calls:

```python
tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
)
```

It then tokenizes with `return_tensors="pt"` and `truncation=False`. The strict
backend must use the same operation. Batch size remains one and no padding is
needed, so an all-ones tokenizer attention mask is equivalent to no padding
mask. The strict traces still record the tokenizer mask shape.

## Existing generation path

`src/models/hf_lm_wrapper.py::HFLMWrapper.generate_with_policy` implements a
manual greedy loop:

1. One full-prompt prefill call to `Qwen2ForCausalLM.forward`.
2. `policy.compress_prefill(out.past_key_values, ...)` after model attention.
3. Greedy `argmax` over final-token logits.
4. One-token decode calls with `past_key_values`.
5. `policy.update_decode(...)` after each model call.

This interface only sees already-produced HuggingFace cache tensors. It cannot
provide pre-RoPE keys or per-KV-head cache identities, so it remains the
approximate-policy path.

Current policy construction is in `src/kv/__init__.py::build_kv_policy`:

- `full_kv` -> `FullKVPolicy`
- `window_kv` -> `WindowKVPolicy`
- `streamingllm_approx` -> `StreamingLLMPolicy`
- `h2o_shared` -> `H2OPolicy`

The strict candidate names remain separate and paper-final strict names remain
locked.

## Qwen model classes and forward path

The local checkpoint resolves to:

- `transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM`
- `Qwen2Model`
- 28 `Qwen2DecoderLayer` instances
- one `Qwen2Attention` per decoder layer
- `Qwen2RotaryEmbedding`

`Qwen2ForCausalLM.forward` calls `Qwen2Model.forward`, then applies `lm_head`.

`Qwen2Model.forward`:

1. creates `DynamicCache(config=self.config)` when cache is requested and none
   is supplied;
2. derives `position_ids` from `past_key_values.get_seq_length()` when callers
   do not provide them;
3. calls `create_causal_mask` with inputs, attention mask, cache, and positions;
4. computes shared `(cos, sin)` using `Qwen2RotaryEmbedding.forward`;
5. sends the same position embeddings and cache object through all 28 layers.

## Qwen attention implementation

`Qwen2Attention.forward` performs this exact order:

1. `q_proj`, `k_proj`, and `v_proj`;
2. reshape/transposition to head-major tensors;
3. `apply_rotary_pos_emb(query_states, key_states, cos, sin)`;
4. `past_key_values.update(rotated_key_states, value_states, layer_idx)`;
5. backend dispatch through `ALL_ATTENTION_FUNCTIONS`;
6. output projection through `o_proj`.

Therefore ordinary `DynamicCache` contains post-RoPE keys. Post-hoc gather of
that cache cannot implement StreamingLLM rolling RoPE re-indexing.

## SDPA and eager switching

The attention backend is selected by `model.config._attn_implementation`.

- `sdpa` resolves to
  `transformers.integrations.sdpa_attention.sdpa_attention_forward` and then
  `torch.nn.functional.scaled_dot_product_attention`.
- `eager` resolves to Qwen's `eager_attention_forward`, which materializes
  attention weights.
- SDPA returns `None` for attention weights and logs that
  `output_attentions=True` is unsupported.

The SDPA implementation repeats KV heads when needed or uses native GQA when
the runtime and mask permit it. The strict adapter must call the same registered
SDPA interface for model outputs and compute H2O probabilities only as a side
channel.

## RoPE and position propagation

The normalized local configuration uses default RoPE:

- `rope_type`: `default`
- `rope_theta`: `1_000_000.0`
- `head_dim`: 128

`Qwen2RotaryEmbedding.forward(x, position_ids)` computes float32 frequencies,
then returns cosine and sine tensors converted to `x.dtype`.

Position requirements differ by policy:

- `full_kv_strict_backend`: monotonically increasing original positions;
- `h2o_strict_candidate`: monotonically increasing original positions even
  after physical eviction;
- `streamingllm_strict_candidate`: positions are order within the active cache.
  Stored pre-RoPE keys must be re-rotated after each rolling layout change.

Relying on Qwen's default `position_ids` is invalid after bounded eviction,
because the default derives positions from physical cache length.

## Attention mask and cache position path

Transformers 5.9.0 no longer exposes a separate Qwen `cache_position` argument
in these forward signatures. Mask construction uses:

- explicit `position_ids`;
- `past_key_values.get_seq_length()` as query offset;
- `past_key_values.get_mask_sizes(query_length, layer_idx)` as physical KV size.

For batch-one tokenwise decoding without padding, every retained key precedes or
equals the current query, and the SDPA mask can be omitted. The strict backend
still provides a cache-compatible physical length and records the logical
position separately. Prompt and policy traces must not conflate physical cache
slot, original logical token position, and RoPE position.

## DynamicCache type and tensor shape

The normal cache type is `transformers.cache_utils.DynamicCache`, containing one
`DynamicLayer` per transformer layer. Each layer stores:

```text
keys:   [batch, num_key_value_heads, sequence, head_dim]
values: [batch, num_key_value_heads, sequence, head_dim]
```

A local debug run observed the concrete shape:

```text
[1, 4, 131, 128]
```

Thus the local model cache is `[1, 4, sequence, 128]` for every one of 28 layers.
The sequence dimension is `-2`.

## GQA configuration

The local Qwen2.5-7B-Instruct configuration is:

- `num_hidden_layers = 28`
- `num_attention_heads = 28`
- `num_key_value_heads = 4`
- `num_key_value_groups = 28 / 4 = 7`
- `head_dim = 128`

Contiguous query-head groups map to physical KV heads:

- query heads 0-6 -> KV head 0
- query heads 7-13 -> KV head 1
- query heads 14-20 -> KV head 2
- query heads 21-27 -> KV head 3

The strict H2O side channel aggregates softmax attention probabilities by the
mean over each seven-query-head group. Mean and sum give identical ranking
within a KV head because group sizes are equal; mean avoids a scale that changes
with the number of query heads per KV head and makes diagnostics comparable.

## Strict backend decision

The strict backend uses an independent tokenwise generation loop and project
attention adapters:

1. all policies process the same token sequence through the same loop;
2. model outputs still use the configured SDPA attention interface;
3. `full_kv_strict_backend` retains all post-RoPE K/V;
4. `streamingllm_strict_candidate` stores pre-RoPE K, applies sink/recent
   retention, and re-rotates the active keys at cache-relative positions;
5. `h2o_strict_candidate` stores post-RoPE K/V per physical KV head and collects
   only current-query probabilities;
6. prompt processing is tokenwise, so H2O accumulation is online and no square
   prefill attention matrix is constructed.

The tokenwise full backend may differ numerically from original one-shot SDPA
prefill. Calibration must report logits and token-level divergence. If it is not
token exact, strict-policy comparisons must use `full_kv_strict_backend`, not the
frozen SDPA scores.
