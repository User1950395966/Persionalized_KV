# Strict StreamingLLM Notes

Source: the StreamingLLM paper, primarily Sections 3.1 and 3.2.

## Paper requirements

- Window attention fails when the initial attention-sink KV entries leave the
  cache.
- Retain several initial sink tokens plus the most recent rolling tokens.
- Four initial tokens generally restored perplexity for the paper's vanilla
  Llama-style experiments; this is a tested default, not a universal constant.
- Assign positions by order in the active cache rather than original text
  position.
- For RoPE, retain keys before rotary transformation and apply RoPE to rolling
  keys at each decode phase using their current cache-relative positions.

## Qwen2.5 implications

Qwen2.5-7B-Instruct uses RoPE. Gathering its ordinary HuggingFace
`past_key_values` only gathers keys whose original positions are already encoded.
That operation cannot implement the paper's rolling positional re-indexing.

A strict Qwen path needs a model-specific attention/cache implementation that:

1. stores pre-RoPE keys;
2. keeps fixed sink identities and rolling recent identities;
3. maps retained keys to contiguous cache-relative positions;
4. re-rotates retained keys for each active cache layout;
5. assigns the next query the following cache-relative position;
6. keeps masks, values, and generated-token accounting aligned.

The current `HFLMWrapper` cannot provide these guarantees. Calling HuggingFace
default `generate()` also does not solve them without a compatible custom cache.

## Candidate scope

`streamingllm_strict_candidate` implements and validates only the paper-derived
retention and cache-position plan. It intentionally raises if a runtime asks it
to claim strict readiness without pre-RoPE key storage and RoPE reapplication.

`streamingllm_approx` remains unchanged and must continue to be reported as an
approximation.

## Required model-level validation

- sink and recent identities are retained after every eviction;
- cache length never exceeds budget;
- retained key target positions are contiguous;
- the next query position follows the active cache;
- keys are re-rotated rather than merely relabeled;
- below-budget logits match same-backend full KV;
- no strict-name code path imports or delegates to `StreamingLLMPolicy`;
- long generation survives many rolling updates without position drift.
