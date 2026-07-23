# Strict KV Invalid-Output Diagnosis Plan

## Scope

The source is the locally selected Stage C directory supplied through `STRICT_KV_STAGE_C_ROOT`. The diagnosis explains invalid outputs; it does not tune a KV algorithm, prompt, parser, or metric.

## Static case set

Extract every record with `parsed_but_invalid_prediction`, `parser_failure`, or
a null metric contribution. Pair records by task, prompt method, and locked
sample key. Preserve raw prompt/token IDs, raw output/token IDs, parsed output,
allowed space, strict-full output, divergence, eviction metadata, and retained
positions. The Stage C source tree is hashed before and after analysis.

## Token regions

Annotate the existing rendered prompt without changing it. Atomic regions are:

- system instruction;
- task definition;
- output-format instruction;
- candidate labels;
- rating range;
- current query;
- user or retrieved history;
- profile summary;
- separators;
- assistant prefix.

Character offsets are projected through the Qwen tokenizer offset map and must
reproduce the frozen Stage C token IDs exactly. Atomic token spans may not
overlap or leave gaps. The diagnostic instruction oracle protects every token
outside history/profile regions, so it can compress only personalization
context.

## Retention evidence boundary

StreamingLLM Stage C traces contain retained identities at every token and can
support exact generation-start and per-eviction region retention. H2O Stage C
traces contain only final per-layer/per-KV-head layouts. H2O per-step retention
is therefore marked unavailable in static outputs and is collected in the
small diagnostic rerun. It must not be inferred from aggregate eviction counts.

## Root-cause evidence

Each case receives a preliminary primary cause, optional secondary causes, and
explicit evidence from region retention, first divergence, first eviction, and
paired output. Final classification additionally uses budget sensitivity,
instruction-oracle, and phase-separation results. Allowed labels are:

- `INSTRUCTION_REGION_EVICTED`
- `CANDIDATE_REGION_EVICTED`
- `CURRENT_QUERY_REGION_EVICTED`
- `RATING_RANGE_EVICTED`
- `HISTORY_OVERCOMPRESSION`
- `DECODE_ONLY_DIVERGENCE`
- `MODEL_FORMAT_INSTABILITY`
- `STRICT_FULL_INVALID`
- `MULTIFACTOR`
- `UNRESOLVED`

## Diagnostic manifest

Select the first two Stage C original-index contexts for every combination of
LaMP-1/2/3 and `rag`/`proper_style_pag` where strict full is valid and at least
one compressed policy is invalid. This yields 12 locked contexts. Selection is
deterministic and independent of new outputs.

## Model diagnostics

Budget sensitivity uses budgets 48, 96, 192, and 384. Strict full runs once per
context; both compressed candidates run at every budget. No-compression cases
are recorded as such.

Instruction oracles are explicitly diagnostic:

- `streamingllm_instruction_oracle`
- `h2o_instruction_oracle`

They retain all non-history/profile prompt tokens and apply the configured
history budget only to compressible context. Their effective total cache can be
larger than the nominal history budget and is always reported. They are not
registry baselines and cannot enter a paper baseline table.

Phase separation compares current full compression with full-prefill/decode
compression and compressed-prefill/frozen-decode only where the cache
transition is implemented with synchronized K/V/score/position state. Any
unsupported combination is emitted as `UNRESOLVED`, not approximated silently.

## Readiness

Static analysis starts at `DIAGNOSIS_INCOMPLETE`. The model diagnostic may
recommend `READY_FOR_BUDGET_PILOT` only after all expected records are present,
no fallback occurred, most invalid cases have evidence-backed causes, and the
remaining unknowns cannot invalidate an entire later pilot. This stage cannot
set `STRICT_REPRODUCTION_READY` or unlock formal strict names.
