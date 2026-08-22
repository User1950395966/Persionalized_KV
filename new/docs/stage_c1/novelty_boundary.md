# Stage C1 Novelty Boundary

## Focused Overlap Audit

The parent project identifies and freezes the following relevant families:

- Quest: query-conditioned page criticality and sparse page access. C0-B is
  explicitly Quest-inspired, but our proposed policy is permanent retention
  under a fixed budget and uses multiple personalization anchors.
- StreamingLLM: attention sinks plus recent-token retention. The strict local
  candidate is a correctness-oriented Qwen RoPE/GQA adaptation. It has no
  profile/history complement allocation.
- H2O: heavy-hitter plus recent-token retention. The strict local candidate
  uses paper-style full-prompt prefill, but still does not model shared versus
  marginal query/persona utility.
- SnapKV/PyramidKV-style approaches: query or layer/head-dependent eviction
  and layer-wise budget structure. They do not use a decomposed global-profile
  and retrieved-history complement conditioned on an already selected set.
- Generic weighted multi-score or region-aware policies: a linear score such
  as `alpha*q + beta*p + gamma*c` is an explicit weak ablation here, not the
  primary contribution.

## Claim Boundary

The proposed novelty is narrow:

> Under a fixed actual KV budget, select each page once while preserving a
> protected task-constraint core, high-overlap shared query-persona utility,
> and conditional marginal query/history/profile complements.

This is not claimed as a new query-aware score, task-aware score,
region-aware score, or universal KV compressor. The contribution requires two
tests: (1) offline selected-set changes must expose the predicted complements,
and (2) a matched-budget causal intervention must improve paired fidelity.

## Falsification Boundary

The method is rejected if it is functionally equivalent to query-only Top-K,
does not increase the intended complement coverage, violates the page budget,
or fails to improve paired strict-full fidelity in the small intervention. No
test outcome may be used to tune thresholds or rescue the method.
