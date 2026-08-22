# Candidate Algorithm: Personalized Shared-Complement KV

Method identifier:

```text
personalized_shared_complement_kv_candidate
```

## Inputs

For each frozen context and page size 16:

```text
q = CURRENT_QUERY_ANCHOR page mass
h = HISTORY_ANCHOR page mass
g = PROFILE_ANCHOR page mass (PAG only)
page semantic compositions
```

All vectors are read from sealed C0-B artifacts. No prompt rebuilding,
retokenization, retrieval, profile generation, gold, or outcome is used.

## Deterministic Selection Rule

```text
S = protected_core(page metadata)
if |S| > B:
    return top-B core pages by constraint mass, page_id tie-break, status CORE_OVERFLOW

persona(p) = (h(p)+g(p))/2 for PAG, h(p) for RAG
O_qp = sum_p min(q(p), persona(p))
shared_slots = round((B-|S|) * O_qp)

shared(p) = min(q(p), persona(p))

while |S| < B and |S|-|protected_core| < shared_slots and candidates remain:
    choose p maximizing shared(p), then q(p)+h(p)+g(p), then -page_id
    add p only if shared(p) > 0

while |S| < B:
    gain(p|S) = max(
        q(p)/(1+sum_S q),
        h(p)/(1+sum_S h),
        g(p)/(1+sum_S g) if profile exists
    )
    choose p maximizing (gain(p|S), q(p)+h(p)+g(p), -page_id)
    add p
```

The shared pass has no hand-picked fraction or threshold. Its slot count is a
deterministic continuous function of measured overlap, rounded by the frozen
nearest-integer rule. The remaining budget is filled by conditional marginal
utility. Thus overlap is used directly rather than estimated once and converted
into a tuned threshold.

## Candidate Ablations

- `query_only_topk`: q-only Top-K.
- `history_only_topk`: h-only Top-K.
- `profile_only_topk`: g-only Top-K where available.
- `naive_union_truncated`: union of q/h/g Top-K lists, truncated by fixed
  page_id tie-break.
- `weak_weighted_score`: explicit `0.5*q + 0.25*h + 0.25*g` normalization,
  reported only as a weak non-novel baseline.
- `shared_only`: core plus shared pass, no marginal fill oracle beyond page_id.
- `shared_plus_query_complement`: core/shared plus q marginal only.
- `shared_plus_persona_complement`: core/shared plus max(h,g) marginal only.
- `full_shared_complement`: the primary policy above.

No task-name branch or outcome-dependent parameter appears in any policy.
