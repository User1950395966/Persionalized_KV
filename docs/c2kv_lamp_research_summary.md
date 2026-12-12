# C2KV x LaMP Research Summary

## Research Question

The local study examined independently compressed C2KV document memories under a fixed
actual history-KV budget. The scientific target was free-generation utility on LaMP,
with explicit accounting for document slots, tensor bytes, fill, complete-document
count, provenance, and split identity.

## Engineering Contributions

- Built a provenance-aware LaMP data and history serialization pipeline.
- Added structural and identity checks for trained C2KV Extractor checkpoints.
- Implemented resumable generation records, cache identity binding, and atomic metadata
  writes in the original local project.
- Audited query, user, document, and split overlap before interpreting results.
- Used paired utility summaries, clustered intervals, and explicit stopping rules to
  separate engineering completion from scientific evidence.

## Evidence-Bounded Outcome

The tested per-user recipe-transfer selector did not establish a stable,
deployment-relevant selection increment. This does not show that all C2KV selectors
fail or that personalization is useless. The project paused that selector line because
the remaining common-probe utility-transfer question requires a new split, probe design,
query-only baseline, independent users, and compression-specific validation.

## Scope

This summary describes a local research and engineering effort. It does not claim a
publication-level reproduction, a definitive causal personalization result, or a general
negative result for C2KV. Generated outputs, raw user records, model weights, and private
artifacts are excluded from the public repository.
