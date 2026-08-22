# Stage C.0-B Anchor Definitions

All anchors use only exact, unambiguous frozen prompt tokens. Boundary-ambiguous tokens are excluded from anchors and remain represented in page composition. No gold, prediction, metric, invalid status, or generated text is available to anchor construction.

## Base Anchors

- `CURRENT_QUERY_ANCHOR`: `CURRENT_QUERY` in LaMP-1; `CURRENT_CONTENT` in LaMP-2/3/5/7.
- `PROFILE_ANCHOR`: `USER_PROFILE`, PAG only. It is absent for RAG.
- `HISTORY_ANCHOR`: `RETRIEVED_HISTORY` for both methods.
- `INSTRUCTION_ANCHOR`: `SYSTEM_OR_TASK_INSTRUCTION`.
- `CANDIDATE_OR_LABEL_ANCHOR`: `CANDIDATE_OR_LABEL_SPACE` when present.
- `OUTPUT_CONSTRAINT_ANCHOR`: `OUTPUT_CONSTRAINT`.

Profile, history, instruction, candidate/label, and output-constraint distributions are always retained separately.

## Composites

For PAG, `PERSONALIZATION_COMPOSITE` is the arithmetic mean of separately normalized profile and history page distributions. For RAG it is exactly the history distribution. `CONSTRAINT_COMPOSITE` is the arithmetic mean of all available separately normalized constraint anchors. No learned or task-specific weighting is allowed.

## Shared Evaluation Position

Each anchor token supplies a pre-RoPE projected Q vector from its own prompt-forward hidden state. For the primary diagnostic, every such Q is rotated at the shared first-generation position `prompt_token_count`; prompt K stays at its native position. This makes the page universe causally prior and removes native-position mismatch across early profile, history, and late query tokens.

This rebasing is explicitly a diagnostic counterfactual, not the native attention emitted at the anchor token. Pre-RoPE Q/K is the frozen position-free sensitivity.

Multi-token aggregation is `MAX_OVER_ANCHOR_TOKENS` primary and `MEAN_OVER_ANCHOR_TOKENS` sensitivity. Neither can be selected after results.
