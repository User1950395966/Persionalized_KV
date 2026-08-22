# Stage C.0 Semantic Region Taxonomy

状态：`FROZEN_FOR_STAGE_C0_A_ANALYSIS`  
用途：只对 frozen prompt/token sequence 做 analysis-only annotation，不改变 prompt semantics。

## Canonical Regions

| Region | 定义 |
|---|---|
| `SYSTEM_OR_TASK_INSTRUCTION` | chat system instruction 与 task definition，不含独立输出约束 |
| `USER_PROFILE` | `proper_style_pag` 的 frozen rich profile |
| `RETRIEVED_HISTORY` | `rag` 或 `proper_style_pag` 的 frozen retrieved history |
| `ICL_HISTORY` | `icl_recent` 的 frozen recent examples |
| `CURRENT_QUERY` | LaMP-1 citation query stem |
| `CURRENT_CONTENT` | LaMP-2 article、LaMP-3 review、LaMP-5 abstract、LaMP-7 tweet |
| `CANDIDATE_OR_LABEL_SPACE` | LaMP-1 candidates、LaMP-2 category list、LaMP-3 rating scale |
| `OUTPUT_CONSTRAINT` | answer-only / label-only / score-only / generation prefix 及 PAG final instruction |
| `STRUCTURAL_DELIMITER` | exact chat/template markers、section headers 与 field labels |
| `OTHER` | contract-reserved fallback；本次 validated prompts 无未解释 token |

## Task Semantics

| Task | Current input | Candidate/label space | Output constraint |
|---|---|---|---|
| LaMP-1 | `CURRENT_QUERY` | citation candidates | candidate label only |
| LaMP-2 | `CURRENT_CONTENT` | local article categories | category only |
| LaMP-3 | `CURRENT_CONTENT` | rating scale 1–5 | one legal score only |
| LaMP-5 | `CURRENT_CONTENT` | absent | title generation prefix |
| LaMP-7 | `CURRENT_CONTENT` | absent | paraphrase-only instruction/prefix |

## Task × Method Schemas

`I` = instruction, `P` = profile, `R` = retrieved history, `H` = ICL history,
`Q` = current query, `C` = current content, `L` = candidate/label space,
`O` = output constraint, `D` = structural delimiters.

| Task | no_profile | icl_recent | rag | proper_style_pag |
|---|---|---|---|---|
| LaMP-1 | I,Q,L,O,D | I,H,Q,L,O,D | I,R,Q,L,O,D | I,P,R,Q,L,O,D |
| LaMP-2 | I,C,L,O,D | I,H,C,L,O,D | I,R,C,L,O,D | I,P,R,C,L,O,D |
| LaMP-3 | I,C,L,O,D | I,H,C,L,O,D | I,R,C,L,O,D | I,P,R,C,L,O,D |
| LaMP-5 | I,C,O,D | I,H,C,O,D | I,R,C,O,D | I,P,R,C,O,D |
| LaMP-7 | I,C,O,D | I,H,C,O,D | I,R,C,O,D | I,P,R,C,O,D |

所有 20 个 task-method schemas 均在 accepted Stage B.3 的 60 contexts 上做了实例验证；
formal 主证据另外覆盖 `rag/proper_style_pag` 的 500 contexts。taxonomy 不使用 gold、prediction 或 metric。
