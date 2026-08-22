# Stage C0-B2 Execution Record

## Frozen Inputs

- Protocol: `C0_B_v1.1`, SHA-256 `bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc`.
- B2 manifest: 200 fixed contexts, SHA-256 `a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df`.
- Cells: 5 tasks x 2 methods x 20 contexts.
- All frozen prompt, token, payload, dependency, and annotation references are verified before model loading.

The frozen annotation authority contains two records for `LaMP-3/rag/2113`. The B2 manifest pins the canonical hash of the first record. The B2 resolver accepts only that manifest-pinned canonical record, rather than selecting by source-file order. Both records have identical token and region-weight content; the non-pinned duplicate includes an extra `logical_unit_id` metadata field.

## Submission

- Slurm job: `5163`.
- Output root: `new/outputs/stage_c0_b2_20260815_preflight/`.
- Scope: Q/K observer prefill only. Generation, predictions, gold labels, metrics, and invalidity outcomes are disabled/not loaded.

## Post-Run Gate

The offline analyzer must reject the run unless all 200 expected records and arrays exist, hashes match, all 28 layers and four KV groups are present, masses are finite/nonnegative/normalized, and the 10-context hook-equivalence gate passed. Its outputs remain an anchor-conditioned page-criticality diagnostic, not causal evidence that a retention policy improves generation quality.
