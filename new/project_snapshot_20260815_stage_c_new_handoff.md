# Stage C New Workspace Handoff

## C0-B2 Submission

- Status: submitted, awaiting observable scheduler output.
- Slurm job ID: `5163`.
- Output root: `new/outputs/stage_c0_b2_20260815_preflight/`.
- Pre-submission seal SHA-256: `9fc544ad89a19175731e8b66c94a07afa48a3cca668bb5c367177b7f2b1ddfb2`.
- Frozen B2 manifest SHA-256: `a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df`.
- Frozen C0-B v1.1 protocol SHA-256: `bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc`.

The job runs 200 contexts, one GPU, and only a Q/K prefill observer. Generation,
predictions, gold labels, metrics, and invalidity fields are not loaded. Output
validation and analysis must be run only after all 200 records have appeared.

## Implementation

- `scripts/stage_c0_b2/run_stage_c0_b_gpu_b2.py`: fail-closed GPU runner.
- `scripts/stage_c0_b2/prepare_stage_c0_b_gpu_b2.py`: frozen-input and CPU preflight.
- `scripts/stage_c0_b2/analyze_stage_c0_b_gpu_b2.py`: post-run validation and diagnostic analysis.
- `scripts/stage_c0_b2/submit_stage_c0_b_gpu_b2.py`: one-time sealed submission wrapper.

The B2 annotation source contains a duplicate `LaMP-3/rag/2113` identity. The
resolver selects only the version whose canonical hash is pinned in the frozen
manifest, so source record order cannot change the diagnostic input.
