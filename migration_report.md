# Migration Audit Report

Audit date: 2026-08-22

## Scope and invariants

- Repository: `model_lamp`
- Current branch: `main`
- Current tip before this audit: `e0795fe`
- Remote: `git@github.com:User1950395966/model_lamp.git`
- No experiment code, frozen protocol, baseline artifact, or result was changed by
  this migration task.
- Three pre-existing tracked script modifications and all pre-existing untracked
  additive files were preserved in place.
- No GPU process, Slurm job, result generation, deletion, or file move was run.
- No test suite or model execution was run during this audit; validation is reserved
  for the target server after local inputs are restored.

## Inventory at audit time

The existing Git index contains 212 files (about 1.50 MiB). The non-generated
candidate source/configuration/documentation tree contains about 338 files (about
3.22 MiB before removing local manifests and adding these reports). The expected
GitHub payload is therefore a few MiB, excluding local models and experiment data.

The local runtime directories are much larger and are intentionally outside the
repository payload:

| Area | Observed files | Observed size | Decision |
| --- | ---: | ---: | --- |
| `outputs/` | 359,665 | about 688.7 GiB | ignore; generated results and traces |
| `new/outputs/` | 520 | about 1.43 GiB | ignore; Stage C run products |
| `logs/` | present | about 920 KiB | ignore; scheduler/runtime logs |
| local PDFs | 2 | about 19.0 MiB | ignore; paper copies, not project docs |

Individual generated files above 20 MiB were found only below the ignored output
trees (NPZ/JSONL traces up to roughly 36 MiB in `new/outputs/`, and result traces up
to roughly 503 MB in `outputs/`). None was staged or deleted.

## Intended upload set

The staged repository is intended to contain:

- `src/`, including the existing baselines, strict-KV backend, Stage B consumers,
  and additive `src/kv_innovation/` code;
- `scripts/`, including runners, validators, protocol tools, and Slurm templates;
- `tests/`, including the Stage B and Stage C contract tests;
- `configs/`, including YAML templates and the existing configuration README;
- `docs/`, including the Stage C protocol/design/audit documents;
- `new/src/`, `new/scripts/`, `new/tests/`, and `new/docs/` as additive Stage C
  handoff material (the directory is not treated as a result directory);
- the small frozen `new/manifests/stage_c1/small_pilot_manifest.jsonl` selection
  manifest (about 41 KiB), because it contains only reproducibility identities and
  is required by the Stage C1 pilot;
- root README, project snapshots, `.env.example`, `requirements.txt`, and the
  migration/security documents.

The two existing `configs/kv_strict/manifests/*.json` files remain ignored because
they are data-derived sample/user manifests. The Stage C1 manifest seal is also
ignored because it embeds a server-specific absolute path; the seal can be
recreated on the target server from the retained manifest.

## Intended ignored set

The updated `.gitignore` excludes:

- `outputs/`, `new/outputs/`, `logs/`, and known root Stage B4/Stage C0-B run roots;
- model directories (`models/`), datasets, Hugging Face caches, `cache/`,
  `checkpoint/`, `checkpoints/`, profile caches, and WandB/TensorBoard data;
- `*.pt`, `*.pth`, `*.bin`, `*.safetensors`, `*.ckpt`, `*.onnx`, `*.npz`,
  `*.parquet`, and other large intermediate formats;
- generated `*.jsonl` files except the one explicitly retained Stage C1 manifest;
- Slurm output, logs, PIDs, Python/IDE caches, temporary files, `.orig` backups,
  credentials, private keys, and local paper PDFs;
- root-level Stage B postfix attestation snapshots.

The stage rule is deliberately precise. It does not ignore `scripts/stage_c/`,
`src/stage_b3/`, `src/stage_b4/`, or `docs/stage_c/`.

## Pending staging snapshot

After applying the ignore rules and running `git add -A` (but before any commit),
the index contains 345 files totaling about 3.01 MiB. Relative to `e0795fe`, the
pending change is 137 files: 133 additions and 4 modifications, with 33,688 added
lines and 4 removed lines. The only staged file matching a large-artifact suffix is
the explicitly retained 41 KiB Stage C1 manifest named above.

The staged path audit found no `outputs/`, `logs/`, model, cache, checkpoint, weight,
NPZ, parquet, runtime log, or Python-cache path. `git diff --cached --check` reports
5,182 whitespace diagnostics, overwhelmingly intentional Markdown hard-line-break
spaces in preserved historical snapshots and protocol notes; those files were not
reformatted because they are archival or frozen records.

## Files requiring secure transfer or regeneration

The following are not in Git and must be supplied separately on the new server:

- Qwen/Hugging Face model weights and tokenizer;
- the LaMP raw/processed dataset and any local profile cache;
- frozen Stage B baseline/reference outputs and Stage B4 full-data artifacts;
- frozen Stage C0-A/C0-B input artifacts, annotations, and any ignored manifests;
- local strict-KV reference directories and validation reports;
- `.env` values, scheduler/account settings, and any secrets from a secure secret
  store (never copy them into Git or chat);
- Python/CUDA/Transformers environment files or wheels that are not represented by
  `requirements.txt`.

Caches and generated outputs should be regenerated only after the frozen inputs are
copied and verified. This audit did not regenerate anything.

## Current decision

The repository is ready for a reviewable staging pass, not for an automatic commit
or push. The exact staged file list and `git diff --stat` must be reviewed before
any future commit.
