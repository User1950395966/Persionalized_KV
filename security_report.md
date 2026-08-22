# Security and Portability Report

Audit date: 2026-08-22

## Scan scope

The scan covered source, scripts, tests, YAML/JSON/JSONL candidates, documentation,
and `.env.example`. Generated `outputs/`, `new/outputs/`, logs, caches, and model
directories were not treated as upload candidates and were not copied or staged.

## Credential result

- No API key, access token, password assignment, private-key block, GitHub PAT, or
  cloud credential pattern was found in the candidate source/configuration tree.
- `.env.example` contains placeholders only.
- The occurrence `secret-{index}` in
  `tests/kv_innovation/test_stage_c0_b_leakage.py` is synthetic test data, not a
  credential.
- The word `secret` in `.gitignore` is only an ignore rule.

No secret value was printed. No source, protocol, or artifact file was deleted or
rewritten by this scan.

## Server-specific absolute paths

Several files retain paths from the current server. They are recorded here rather
than edited because the experiment logic and frozen protocol are out of scope for
this migration pass. Before running on another server, review these paths and use
environment variables or a local configuration overlay where the runner supports it.

Representative code/configuration hits include:

| Relative path | Lines or fields | Finding |
| --- | --- | --- |
| `scripts/run_stage_b2b_full_profile_generation.py` | 43, 313, 316, 379 | model, data, and Conda defaults |
| `scripts/run_stage_b1_blocker_resolution.py` | 146, 168, 183, 198 | model/data defaults and environment setup |
| `scripts/run_stage_b1r_artifact_materialization.py` | 1020 | data-root default |
| `scripts/prepare_stage_b4_chain_submission.py` | 29-32, 53, 73-83, 148 | repository, Python, Conda, and model defaults |
| `scripts/prepare_stage_b4_full_data_submission.py` | 856-857, 1001-1009 | model/tokenizer and generated launcher paths |
| `scripts/validate_stage_b4_full_data.py` | 6 | repository inserted into `sys.path` |
| `scripts/submit_stage_b3_strict_kv_preflight.sh` | 15, 23 | repository and Conda paths |
| `scripts/submit_strict_kv_method_specific_pilot_dual_gpu.sh` | 27, 34 | data and model exports |
| `scripts/stage_c/*.py` | 37-49, 42, 49, 145, 268, 608 | model/tokenizer and Conda defaults |
| `new/scripts/stage_c0_b2/*.py` | 41, 48, 87 | model and Conda defaults |
| `tests/kv_innovation/test_region_alignment.py` | 17 | local tokenizer path |
| `new/manifests/stage_c1/small_pilot_manifest.seal.json` | 7 | absolute manifest path; file is ignored |

Historical project snapshots and Stage C audit documents also contain absolute paths
as archival records. They are not credentials, but they are not portable commands.

## Other portability notes

- Some Slurm templates default to `/opt/anaconda3`; set `CONDA_ROOT` or adapt the
  launcher on the target system after review.
- Several frozen reports mention old job IDs and output roots. They are retained as
  historical evidence only and are not used as live configuration.
- The two local paper PDFs, generated outputs, logs, and ignored manifests stay out
  of the Git payload.

## Required follow-up on the target server

1. Review the listed hardcoded paths before the first run.
2. Copy model, dataset, and frozen artifacts through an approved secure channel.
3. Create a local ignored `.env` and set model/data/cache/output locations.
4. Recreate or verify the ignored Stage C1 seal after the manifest path is changed.
5. Run only CPU sanity/contract tests first; do not infer experiment results from
   this migration audit.
