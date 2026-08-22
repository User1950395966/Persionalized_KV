# Data Migration Report

Audit date: 2026-08-22 (Asia/Hong_Kong)

Source directory: `/home/xiaopli2/rzh/data/`

This was a read-only audit. No file under the source directory was edited,
renamed, deleted, compressed, or overwritten. No Git write operation (`git
add`, `git commit`, or `git push`) was run for this audit.

## Summary

| Item | Result |
| --- | ---: |
| Regular files | 91 |
| JSON dataset files | 90 |
| Question files | 45 |
| Gold/output files | 45 |
| Other files | 1 (`download_lamp.sh`) |
| Directories | 63 |
| Symlinks | 0 |
| Total bytes | 17,976,920,864 (16.74 GiB) |
| Largest file | 3,416,490,757 bytes (3.18 GiB) |

The largest file is:

`time/LaMP_3/train/train_questions.json`

## Directory structure

```text
data/
├── download_lamp.sh
├── time/
│   └── LaMP_1 ... LaMP_7/
│       └── train/, dev/, test/
└── user/
    └── LaMP_1 ... LaMP_7/ and LaMP_2_new/
        └── train/, dev/, test/
```

Every split contains exactly one `*_questions.json` and one
`*_outputs.json`. The questions files are top-level JSON arrays. The outputs
files are top-level JSON objects containing `task` and `golds`.

## Inventory by split family

The record count below is the count in each questions file; the corresponding
`golds` count is identical for every split.

| Family | Task directory | JSON files | Question/output pairs | Records | Bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| `time` | `LaMP_1` | 6 | 3 | 9,542 | - |
| `time` | `LaMP_2` | 6 | 3 | 11,263 | - |
| `time` | `LaMP_3` | 6 | 3 | 25,000 | - |
| `time` | `LaMP_4` | 6 | 3 | 15,800 | - |
| `time` | `LaMP_5` | 6 | 3 | 17,682 | - |
| `time` | `LaMP_6` | 6 | 3 | 7,321 | - |
| `time` | `LaMP_7` | 6 | 3 | 16,435 | - |
| `user` | `LaMP_1` | 6 | 3 | 14,682 | - |
| `user` | `LaMP_2` | 6 | 3 | 8,240 | - |
| `user` | `LaMP_2_new` | 6 | 3 | 5,382 | - |
| `user` | `LaMP_3` | 6 | 3 | 25,000 | - |
| `user` | `LaMP_4` | 6 | 3 | 16,828 | - |
| `user` | `LaMP_5` | 6 | 3 | 14,682 | - |
| `user` | `LaMP_6` | 6 | 3 | 7,439 | - |
| `user` | `LaMP_7` | 6 | 3 | 13,433 | - |

Family totals:

| Family | Files | JSON bytes |
| --- | ---: | ---: |
| `time` | 42 | 9,128,671,448 |
| `user` | 48 | 8,848,246,750 |

`LaMP_2_new` is a separate user-based movie-tagging variant and must not be
silently substituted for `user/LaMP_2`.

## Classification

### Raw/source data

- All `*_questions.json` files are raw LaMP question/profile records consumed
  by `src/data/lamp_loader.py`.
- `user/` and `time/` are distinct split families, not interchangeable copies.
- `*_outputs.json` files are the released gold/reference records used by the
  loader for target lookup. They are dataset inputs, not runtime experiment
  outputs.

### Preprocessing data

No separate preprocessing directory or derived preprocessing file was found.
The repository loader normalizes records in memory; it does not expect a
preprocessed artifact inside this data directory.

### Cache, embedding, temporary, and runtime artifacts

No cache, embedding, checkpoint, model-weight, temporary, log, or runtime
output file was found. The extension/path audit found no files matching:
`*.pt`, `*.pth`, `*.bin`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.npy`,
`*.npz`, `*.pkl`, `*.pickle`, `*.parquet`, `*.arrow`, `*.h5`, `*.hdf5`,
`*.log`, `*.tmp`, `*.pid`, or checkpoint/cache/log/output directories.

## Integrity checks

The committed provenance checksum manifest is:

`docs/data_provenance/data_manifest_sha256.txt`

It contains 91 standard `sha256sum` lines: 90 JSON dataset files and the
auxiliary `download_lamp.sh` script. Manifest SHA-256:

`63e5e80b98bc8786229074a86133699a36f60c8537122fd879aaa5158be839dd`

The auxiliary downloader is the one non-JSON entry in the manifest. Its
SHA-256 is:

`download_lamp.sh` -> `281d57a8cb72edf9b046c096a425501153b2afef9af2e655b09e23a8d984a6dd`

Checks performed:

- `sha256sum -c data_manifest_sha256.txt`: all 91 entries reported `OK`.
- All 45 questions files were parsed as JSON arrays.
- All 45 outputs files were parsed as JSON objects with `task` and `golds`.
- Every questions/golds record count matched.
- Questions ID sets matched the corresponding gold ID sets for all 45 splits.
- No zero-byte file was found.
- A path/size/mtime inventory before and after hashing was identical.

The checksum manifest is intentionally outside `data/`, so creating it did not
modify the audited dataset tree.

## Migration recommendations

### A. Copy directly

For byte-identical restoration, copy all 90 JSON files, preserving the exact
relative paths and bytes:

- `user/LaMP_1` through `user/LaMP_7`;
- `user/LaMP_2_new` when the new movie-tagging variant is part of the protocol;
- `time/LaMP_1` through `time/LaMP_7` for time-based experiments or provenance.

The frozen repository configurations and Stage B protocol default to
`split_type: user` and currently enumerate LaMP-1, 2, 3, 4, 5, and 7. The
LaMP-6 files are present in this audit and should be retained unless a separate
scope decision explicitly excludes them. Do not infer that a smaller subset is
safe merely because a particular run used fewer tasks.

Copy `download_lamp.sh` with the data when using the committed 91-entry
manifest. It is only a small reproducible download recipe, not a model or
generated artifact.

Recommended transfer pattern (run manually on the source/target hosts):

```bash
rsync -a --info=progress2 /source/path/data/ /target/path/data/
cd /target/path/data
sha256sum -c /path/to/data_manifest_sha256.txt
```

The final command must be run from the target `data/` directory because the
manifest paths are relative (`./user/...`, `./time/...`).

### B. Redownload only with verification

`download_lamp.sh` describes the public LaMP download layout. Redownloading is
acceptable only when the resulting files pass the supplied manifest. Upstream
availability can differ by task/split (the script explicitly notes limitations
for some LaMP-6 and held-out output files), so direct transfer is the safer
choice for exact reproduction. Never replace a checksum-matching file with a
new upstream copy without recording the new hashes and obtaining a protocol
decision.

Models, Hugging Face caches, profile caches, and frozen experiment artifacts are
outside this directory and require separate secure-transfer audits.

### C. Do not migrate as dataset inputs

Do not copy runtime-generated caches, embeddings, checkpoints, logs, temporary
files, or experiment outputs as substitutes for the JSON dataset. None were
found here, but they should remain excluded if created later. Do not upload
these data files to GitHub: the questions contain user/profile material and the
outputs contain gold/reference data. Use an approved private transfer or data
storage channel.

## Target-server restore checklist

1. Copy the directory tree without rewriting JSON or changing filename case.
2. Copy the checksum manifest through the same trusted channel.
3. Run `sha256sum -c` from the target `data/` directory and require all 91
   entries to pass.
4. Set `DATA_ROOT` to the restored data root.
5. Use `split_type=user` for the frozen default protocols; select `time` only
   when the experiment definition says so.
6. Run a CPU-only loader/schema sanity check before any model or Slurm job.
