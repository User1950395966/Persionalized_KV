# C2KV x LaMP Integration

This repository now includes a small, public-facing subset of the C2KV x LaMP work in
`src/c2kv_lamp/`. The package is designed for inspection, unit testing, and reuse in
local experiments. It is deliberately independent of the original server layout.

## Included Utilities

- `common.py` provides canonical JSON, SHA-256 helpers, JSONL loading, and atomic writes.
- `data.py` defines LaMP-1/3/5 task formatting, complete-history serialization, chat
  segments, and document identity manifests.
- `evaluation.py` implements strict output parsing, task utility aggregation, and
  user-clustered bootstrap deltas.
- `checkpoint.py` validates C2KV Extractor structure, fixed-ratio contracts, model
  identity, weight-file hashes, and finite-gradient evidence.

The GPU adapter, training modules, SQLite document caches, third-party C2KV repository,
model files, data files, and generated run outputs remain local to the original project.
They are intentionally not vendored into this repository.

## Minimal Example

```python
from src.c2kv_lamp.data import current_task_text, serialized_documents
from src.c2kv_lamp.evaluation import parse_prediction

sample = {
    "id": "example",
    "input": "Generate a title for the following abstract of a paper: ...",
    "profile": [{"abstract": "A prior abstract", "title": "A prior title"}],
}

print(serialized_documents("LaMP-5", sample))
print(current_task_text("LaMP-5", sample))
print(parse_prediction("LaMP-5", "A predicted title"))
```

## Provenance and Portability

The upstream C2KV implementation used by the local experiments is pinned at commit
`832ccd9c985055a95c1e219383e043bb005a1b36`. Reusing the GPU path requires separately
obtaining that upstream code, a compatible local model checkpoint, and legal local LaMP
data. Paths must be supplied by the caller; no `/root/autodl-*` path is required by the
public package.

The package does not claim that the included utilities reproduce a paper method or a
complete benchmark. Results must retain their split, user identity, actual KV slots,
bytes, fill ratio, parser, and decoding provenance.
