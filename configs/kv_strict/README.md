# Strict KV Candidate Configurations

These configurations drive correctness-oriented StreamingLLM and H2O candidate
experiments. They do not unlock the formal `strict_streamingllm` or `strict_h2o`
registry names and must not be described as paper-final reproductions.

Run from the repository root after loading local variables:

```bash
set -a; source .env; set +a
```

All model and dataset paths are resolved through `MODEL_PATH` and `DATA_ROOT`.
Configurations that compare with an earlier local run also require the relevant
`FROZEN_V2_REFERENCE_ROOT`, `STRICT_KV_STAGE_C_ROOT`, readiness, diagnostic, or
H2O validation variables documented in `.env.example`. The YAML loader fails
early when a required variable is missing.

## Local Selection Manifests

`STRICT_KV_LAMP_10SAMPLE_MANIFEST` and
`STRICT_KV_METHOD_SPECIFIC_PILOT_50SAMPLE_MANIFEST` identify local JSON
selection manifests. Those manifests are derived from private LaMP data and
local experiment provenance, so they are intentionally ignored by Git. Keep
them under local access controls and regenerate them through the corresponding
strict-KV workflow when needed.

Relative `outputs/` defaults name newly generated artifacts only. Model
weights, datasets, profile caches, checkpoints, logs, manifests, and generated
