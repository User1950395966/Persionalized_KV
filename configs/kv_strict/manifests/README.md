# Local Strict KV Manifests

JSON files in this directory are intentionally ignored. They can contain
selected sample and user identifiers, content hashes, and paths to local frozen
experiment artifacts derived from private LaMP data.

Set `STRICT_KV_LAMP_10SAMPLE_MANIFEST` or
`STRICT_KV_METHOD_SPECIFIC_PILOT_50SAMPLE_MANIFEST` to a locally controlled
manifest path before running the corresponding workflow.

Do not add local manifest JSON, profile caches, raw data, model weights, or
generated run output to Git.
