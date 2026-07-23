"""Stage C invalid-output extraction, pairing, and deterministic manifests."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


FULL_POLICY = "full_kv_strict_backend"
COMPRESSED_POLICIES = (
    "streamingllm_strict_candidate",
    "h2o_strict_candidate",
)
INVALID_STATUSES = {"parsed_but_invalid_prediction", "parser_failure"}
ROOT_CAUSES = {
    "INSTRUCTION_REGION_EVICTED",
    "CANDIDATE_REGION_EVICTED",
    "CURRENT_QUERY_REGION_EVICTED",
    "RATING_RANGE_EVICTED",
    "HISTORY_OVERCOMPRESSION",
    "DECODE_ONLY_DIVERGENCE",
    "MODEL_FORMAT_INSTABILITY",
    "STRICT_FULL_INVALID",
    "MULTIFACTOR",
    "UNRESOLVED",
}


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def content_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def is_invalid_or_null(record: Mapping[str, object]) -> bool:
    return (
        record.get("prediction_validity_status") in INVALID_STATUSES
        or record.get("parse_status") == "parser_failure"
        or record.get("metric_contribution") is None
    )


def extract_invalid_cases(records: Iterable[Mapping[str, object]]) -> List[dict]:
    return [dict(record) for record in records if is_invalid_or_null(record)]


def record_key(record: Mapping[str, object], include_policy: bool = True) -> Tuple[str, ...]:
    base = (
        str(record.get("task")),
        str(record.get("prompt_method")),
        str(record.get("sample_key", record.get("sample_id"))),
    )
    return base + (str(record.get("policy")),) if include_policy else base


def pair_records(records: Iterable[Mapping[str, object]]) -> Dict[Tuple[str, str, str], Dict[str, dict]]:
    paired: Dict[Tuple[str, str, str], Dict[str, dict]] = defaultdict(dict)
    for record in records:
        key = record_key(record, include_policy=False)
        policy = str(record.get("policy"))
        if policy in paired[key]:
            raise ValueError(f"duplicate policy record for {key}: {policy}")
        paired[key][policy] = dict(record)
    return dict(paired)


def first_divergence(reference: Sequence[int], candidate: Sequence[int]) -> Optional[int]:
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if int(left) != int(right):
            return index
    return None if len(reference) == len(candidate) else min(len(reference), len(candidate))


def validate_root_cause(value: Mapping[str, object]) -> None:
    primary = value.get("primary_cause")
    secondary = value.get("secondary_causes") or []
    if primary not in ROOT_CAUSES:
        raise ValueError(f"invalid root-cause label: {primary}")
    if any(item not in ROOT_CAUSES for item in secondary):
        raise ValueError("invalid secondary root-cause label")
    evidence = value.get("evidence") or []
    if not evidence:
        raise ValueError("root-cause classification requires evidence")


def reconstruct_metric_from_contributions(task: str, records: Sequence[Mapping[str, object]]) -> Optional[float]:
    values = [record.get("metric_contribution") for record in records]
    if task == "LaMP-3":
        numeric = [float(value) for value in values if value is not None]
        return None if not numeric else sum(numeric) / len(numeric)
    numeric = [0.0 if value is None else float(value) for value in values]
    return None if not numeric else sum(numeric) / len(numeric)


def build_diagnostic_manifest(
    records: Sequence[Mapping[str, object]],
    *,
    per_task_method: int = 2,
) -> dict:
    """Select locked strict-full-valid/compressed-invalid Stage C contexts."""
    paired = pair_records(records)
    candidates = []
    for key, policies in paired.items():
        task, method, _ = key
        if task not in {"LaMP-1", "LaMP-2", "LaMP-3"} or method not in {"rag", "proper_style_pag"}:
            continue
        full = policies.get(FULL_POLICY)
        if not full or full.get("prediction_validity_status") in INVALID_STATUSES:
            continue
        invalid_policies = [
            policy
            for policy in COMPRESSED_POLICIES
            if policy in policies and policies[policy].get("prediction_validity_status") in INVALID_STATUSES
        ]
        if not invalid_policies:
            continue
        candidates.append({
            "task": task,
            "prompt_method": method,
            "sample_id": str(full.get("sample_id")),
            "sample_key": str(full.get("sample_key")),
            "original_index": int(full.get("original_index", 0)),
            "strict_full_status": str(full.get("prediction_validity_status")),
            "compressed_invalid_policies": invalid_policies,
            "stage_c_prompt_token_count": int(full.get("prompt_token_count", 0)),
            "selection_reason": "strict-full valid and at least one compressed candidate invalid in Stage C",
        })
    candidates.sort(key=lambda row: (row["task"], row["prompt_method"], row["original_index"], row["sample_id"]))
    selected = []
    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for row in candidates:
        bucket = (row["task"], row["prompt_method"])
        if counts[bucket] >= int(per_task_method):
            continue
        selected.append(row)
        counts[bucket] += 1
    expected = 3 * 2 * int(per_task_method)
    if len(selected) != expected:
        raise ValueError(f"diagnostic manifest expected {expected} contexts, found {len(selected)}")
    manifest = {
        "schema_version": 1,
        "source": "Stage C locked manifest and outputs",
        "selection_rule": "first two original-index contexts per LaMP-1/2/3 x rag/proper_style_pag with strict-full valid and compressed invalid",
        "selection_independent_of_new_diagnostic_outputs": True,
        "context_count": len(selected),
        "contexts": selected,
    }
    manifest["manifest_sha256"] = content_hash(manifest)
    return manifest


def validate_manifest_hash(manifest: Mapping[str, object]) -> str:
    payload = dict(manifest)
    embedded = payload.pop("manifest_sha256", None)
    digest = content_hash(payload)
    if embedded != digest:
        raise ValueError("diagnostic manifest hash mismatch")
    return digest
