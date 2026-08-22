"""Validate and consume immutable Stage B.3 runtime artifacts.

This module intentionally has no imports from prompt builders, retrievers,
profile generators, or tokenizer encoding helpers. Runtime prompt and token
inputs come only from sealed artifacts named by the Stage B.3 manifests.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


EXPECTED_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
EXPECTED_METHODS = ("no_profile", "icl_recent", "rag", "proper_style_pag")
EXPECTED_POLICIES = (
    "full_kv_strict_backend",
    "streamingllm_strict_candidate",
    "h2o_strict_candidate",
)
CONDITION_ORDER = {name: index for index, name in enumerate(EXPECTED_POLICIES)}
PAPER_STYLE_FULL_PROMPT = "paper_style_full_prompt"
PRIMARY_BUDGET = 384


class RuntimeContractError(RuntimeError):
    """Raised when a Stage B.3 runtime or artifact binding is not immutable."""


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_object(value: object) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeContractError(f"cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeContractError(f"JSON artifact is not an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if not raw.endswith(b"\n"):
                    raise RuntimeContractError(f"unterminated JSONL record: {path}:{line_number}")
                if not raw.strip():
                    continue
                try:
                    value = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeContractError(f"invalid JSONL record {path}:{line_number}: {exc}") from exc
                if not isinstance(value, dict):
                    raise RuntimeContractError(f"non-object JSONL record: {path}:{line_number}")
                rows.append(value)
    except OSError as exc:
        raise RuntimeContractError(f"cannot read JSONL artifact {path}: {exc}") from exc
    return rows


def verify_runtime_manifest_seal(output_root: Path) -> dict:
    seal_path = output_root / "runtime_contract" / "runtime_manifest_sha256.json"
    seal = read_json(seal_path)
    entries = list(seal.get("files") or [])
    if not entries:
        raise RuntimeContractError("runtime manifest seal contains no files")
    observed: dict[str, str] = {}
    for entry in entries:
        path = Path(str(entry.get("path", ""))).resolve()
        expected = str(entry.get("sha256", ""))
        if not path.is_file():
            raise RuntimeContractError(f"sealed runtime file is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeContractError(f"runtime manifest hash mismatch: {path}")
        observed[str(path)] = actual
    expected_set_hash = str(seal.get("manifest_set_sha256", ""))
    actual_set_hash = sha256_object(observed)
    if actual_set_hash != expected_set_hash:
        raise RuntimeContractError("runtime manifest set hash mismatch")
    return {
        "seal_path": str(seal_path.resolve()),
        "seal_sha256": sha256_file(seal_path),
        "manifest_set_sha256": actual_set_hash,
        "file_count": len(entries),
    }


def _require_equal(rows: Sequence[Mapping[str, object]], fields: Sequence[str], logical_unit_id: str) -> None:
    for field in fields:
        values = {canonical_json(row.get(field)) for row in rows}
        if len(values) != 1:
            raise RuntimeContractError(f"paired field mismatch for {logical_unit_id}: {field}")


def _validate_policy_row(row: Mapping[str, object]) -> None:
    policy = str(row.get("policy_name", ""))
    if policy not in EXPECTED_POLICIES:
        raise RuntimeContractError(f"unknown or legacy policy: {policy}")
    if row.get("shared_prefill") is not False:
        raise RuntimeContractError(f"shared prefill must be false: {row.get('execution_key')}")
    if policy == EXPECTED_POLICIES[0]:
        if row.get("kv_budget") is not None or row.get("kv_budget_mode") != "full_unbounded":
            raise RuntimeContractError("strict-full must bind the full/unbounded budget sentinel")
        if row.get("prefill_mode") is not None:
            raise RuntimeContractError("strict-full cannot bind an H2O prefill mode")
    elif policy == EXPECTED_POLICIES[1]:
        if int(row.get("kv_budget", -1)) != PRIMARY_BUDGET:
            raise RuntimeContractError("StreamingLLM runtime budget is not 384")
        config = dict(row.get("policy_configuration") or {})
        if int(config.get("sink_size", -1)) != 4:
            raise RuntimeContractError("StreamingLLM sink size does not match the frozen formal config")
        if row.get("prefill_mode") is not None:
            raise RuntimeContractError("StreamingLLM cannot bind an H2O prefill mode")
    else:
        if int(row.get("kv_budget", -1)) != PRIMARY_BUDGET:
            raise RuntimeContractError("H2O runtime budget is not 384")
        if row.get("prefill_mode") != PAPER_STYLE_FULL_PROMPT:
            raise RuntimeContractError("H2O prefill mode is not paper_style_full_prompt")
        config = dict(row.get("policy_configuration") or {})
        if (
            int(config.get("heavy_budget", -1)) != 192
            or int(config.get("recent_budget", -1)) != 192
            or config.get("gqa_aggregation") != "mean"
        ):
            raise RuntimeContractError("H2O heavy/recent/GQA parameters do not match the frozen formal config")
    expected_config_hash = sha256_object(row.get("policy_configuration") or {})
    if row.get("policy_configuration_sha256") != expected_config_hash:
        raise RuntimeContractError(f"policy configuration hash mismatch: {row.get('execution_key')}")


def validate_runtime_matrix(logical_rows: Sequence[Mapping[str, object]], condition_rows: Sequence[Mapping[str, object]]) -> dict:
    if len(logical_rows) != 60:
        raise RuntimeContractError(f"runtime logical-unit count is {len(logical_rows)}, not 60")
    if len(condition_rows) != 180:
        raise RuntimeContractError(f"runtime condition-row count is {len(condition_rows)}, not 180")
    logical_by_id: dict[str, Mapping[str, object]] = {}
    logical_keys: set[tuple[str, str, str]] = set()
    runtime_contract_ids: set[str] = set()
    for row in logical_rows:
        logical_id = str(row.get("logical_unit_id", ""))
        key = (str(row.get("task", "")), str(row.get("method", "")), str(row.get("sample_id", "")))
        if not logical_id or logical_id in logical_by_id or key in logical_keys:
            raise RuntimeContractError(f"duplicate runtime logical unit: {logical_id or key}")
        if key[0] not in EXPECTED_TASKS or key[1] not in EXPECTED_METHODS:
            raise RuntimeContractError(f"out-of-scope runtime logical unit: {key}")
        if row.get("parser_name") != "parser_v1" or not row.get("parser_sha256"):
            raise RuntimeContractError(f"parser-v1 is not explicitly bound: {logical_id}")
        if not row.get("metric_name") or not row.get("metric_sha256"):
            raise RuntimeContractError(f"metric is not explicitly bound: {logical_id}")
        if row.get("worker_id") not in (0, 1):
            raise RuntimeContractError(f"logical unit has no valid worker owner: {logical_id}")
        runtime_contract_id = str(row.get("runtime_contract_id", ""))
        if not runtime_contract_id:
            raise RuntimeContractError(f"logical unit has no runtime contract ID: {logical_id}")
        runtime_contract_ids.add(runtime_contract_id)
        logical_by_id[logical_id] = row
        logical_keys.add(key)
    if len(runtime_contract_ids) != 1:
        raise RuntimeContractError("logical units do not share one runtime contract ID")

    execution_keys: set[str] = set()
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in condition_rows:
        execution_key = str(row.get("execution_key", ""))
        logical_id = str(row.get("logical_unit_id", ""))
        if not execution_key or execution_key in execution_keys:
            raise RuntimeContractError(f"duplicate or empty execution key: {execution_key}")
        if logical_id not in logical_by_id:
            raise RuntimeContractError(f"condition references missing logical unit: {logical_id}")
        if row.get("runtime_contract_id") != logical_by_id[logical_id].get("runtime_contract_id"):
            raise RuntimeContractError(f"condition runtime contract ID mismatch: {execution_key}")
        execution_keys.add(execution_key)
        grouped[logical_id].append(row)
        _validate_policy_row(row)

    shared_fields = (
        "dependency_artifact_id", "dependency_artifact_path", "dependency_sha256",
        "prompt_artifact_id", "prompt_artifact_path", "prompt_text_sha256",
        "token_artifact_id", "token_artifact_path", "token_ids_sha256",
        "generation_config_id", "generation_config_path", "generation_config_sha256",
        "gold_reference_id", "gold_reference_path", "gold_reference_raw_sha256",
        "gold_reference_sha256", "gold_reference_normalization", "gold_normalizer_path",
        "gold_normalizer_sha256",
        "parser_name", "parser_path", "parser_sha256",
        "metric_name", "metric_path", "metric_sha256",
        "model_identifier", "model_config_sha256", "tokenizer_identifier",
        "tokenizer_config_sha256", "chat_template_sha256",
    )
    strict_keys: set[str] = set()
    missing_reference = 0
    for logical_id, logical in logical_by_id.items():
        rows = grouped.get(logical_id, [])
        if len(rows) != 3 or {str(row.get("policy_name")) for row in rows} != set(EXPECTED_POLICIES):
            raise RuntimeContractError(f"logical unit does not have one exact policy triple: {logical_id}")
        _require_equal(rows, shared_fields, logical_id)
        strict = next(row for row in rows if row.get("policy_name") == EXPECTED_POLICIES[0])
        strict_key = str(strict["execution_key"])
        strict_keys.add(strict_key)
        for row in rows:
            if row.get("strict_full_reference_key") != strict_key:
                missing_reference += 1
        for field in shared_fields:
            if canonical_json(logical.get(field)) != canonical_json(strict.get(field)):
                raise RuntimeContractError(f"condition/logical binding mismatch for {logical_id}: {field}")
        if any(int(row.get("worker_id", -1)) != int(logical["worker_id"]) for row in rows):
            raise RuntimeContractError(f"condition triple is split across workers: {logical_id}")
    if len(strict_keys) != 60 or missing_reference:
        raise RuntimeContractError("strict-full reference uniqueness or completeness failed")

    policy_counts = Counter(str(row["policy_name"]) for row in condition_rows)
    worker_units = Counter(int(row["worker_id"]) for row in logical_rows)
    worker_conditions = Counter(int(row["worker_id"]) for row in condition_rows)
    if set(worker_units) != {0, 1} or sum(worker_units.values()) != 60:
        raise RuntimeContractError("worker partition does not cover exactly two workers and all logical units")
    return {
        "logical_unit_count": len(logical_rows),
        "condition_row_count": len(condition_rows),
        "policy_counts": dict(sorted(policy_counts.items())),
        "execution_key_duplicate_count": 0,
        "missing_condition_count": 0,
        "strict_full_execution_key_count": len(strict_keys),
        "strict_full_duplicate_plan_count": 0,
        "compressed_missing_strict_full_reference_count": missing_reference,
        "worker_logical_unit_counts": {str(key): value for key, value in sorted(worker_units.items())},
        "worker_condition_counts": {str(key): value for key, value in sorted(worker_conditions.items())},
    }


def _index_rows(path: Path, key_field: str, cache: dict[tuple[str, str], dict[str, dict]]) -> dict[str, dict]:
    cache_key = (str(path.resolve()), key_field)
    if cache_key not in cache:
        rows = read_jsonl(path)
        indexed = {str(row.get(key_field, "")): row for row in rows}
        if len(indexed) != len(rows) or "" in indexed:
            raise RuntimeContractError(f"artifact index has duplicate or empty {key_field}: {path}")
        cache[cache_key] = indexed
    return cache[cache_key]


def _gold_map(path: Path, cache: dict[str, dict[str, str]]) -> dict[str, str]:
    key = str(path.resolve())
    if key not in cache:
        payload = read_json(path)
        rows = list(payload.get("golds") or [])
        values = {str(row.get("id", "")): str(row.get("output", "")) for row in rows}
        if len(values) != len(rows) or "" in values:
            raise RuntimeContractError(f"gold artifact has duplicate or empty ids: {path}")
        cache[key] = values
    return cache[key]


def load_logical_artifact(row: Mapping[str, object], *, verify_hashes: bool = True) -> dict:
    prompt_path = Path(str(row["prompt_artifact_path"])).resolve()
    token_path = Path(str(row["token_artifact_path"])).resolve()
    prompt = prompt_path.read_text(encoding="utf-8")
    token_ids = json.loads(token_path.read_text(encoding="utf-8"))
    if not isinstance(token_ids, list) or not token_ids or any(not isinstance(value, int) for value in token_ids):
        raise RuntimeContractError(f"token artifact is not a non-empty integer array: {token_path}")
    if verify_hashes:
        if sha256_text(prompt) != row.get("prompt_text_sha256"):
            raise RuntimeContractError(f"prompt artifact hash mismatch: {prompt_path}")
        if sha256_object(token_ids) != row.get("token_ids_sha256"):
            raise RuntimeContractError(f"token IDs hash mismatch: {token_path}")
        if row.get("token_file_sha256") and sha256_file(token_path) != row.get("token_file_sha256"):
            raise RuntimeContractError(f"token file hash mismatch: {token_path}")
        if len(token_ids) != int(row.get("prompt_token_count", -1)):
            raise RuntimeContractError(f"token count mismatch: {token_path}")
    return {"prompt": prompt, "token_ids": token_ids}


def dry_run_artifact_consumer(output_root: Path) -> dict:
    output_root = output_root.resolve()
    seal = verify_runtime_manifest_seal(output_root)
    logical_path = output_root / "runtime_contract" / "runtime_logical_unit_manifest.jsonl"
    condition_path = output_root / "runtime_contract" / "runtime_condition_manifest.jsonl"
    logical_rows = read_jsonl(logical_path)
    condition_rows = read_jsonl(condition_path)
    matrix = validate_runtime_matrix(logical_rows, condition_rows)
    contract = read_json(output_root / "runtime_contract" / "runtime_contract.json")
    contract_ids = {str(row["runtime_contract_id"]) for row in logical_rows}
    if contract_ids != {str(contract.get("runtime_contract_id", ""))}:
        raise RuntimeContractError("runtime contract JSON and manifests bind different contract IDs")
    index_cache: dict[tuple[str, str], dict[str, dict]] = {}
    gold_cache: dict[str, dict[str, str]] = {}
    generation_config_paths: set[str] = set()
    unicode_units = 0
    for row in logical_rows:
        artifacts = load_logical_artifact(row)
        if any(ord(character) > 127 for character in artifacts["prompt"]):
            unicode_units += 1
        dependency_path = Path(str(row["dependency_artifact_path"])).resolve()
        if sha256_file(dependency_path) != row.get("dependency_artifact_path_sha256"):
            raise RuntimeContractError(f"dependency index file hash mismatch: {dependency_path}")
        dependencies = _index_rows(dependency_path, "dependency_artifact_id", index_cache)
        dependency = dependencies.get(str(row["dependency_artifact_id"]))
        if dependency is None or dependency.get("dependency_sha256") != row.get("dependency_sha256"):
            raise RuntimeContractError(f"dependency binding mismatch: {row['logical_unit_id']}")
        prompt_index_path = Path(str(row["prompt_index_path"])).resolve()
        if sha256_file(prompt_index_path) != row.get("prompt_index_sha256"):
            raise RuntimeContractError(f"prompt index file hash mismatch: {prompt_index_path}")
        prompts = _index_rows(prompt_index_path, "prompt_artifact_id", index_cache)
        prompt = prompts.get(str(row["prompt_artifact_id"]))
        if prompt is None or prompt.get("prompt_text_sha256") != row.get("prompt_text_sha256"):
            raise RuntimeContractError(f"prompt index binding mismatch: {row['logical_unit_id']}")
        token_index_path = Path(str(row["token_index_path"])).resolve()
        if sha256_file(token_index_path) != row.get("token_index_sha256"):
            raise RuntimeContractError(f"token index file hash mismatch: {token_index_path}")
        tokens = _index_rows(token_index_path, "token_artifact_id", index_cache)
        token = tokens.get(str(row["token_artifact_id"]))
        if token is None or token.get("token_ids_sha256") != row.get("token_ids_sha256"):
            raise RuntimeContractError(f"token index binding mismatch: {row['logical_unit_id']}")
        for token_field, row_field in (
            ("rendered_chat_prompt_sha256", "rendered_chat_prompt_sha256"),
            ("tokenizer_revision", "tokenizer_identifier"),
            ("tokenizer_config_sha256", "tokenizer_config_sha256"),
            ("chat_template_sha256", "chat_template_sha256"),
        ):
            if token.get(token_field) != row.get(row_field):
                raise RuntimeContractError(f"tokenizer/chat-template binding mismatch: {row['logical_unit_id']}")
        gold_path = Path(str(row["gold_reference_path"])).resolve()
        if sha256_file(gold_path) != row.get("gold_reference_file_sha256"):
            raise RuntimeContractError(f"gold reference file hash mismatch: {gold_path}")
        raw_gold = _gold_map(gold_path, gold_cache).get(str(row["gold_reference_record_id"]))
        if raw_gold is None or sha256_text(raw_gold) != row.get("gold_reference_raw_sha256"):
            raise RuntimeContractError(f"raw gold reference binding mismatch: {row['logical_unit_id']}")
        normalized_gold = str(row.get("gold_reference_value", ""))
        if sha256_text(normalized_gold) != row.get("gold_reference_sha256"):
            raise RuntimeContractError(f"gold reference binding mismatch: {row['logical_unit_id']}")
        normalizer_path = Path(str(row["gold_normalizer_path"])).resolve()
        if sha256_file(normalizer_path) != row.get("gold_normalizer_sha256"):
            raise RuntimeContractError(f"gold normalizer source hash mismatch: {normalizer_path}")
        generation_config_path = Path(str(row["generation_config_path"]).split("#", 1)[0]).resolve()
        generation_config_paths.add(str(generation_config_path))
        generation_contract = read_json(generation_config_path)
        if (
            generation_contract.get("generation_config_sha256") != row.get("generation_config_sha256")
            or sha256_object(generation_contract.get("generation_config")) != row.get("generation_config_sha256")
        ):
            raise RuntimeContractError(f"generation config binding mismatch: {generation_config_path}")
        for path_field, hash_field in (
            ("parser_path", "parser_sha256"),
            ("metric_path", "metric_sha256"),
            ("model_config_path", "model_config_sha256"),
            ("tokenizer_config_path", "tokenizer_config_file_sha256"),
        ):
            path = Path(str(row[path_field])).resolve()
            if sha256_file(path) != row.get(hash_field):
                raise RuntimeContractError(f"runtime source hash mismatch: {path}")
        for path_field, hash_field in (
            ("source_stage_b_protocol_seal", "source_stage_b_protocol_seal_sha256"),
            ("source_stage_b2c_seal", "source_stage_b2c_seal_sha256"),
            ("source_stage_b1r_seal", "source_stage_b1r_seal_sha256"),
        ):
            path = Path(str(row[path_field])).resolve()
            if sha256_file(path) != row.get(hash_field):
                raise RuntimeContractError(f"source seal hash mismatch: {path}")
    policy_source_files: set[str] = set()
    for row in condition_rows:
        config = dict(row.get("policy_configuration") or {})
        for path_field, hash_field in (
            ("source_config_path", "source_config_sha256"),
            ("algorithm_path", "algorithm_sha256"),
            ("prefill_core_path", "prefill_core_sha256"),
        ):
            if path_field not in config:
                continue
            path = Path(str(config[path_field])).resolve()
            if sha256_file(path) != config.get(hash_field):
                raise RuntimeContractError(f"policy runtime source hash mismatch: {path}")
            policy_source_files.add(str(path))
    return {
        "status": "PASS",
        "seal": seal,
        "matrix": matrix,
        "artifact_rows_checked": len(condition_rows),
        "logical_artifacts_checked": len(logical_rows),
        "unicode_logical_units": unicode_units,
        "dynamic_prompt_retrieval_profile_tokenization_calls": 0,
        "all_paths_readable": True,
        "all_hashes_match": True,
        "all_runtime_configs_resolvable": True,
        "all_parser_metric_bindings_resolvable": True,
        "generation_config_files_checked": len(generation_config_paths),
        "policy_source_files_checked": len(policy_source_files),
    }


def plan_resume(condition_rows: Sequence[Mapping[str, object]], completed_rows: Sequence[Mapping[str, object]]) -> dict:
    expected = {str(row["execution_key"]): row for row in condition_rows}
    if len(expected) != len(condition_rows):
        raise RuntimeContractError("condition manifest contains duplicate execution keys")
    completed: dict[str, Mapping[str, object]] = {}
    for row in completed_rows:
        execution_key = str(row.get("execution_key", ""))
        if not execution_key or execution_key not in expected:
            raise RuntimeContractError(f"completed record has unknown execution key: {execution_key}")
        if execution_key in completed:
            raise RuntimeContractError(f"duplicate completed execution key: {execution_key}")
        if row.get("completion_status") != "completed_success":
            raise RuntimeContractError(f"completed record is corrupt or incomplete: {execution_key}")
        expected_row = expected[execution_key]
        for field in ("logical_unit_id", "policy_name", "runtime_contract_id"):
            if row.get(field) != expected_row.get(field):
                raise RuntimeContractError(f"completed record contract mismatch for {execution_key}: {field}")
        completed[execution_key] = row
    strict_by_logical = {
        str(row["logical_unit_id"]): str(row["execution_key"])
        for row in condition_rows
        if row.get("policy_name") == EXPECTED_POLICIES[0]
    }
    for execution_key, row in completed.items():
        if row.get("policy_name") != EXPECTED_POLICIES[0]:
            strict_key = strict_by_logical[str(row["logical_unit_id"])]
            if strict_key not in completed:
                raise RuntimeContractError(f"compressed completed record lacks committed strict-full reference: {execution_key}")
            if row.get("strict_full_reference_key") != strict_key:
                raise RuntimeContractError(f"compressed record has wrong strict-full reference: {execution_key}")
    ordered = sorted(
        condition_rows,
        key=lambda row: (int(row["worker_id"]), int(row["worker_order"]), CONDITION_ORDER[str(row["policy_name"])]),
    )
    pending = [str(row["execution_key"]) for row in ordered if str(row["execution_key"]) not in completed]
    return {
        "status": "PASS",
        "expected_execution_keys": len(expected),
        "completed_execution_keys": len(completed),
        "skipped_execution_keys": sorted(completed),
        "pending_execution_keys": pending,
        "duplicate_append_count": 0,
        "strict_full_reference_preserved": True,
    }


class FrozenTokenArtifactTokenizer:
    """Tokenizer facade whose encode path returns a bound sealed token array."""

    def __init__(self, base_tokenizer) -> None:
        self._base = base_tokenizer
        self._prompt: str | None = None
        self._token_ids: list[int] | None = None
        self._rendered_prompt: str | None = None

    def bind(self, *, prompt: str, token_ids: Sequence[int], rendered_prompt_sha256: str) -> None:
        rendered = self._base.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if sha256_text(rendered) != rendered_prompt_sha256:
            raise RuntimeContractError("rendered chat prompt differs from the sealed token artifact")
        self._prompt = prompt
        self._token_ids = [int(value) for value in token_ids]
        self._rendered_prompt = rendered

    def apply_chat_template(self, messages, *, tokenize: bool, add_generation_prompt: bool):
        if tokenize or not add_generation_prompt:
            raise RuntimeContractError("Stage B.3 only permits the frozen non-tokenizing chat-template call")
        if self._prompt is None or messages != [{"role": "user", "content": self._prompt}]:
            raise RuntimeContractError("chat-template input is not the bound sealed prompt")
        return self._rendered_prompt

    def __call__(self, rendered_prompt: str, *, return_tensors: str, truncation: bool):
        if return_tensors != "pt" or truncation:
            raise RuntimeContractError("Stage B.3 token adapter received an unsupported encoding request")
        if self._token_ids is None or rendered_prompt != self._rendered_prompt:
            raise RuntimeContractError("backend attempted to encode an unbound prompt")
        import torch

        input_ids = torch.tensor([self._token_ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    def decode(self, *args, **kwargs):
        return self._base.decode(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._base, name)
