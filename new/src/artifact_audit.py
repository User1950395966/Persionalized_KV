"""Fail-closed input sealing for Stage C.0-A offline evidence mining."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


EXPECTED_GIT_COMMIT = "e0795fed46cac265f85b2fc21ab10f3311723ed7"
LIVE_STAGE_B4_MARKERS = ("stage_b4_full_data", "stage_b4_chain")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class InputEntry:
    absolute_path: str
    artifact_type: str
    sha256: str
    size_bytes: int
    source_stage: str
    authority_level: str
    read_only: bool = True
    expected_sha256: str | None = None
    verification_status: str = "RECORDED"


class InputRegistry:
    """Tracks every frozen file opened by the analysis pipeline."""

    def __init__(self, project_root: Path):
        self.project_root = project_root.resolve()
        self._entries: dict[str, InputEntry] = {}

    def register(
        self,
        path: str | Path,
        artifact_type: str,
        source_stage: str,
        authority_level: str,
        expected_sha256: str | None = None,
    ) -> InputEntry:
        resolved = Path(path).resolve()
        text = str(resolved)
        if any(marker in text for marker in LIVE_STAGE_B4_MARKERS):
            raise RuntimeError(f"LIVE_STAGE_B4_RESULT_CONTAMINATION: {resolved}")
        if not resolved.is_file():
            raise RuntimeError(f"MISSING_SEALED_INPUT: {resolved}")
        actual = sha256_file(resolved)
        status = "PASS" if expected_sha256 is None or actual == expected_sha256 else "FAIL"
        entry = InputEntry(
            absolute_path=text,
            artifact_type=artifact_type,
            sha256=actual,
            size_bytes=resolved.stat().st_size,
            source_stage=source_stage,
            authority_level=authority_level,
            expected_sha256=expected_sha256,
            verification_status=status,
        )
        if status != "PASS":
            raise RuntimeError(
                f"FROZEN_ARTIFACT_HASH_MISMATCH: {resolved}: "
                f"expected={expected_sha256} actual={actual}"
            )
        previous = self._entries.get(text)
        if previous and previous.sha256 != actual:
            raise RuntimeError(f"INPUT_CHANGED_DURING_ANALYSIS: {resolved}")
        self._entries[text] = entry
        return entry

    @property
    def entries(self) -> list[InputEntry]:
        return [self._entries[key] for key in sorted(self._entries)]

    def write(self, root: Path, metadata: dict) -> None:
        root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "input_seal_status": "PASS",
            "metadata": metadata,
            "entries": [asdict(row) for row in self.entries],
        }
        json_path = root / "input_manifest.json"
        jsonl_path = root / "input_manifest.jsonl"
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for row in payload["entries"]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        digest = sha256_file(json_path)
        (root / "input_manifest.sha256").write_text(
            f"{digest}  input_manifest.json\n", encoding="utf-8"
        )


def read_json(path: Path, registry: InputRegistry, **identity: str) -> dict:
    registry.register(path, **identity)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_checksum_file(
    checksum_path: Path,
    base_dir: Path,
    registry: InputRegistry,
    source_stage: str,
) -> int:
    registry.register(
        checksum_path,
        artifact_type="checksum_manifest",
        source_stage=source_stage,
        authority_level="SEALED_AUTHORITY",
    )
    checked = 0
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        registry.register(
            base_dir / rel.strip(),
            artifact_type="stage_a_v1_sealed_artifact",
            source_stage=source_stage,
            authority_level="SEALED_AUTHORITY",
            expected_sha256=expected,
        )
        checked += 1
    return checked


def verify_manifest_files(
    rows: Iterable[dict],
    registry: InputRegistry,
    artifact_type: str,
    source_stage: str,
    authority_level: str,
) -> int:
    checked = 0
    for row in rows:
        registry.register(
            row["path"],
            artifact_type=artifact_type,
            source_stage=source_stage,
            authority_level=authority_level,
            expected_sha256=row["sha256"],
        )
        checked += 1
    return checked


def verify_primary_authorities(project_root: Path, registry: InputRegistry) -> dict:
    """Verify all external hashes before any scientific analysis begins."""
    outputs = project_root / "outputs"
    formal_root = outputs / "strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046"
    stage_a = formal_root / "stage_a_pilot_seal_20260724082727"
    b1r = outputs / "stage_b1r_full_universe_artifact_materialization_20260728032254"
    b3_correction = outputs / "stage_b3_job4967_validator_correction_20260729115616"

    integrity_path = stage_a / "source_integrity_after.json"
    integrity = read_json(
        integrity_path,
        registry,
        artifact_type="stage_a_integrity_seal",
        source_stage="STAGE_A",
        authority_level="PRIMARY_SEALED_AUTHORITY",
    )
    formal_count = verify_manifest_files(
        integrity["files"], registry, "formal_pilot_records", "FORMAL_PILOT_STAGE_A", "PRIMARY_SEALED_EVIDENCE"
    )
    if formal_count != 10:
        raise RuntimeError(f"FORMAL_RECORD_SHARD_COUNT_MISMATCH: {formal_count}")

    v1_count = verify_checksum_file(stage_a / "v1_seal" / "SHA256SUMS", stage_a / "v1_seal", registry, "STAGE_A")
    verification = read_json(
        stage_a / "v1_seal_verification.json",
        registry,
        artifact_type="stage_a_seal_verification",
        source_stage="STAGE_A",
        authority_level="PRIMARY_SEALED_AUTHORITY",
    )
    if verification.get("status") != "PASS":
        raise RuntimeError("STAGE_A_V1_SEAL_STATUS_NOT_PASS")

    prompt_manifest = read_json(
        b1r / "seal" / "stage_b1r_prompt_manifest.json",
        registry,
        artifact_type="stage_b1r_prompt_manifest",
        source_stage="STAGE_B1R",
        authority_level="PRIMARY_SEALED_AUTHORITY",
    )
    token_manifest = read_json(
        b1r / "seal" / "stage_b1r_token_manifest.json",
        registry,
        artifact_type="stage_b1r_token_manifest",
        source_stage="STAGE_B1R",
        authority_level="PRIMARY_SEALED_AUTHORITY",
    )
    b1r_index_count = verify_manifest_files(
        prompt_manifest["files"] + token_manifest["files"],
        registry,
        "stage_b1r_prompt_token_index",
        "STAGE_B1R",
        "PRIMARY_SEALED_AUTHORITY",
    )
    source_hashes = read_json(
        b1r / "seal" / "stage_b1r_source_hashes.json",
        registry,
        artifact_type="stage_b1r_source_hashes",
        source_stage="STAGE_B1R",
        authority_level="PRIMARY_SEALED_AUTHORITY",
    )
    for relative, expected in source_hashes["source_module_hashes"].items():
        registry.register(
            project_root / relative,
            artifact_type="frozen_prompt_builder_source",
            source_stage="STAGE_B1R",
            authority_level="PRIMARY_SEALED_AUTHORITY",
            expected_sha256=expected,
        )

    b3_manifest_path = b3_correction / "baseline" / "job4967_artifact_manifest.json"
    b3_manifest = read_json(
        b3_manifest_path,
        registry,
        artifact_type="stage_b3_artifact_manifest",
        source_stage="STAGE_B3_CORRECTION",
        authority_level="ACCEPTED_SEALED_AUTHORITY",
    )
    b3_count = verify_manifest_files(
        b3_manifest["files"], registry, "stage_b3_job4967_artifact", "STAGE_B3", "SANITY_ONLY_ACCEPTED_EVIDENCE"
    )
    acceptance = read_json(
        b3_correction / "acceptance" / "stage_b3_acceptance_decision.json",
        registry,
        artifact_type="stage_b3_acceptance_decision",
        source_stage="STAGE_B3_CORRECTION",
        authority_level="ACCEPTED_SEALED_AUTHORITY",
    )
    if "ACCEPTED" not in json.dumps(acceptance):
        raise RuntimeError("STAGE_B3_ACCEPTANCE_NOT_CONFIRMED")

    return {
        "input_seal_status": "PASS",
        "formal_record_files_verified": formal_count,
        "stage_a_v1_files_verified": v1_count,
        "stage_b1r_indexes_verified": b1r_index_count,
        "stage_b3_files_verified": b3_count,
        "formal_root": str(formal_root),
        "stage_a_root": str(stage_a),
        "stage_b1r_root": str(b1r),
        "stage_b3_root": b3_manifest["job_output_root"],
    }
