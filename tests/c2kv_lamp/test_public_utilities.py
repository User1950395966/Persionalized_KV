import json
from pathlib import Path

from src.c2kv_lamp.checkpoint import validate_trained_extractor
from src.c2kv_lamp.common import atomic_write_json, canonical_json, sha256_text
from src.c2kv_lamp.data import (
    current_task_text,
    exact_current_history_matches,
    serialize_history_document,
)
from src.c2kv_lamp.evaluation import aggregate_condition, clustered_bootstrap_delta, parse_prediction


def test_canonical_hash_and_atomic_json(tmp_path: Path) -> None:
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'
    assert sha256_text("hello") == sha256_text("hello")
    path = tmp_path / "nested" / "record.json"
    atomic_write_json(path, {"status": "ok", "count": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"count": 2, "status": "ok"}


def test_task_formatting_preserves_complete_documents_and_detects_exact_match() -> None:
    sample = {
        "id": "q1",
        "input": 'Choose the best paper for title "A Study" from [1]: x [2]: y',
        "profile": [
            {"id": "h1", "title": "A Study", "abstract": "Previous work"},
            {"id": "h2", "title": "Other", "abstract": "Other work"},
        ],
    }
    assert serialize_history_document("LaMP-1", sample["profile"][0]) == (
        "[Historical paper]\nTitle: A Study\nAbstract: Previous work"
    )
    assert current_task_text("LaMP-1", sample).endswith(
        "Output exactly one candidate label from: [1], [2]. Do not explain."
    )
    assert exact_current_history_matches("LaMP-1", sample) == ["h1"]


def test_strict_parsing_and_task_aggregation() -> None:
    assert parse_prediction("LaMP-1", "[2]") == ("[2]", True)
    assert parse_prediction("LaMP-1", "[3]") == (None, False)
    assert parse_prediction("LaMP-3", "5") == (5, True)
    assert parse_prediction("LaMP-3", "rating: 5") == (None, False)
    rows = [
        {"condition": "FULL", "status": "SUCCESS", "valid_output": True,
         "parsed_prediction": 4, "gold": "5"},
        {"condition": "FULL", "status": "SUCCESS", "valid_output": True,
         "parsed_prediction": 5, "gold": "5"},
        {"condition": "FULL", "status": "FAILED", "valid_output": False},
    ]
    result = aggregate_condition("LaMP-3", rows, planned=3)
    assert result["successful_generations"] == 2
    assert result["engineering_failures"] == 1
    assert result["mae_valid"] == 0.5


def test_clustered_bootstrap_reports_user_level_clusters() -> None:
    pairs = [
        {"user_id": "u1", "delta": 1.0},
        {"user_id": "u1", "delta": 0.0},
        {"user_id": "u2", "delta": -1.0},
    ]
    result = clustered_bootstrap_delta(pairs, lambda row: row["delta"], seed=7, iterations=100)
    assert result["clusters"] == 2
    assert result["pairs"] == 3
    assert result["delta"] == 0.0
    assert result["ci_low"] <= result["delta"] <= result["ci_high"]


def test_checkpoint_validator_reports_missing_public_artifact(tmp_path: Path) -> None:
    result = validate_trained_extractor(tmp_path / "missing")
    assert result["status"] == "MISSING"
    assert "checkpoint directory does not exist" in result["errors"]
