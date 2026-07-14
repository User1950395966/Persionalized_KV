"""Small IO helpers for JSON, JSONL, YAML, and timestamped outputs."""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from typing import Iterable, List, Mapping, Sequence


_ENV_REFERENCE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")

def timestamp_id() -> str:
    return datetime.now().strftime("%Y%m%d%H%M")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Mapping]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _expand_config_env(value, config_path: str):
    if isinstance(value, dict):
        return {key: _expand_config_env(item, config_path) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_config_env(item, config_path) for item in value]
    if not isinstance(value, str):
        return value

    missing = []

    def replace(match: re.Match) -> str:
        name = match.group("name")
        resolved = os.environ.get(name)
        if resolved is not None:
            return resolved
        default = match.group("default")
        if default is not None:
            return default
        missing.append(name)
        return match.group(0)

    expanded = _ENV_REFERENCE.sub(replace, value)
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise ValueError(f"{config_path}: missing required environment variable(s): {names}")
    return os.path.expanduser(expanded)


def read_yaml(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _expand_config_env(data, path)


def write_csv(path: str, rows: Sequence[Mapping], fields: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})
