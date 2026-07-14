"""Check whether required debug artifacts exist before first-round runs."""
from __future__ import annotations

import json
import os
import sys
from typing import Any


QWEN_PATH = "outputs/debug/qwen_attention_shapes.json"
H2O_PATH = "outputs/debug/h2o_debug.json"


def _load_json(path: str) -> tuple[Any | None, str | None]:
    if not os.path.exists(path):
        return None, f"missing file: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        return None, f"cannot read {path}: {exc}"
    if not obj:
        return None, f"empty json: {path}"
    return obj, None


def _nonempty(obj: dict, key: str) -> str | None:
    if key not in obj or obj.get(key) in (None, "", [], {}):
        return f"qwen shape field is empty: {key}"
    return None


def main() -> int:
    reasons = []
    qwen, err = _load_json(QWEN_PATH)
    if err:
        reasons.append(err)
    else:
        for key in [
            "num_layers",
            "num_heads",
            "num_key_value_heads",
            "attention_shape",
            "past_key_values_shape",
            "key_shape",
            "value_shape",
            "hidden_size",
            "gqa_mqa_layout",
        ]:
            reason = _nonempty(qwen, key)
            if reason:
                reasons.append(reason)
        if qwen.get("num_layers") != qwen.get("config_num_layers"):
            reasons.append(
                f"num_layers != config_num_layers: {qwen.get('num_layers')} vs {qwen.get('config_num_layers')}"
            )

    h2o, err = _load_json(H2O_PATH)
    if err:
        reasons.append(err)
    else:
        records = h2o.get("records")
        if not records:
            reasons.append("h2o debug records are empty")
        else:
            if not any((r.get("num_evicted_tokens") or 0) > 0 for r in records):
                reasons.append("h2o debug did not observe any eviction")
            bad_budget = [r.get("step") for r in records if not r.get("budget_satisfied")]
            if bad_budget:
                reasons.append(f"h2o budget not satisfied at steps: {bad_budget}")
            for field in ["cache_seq_len", "key_shape", "value_shape", "attention_shape", "keep_indices"]:
                if records[0].get(field) in (None, "", [], {}):
                    reasons.append(f"h2o debug first record field is empty: {field}")

    if reasons:
        print("FAIL")
        for reason in reasons:
            print(f"- {reason}")
        return 1
    print("PASS")
    print(f"- {QWEN_PATH}: OK")
    print(f"- {H2O_PATH}: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
