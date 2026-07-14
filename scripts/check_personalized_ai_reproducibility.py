"""Check strict Personalized AI reproduction artifacts."""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple


def _exists(path: str) -> bool:
    return os.path.exists(path)


def _read(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fail_if_missing(reasons: List[str], path: str, label: str) -> None:
    if not _exists(path):
        reasons.append(f"missing {label}: {path}")


def check(root: str) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    split_path = os.path.join(root, "user_splits.json")
    _fail_if_missing(reasons, split_path, "user_splits.json")
    if _exists(split_path):
        split = _read(split_path)
        if set(split.get("target_users", [])) & set(split.get("sharer_users", [])):
            reasons.append("target_users overlap sharer_users")
        if set(split.get("target_users", [])) & set(split.get("anchor_users", [])):
            reasons.append("target_users overlap anchor_users")

    oppu_root = os.path.join(root, "oppu")
    for method in ("oppu_kv", "oppu_mlp"):
        meta = os.path.join(oppu_root, method, "oppu_meta.json")
        _fail_if_missing(reasons, meta, f"{method} meta")
        if _exists(meta):
            obj = _read(meta)
            if not obj.get("one_lora_per_target_user"):
                reasons.append(f"{method}: not marked one_lora_per_target_user")
            if not obj.get("strict_peft"):
                reasons.append(f"{method}: strict_peft not completed")
            lora_dir = obj.get("user_lora_dir", "")
            _fail_if_missing(reasons, lora_dir, f"{method} user_loras")
            if _exists(lora_dir):
                trained = [name for name in os.listdir(lora_dir) if _exists(os.path.join(lora_dir, name, "adapter_meta.json"))]
                missing = set(map(str, obj.get("target_users", []))) - set(trained)
                if missing:
                    reasons.append(f"{method}: missing trained LoRA adapters for target users {sorted(missing)[:5]}")

    per_root = os.path.join(root, "per_pcs")
    for name in ("sharers.json", "piece_pool_meta.json", "gate_training_meta.json", "piece_selection_debug.json"):
        _fail_if_missing(reasons, os.path.join(per_root, name), f"PER-PCS {name}")
    gate = os.path.join(per_root, "gate_training_meta.json")
    if _exists(gate) and not _read(gate).get("gate_training_present"):
        reasons.append("PER-PCS: post-hoc gate training not completed")
    pool = os.path.join(per_root, "piece_pool_meta.json")
    if _exists(pool) and int(_read(pool).get("num_pieces", 0) or 0) <= 0:
        reasons.append("PER-PCS: sharer PEFT piece pool is empty")
    assembly = os.path.join(per_root, "target_assembled_peft", "assembly_meta.json")
    _fail_if_missing(reasons, assembly, "PER-PCS target assembly meta")
    if _exists(assembly) and not _read(assembly).get("training_free_assembly"):
        reasons.append("PER-PCS: target assembly is not marked training-free")

    mta_root = os.path.join(root, "mta")
    for name in ("anchor_users.json", "merge_coefficients.json"):
        _fail_if_missing(reasons, os.path.join(mta_root, name), f"MTA {name}")
    bank = os.path.join(mta_root, "anchor_lora_bank")
    residual = os.path.join(mta_root, "residual_loras")
    _fail_if_missing(reasons, bank, "MTA Meta-LoRA bank")
    _fail_if_missing(reasons, residual, "MTA residual_loras")
    if _exists(bank) and not any(_exists(os.path.join(bank, name, "adapter_meta.json")) for name in os.listdir(bank)):
        reasons.append("MTA: no trained anchor LoRA adapters found")
    if _exists(residual) and not any(_exists(os.path.join(residual, name, "adapter_meta.json")) for name in os.listdir(residual)):
        reasons.append("MTA: no trained residual LoRA adapters found")
    coeff = os.path.join(mta_root, "merge_coefficients.json")
    if _exists(coeff):
        obj = _read(coeff)
        if not obj:
            reasons.append("MTA: merge coefficients are empty")
        for user, row in list(obj.items())[:5]:
            if row.get("merge_meta", {}).get("status") != "merged":
                reasons.append(f"MTA: target {user} weighted LoRA merge not completed")
                break

    proper_root = os.path.join(root, "proper")
    for name in ("stage1_population", "stage2_group", "stage3_user", "expert_weight_debug.json", "router_debug.json"):
        _fail_if_missing(reasons, os.path.join(proper_root, name), f"PROPER {name}")
    router = os.path.join(proper_root, "router_debug.json")
    if _exists(router):
        obj = _read(router)
        for key in ("text_router", "user_embedding_router", "lora_aware_router"):
            if not obj.get(key):
                reasons.append(f"PROPER: missing {key}")
        if not obj.get("router_checkpoint_present"):
            reasons.append("PROPER: strict LoRA-MoE/router checkpoint not present")

    return not reasons, reasons


def main():
    ap = argparse.ArgumentParser(description="Check Personalized AI reproducibility artifacts.")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    ok, reasons = check(args.output_dir)
    print("PASS" if ok else "FAIL")
    for reason in reasons:
        print(f"- {reason}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
