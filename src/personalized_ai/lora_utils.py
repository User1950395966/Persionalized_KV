"""LoRA/PEFT helpers for strict Personalized AI baselines."""
from __future__ import annotations

import os
import time
from typing import Dict, Iterable, List, Mapping, Optional

from src.data.lamp_loader import build_prompt
from src.evaluation.metrics import parse_prediction
from src.utils.io import ensure_dir, write_json, write_jsonl


KV_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_TARGET_MODULES = ["gate_proj", "up_proj", "down_proj"]


def peft_available() -> bool:
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def target_modules_for_placement(placement: str) -> List[str]:
    placement = str(placement or "kv").lower()
    if placement == "kv":
        return list(KV_TARGET_MODULES)
    if placement == "mlp":
        return list(MLP_TARGET_MODULES)
    raise ValueError(f"Unsupported LoRA placement: {placement}. Expected kv or mlp.")


def lora_config_from(cfg: Mapping, placement: str):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=int(cfg.get("lora_rank", cfg.get("rank", 8))),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules_for_placement(placement),
    )


def load_causal_lm_and_tokenizer(model_cfg: Mapping):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = model_cfg.get("path") or model_cfg.get("model_path")
    if not path:
        raise ValueError("model.path is required")
    dtype_name = str(model_cfg.get("dtype", "bfloat16")).lower()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16 if dtype_name in {"float16", "fp16"} else torch.float32
    device = model_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device_map = model_cfg.get("device_map")
    if device_map is None and device == "cuda":
        device_map = "auto"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {
        "torch_dtype": dtype,
        "device_map": device_map,
        "local_files_only": True,
        "trust_remote_code": True,
    }
    attn_impl = model_cfg.get("attn_implementation", "eager")
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if device_map is None:
        model.to(device)
    return model, tokenizer


def train_user_lora(
    model_cfg: Mapping,
    train_rows: List[dict],
    out_dir: str,
    lora_cfg: Mapping,
    *,
    placement: str = "kv",
    max_seq_length: int = 768,
) -> dict:
    """Train one causal-LM LoRA adapter and save it.

    This is the strict PEFT path used by OPPU and the PEFT-producing stages of
    PER-PCS/MTA/PROPER. It intentionally raises if PEFT or torch is unavailable.
    """
    if not peft_available():
        raise RuntimeError("strict_peft requested but peft/torch/transformers are not available in this environment.")
    import torch
    from peft import get_peft_model
    from torch.utils.data import DataLoader, Dataset

    ensure_dir(out_dir)
    model, tokenizer = load_causal_lm_and_tokenizer(model_cfg)
    model.train()
    model = get_peft_model(model, lora_config_from(lora_cfg, placement))
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    class Rows(Dataset):
        def __len__(self):
            return len(train_rows)

        def __getitem__(self, idx):
            row = train_rows[idx]
            prompt = str(row.get("prompt", ""))
            target = str(row.get("target", ""))
            text = prompt + target + (tokenizer.eos_token or "")
            enc = tokenizer(text, truncation=True, max_length=max_seq_length, return_tensors="pt")
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = input_ids.clone()
            prefix = tokenizer(prompt, truncation=True, max_length=max_seq_length, return_tensors="pt")["input_ids"][0]
            labels[: min(prefix.shape[-1], labels.shape[-1])] = -100
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    def collate(batch):
        pad_id = tokenizer.pad_token_id
        max_len = max(x["input_ids"].shape[-1] for x in batch)
        out = {}
        for key in ("input_ids", "attention_mask", "labels"):
            vals = []
            for item in batch:
                v = item[key]
                pad_val = -100 if key == "labels" else (0 if key == "attention_mask" else pad_id)
                if v.shape[-1] < max_len:
                    v = torch.cat([v, torch.full((max_len - v.shape[-1],), pad_val, dtype=v.dtype)])
                vals.append(v)
            out[key] = torch.stack(vals, dim=0)
        return out

    batch_size = int(lora_cfg.get("batch_size", 1))
    loader = DataLoader(Rows(), batch_size=batch_size, shuffle=True, collate_fn=collate)
    lr = float(lora_cfg.get("lr", 2e-4))
    epochs = int(lora_cfg.get("epochs", 1))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    device = next(model.parameters()).device
    logs = []
    t0 = time.time()
    for epoch in range(epochs):
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            logs.append({"epoch": epoch + 1, "step": step, "loss": float(loss.detach().cpu())})
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    write_jsonl(os.path.join(out_dir, "train_log.jsonl"), logs)
    meta = {
        "strict_peft": True,
        "placement": placement,
        "target_modules": target_modules_for_placement(placement),
        "num_train_rows": len(train_rows),
        "train_seconds": round(time.time() - t0, 4),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "output_dir": out_dir,
    }
    write_json(os.path.join(out_dir, "adapter_meta.json"), meta)
    try:
        import gc

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return meta


def write_unavailable(out_dir: str, reason: str, meta: Optional[Mapping] = None) -> dict:
    ensure_dir(out_dir)
    row = {"strict_peft": False, "status": "unavailable", "reason": reason}
    if meta:
        row.update(dict(meta))
    write_json(os.path.join(out_dir, "strict_peft_unavailable.json"), row)
    return row


def adapter_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return round(total / (1024 * 1024), 4)


def linear_merge_lora_state_dicts(adapter_paths: Iterable[str], weights: Iterable[float], out_dir: str) -> dict:
    """Weight-average adapter tensors.

    This implements the parameter-level merge used by MTA. It assumes adapters
    share identical PEFT structure. Non-tensor files are copied from the first
    adapter by PEFT in a later load step, so this function only writes debug
    metadata unless safetensors/torch state files are present.
    """
    ensure_dir(out_dir)
    paths = list(adapter_paths)
    weights = [float(w) for w in weights]
    meta = {"adapter_paths": paths, "weights": weights, "status": "metadata_only"}
    try:
        import shutil
        import torch

        if not paths:
            raise RuntimeError("No adapter paths provided.")
        src_state = None
        state_name = None
        for name in ("adapter_model.bin", "pytorch_model.bin"):
            p = os.path.join(paths[0], name)
            if os.path.exists(p):
                src_state = torch.load(p, map_location="cpu")
                state_name = name
                break
        if src_state is None:
            meta["reason"] = "No torch adapter state file found; safetensors merge is not implemented here."
        else:
            merged = {k: torch.zeros_like(v) for k, v in src_state.items() if torch.is_tensor(v)}
            for path, weight in zip(paths, weights):
                state = torch.load(os.path.join(path, state_name), map_location="cpu")
                for key, value in state.items():
                    if torch.is_tensor(value):
                        merged[key] += value * weight
            torch.save(merged, os.path.join(out_dir, state_name))
            for name in ("adapter_config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json"):
                src = os.path.join(paths[0], name)
                if os.path.exists(src):
                    shutil.copyfile(src, os.path.join(out_dir, name))
            meta["status"] = "merged"
            meta["state_file"] = state_name
    except Exception as exc:
        meta["status"] = "failed"
        meta["reason"] = str(exc)
    write_json(os.path.join(out_dir, "merge_meta.json"), meta)
    return meta




def generate_with_user_adapters(
    model_cfg: Mapping,
    adapter_by_user: Mapping[str, str],
    samples: List[dict],
    task: str,
    task_kind: str,
    out_dir: str,
    *,
    max_profile_tokens: int = 2048,
) -> List[dict]:
    """Run strict PEFT inference by loading the matching user adapter."""
    if not peft_available():
        raise RuntimeError("PEFT is unavailable; cannot run strict adapter inference.")
    import torch
    from peft import PeftModel

    ensure_dir(out_dir)
    by_user: Dict[str, List[dict]] = {}
    for sample in samples:
        uid = str(sample.get("personalized_user_id") or sample.get("user_id"))
        if uid in adapter_by_user:
            by_user.setdefault(uid, []).append(sample)

    records: List[dict] = []
    for user, user_samples in by_user.items():
        base_model, tokenizer = load_causal_lm_and_tokenizer(model_cfg)
        model = PeftModel.from_pretrained(base_model, adapter_by_user[user], is_trainable=False)
        model.eval()
        device = next(model.parameters()).device
        max_new_tokens = int(model_cfg.get("max_new_tokens", 16))
        with torch.no_grad():
            for sample in user_samples:
                prompt = build_prompt(sample, task, max_profile_tokens=max_profile_tokens, selector="full_profile")
                try:
                    text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    text = prompt
                enc = tokenizer(text, return_tensors="pt", truncation=False).to(device)
                gen_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": bool(model_cfg.get("do_sample", False)),
                    "top_p": float(model_cfg.get("top_p", 1.0)),
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                if gen_kwargs["do_sample"]:
                    gen_kwargs["temperature"] = float(model_cfg.get("temperature", 0.0))
                out = model.generate(**enc, **gen_kwargs)
                gen = out[0, enc["input_ids"].shape[-1]:]
                pred = tokenizer.decode(gen, skip_special_tokens=True).strip()
                records.append({
                    "id": sample.get("id"),
                    "user_id": user,
                    "method": "strict_user_adapter",
                    "adapter_dir": adapter_by_user[user],
                    "prediction": pred,
                    "parsed_prediction": parse_prediction(pred, task) if task_kind == "classification" else pred,
                    "target": sample.get("target", ""),
                })
        try:
            import gc

            del model
            del base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    write_jsonl(os.path.join(out_dir, "predictions.jsonl"), records)
    return records
