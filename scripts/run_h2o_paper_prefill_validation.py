"""Validate paper-style H2O prompt accumulation and initial selection on Qwen."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time
import traceback

import torch
import yaml

from scripts.analyze_strict_kv_invalid_outputs import tree_fingerprint
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    QwenStrictKVCache,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.kv.strict_backend.h2o_prefill_collector import chunked_prefill_attention_scores
from src.kv.strict_backend.h2o_prefill_reference import explicit_prefill_attention_scores
from src.kv.strict_backend.h2o_prefill_validation import PaperPrefillValidationCapture
from src.kv.strict_backend.qwen_attention_adapter import InstalledQwenStrictAdapters
from src.kv.strict_backend.sidechannel_validation import score_metrics
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.seed import set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Validate paper-style H2O prefill on real Qwen tensors.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args(argv)


def _dtype(name: str):
    value = str(name or "bfloat16").lower()
    if value == "bfloat16":
        return torch.bfloat16
    if value in {"float16", "fp16"}:
        return torch.float16
    if value in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=False), encoding="utf-8")


def _write_markdown(path: Path, report: dict) -> None:
    aggregate = report.get("aggregate") or {}
    lines = [
        "# H2O Paper-Style Prefill Validation",
        "",
        f"- Status: **{report.get('status')}**",
        f"- Readiness: `{report.get('readiness')}`",
        f"- Prefill mode: `{report.get('prefill_mode')}`",
        f"- Prompt cases: `{len(report.get('cases') or [])}`",
        f"- Max absolute score error: `{aggregate.get('max_abs_score_error')}`",
        f"- Mean absolute score error: `{aggregate.get('mean_abs_score_error')}`",
        f"- Max reference score magnitude: `{aggregate.get('max_reference_abs')}`",
        f"- Max elementwise tolerance ratio: `{aggregate.get('max_tolerance_ratio')}`",
        f"- Minimum Pearson: `{aggregate.get('min_pearson')}`",
        f"- Minimum Spearman: `{aggregate.get('min_spearman')}`",
        f"- Minimum top-k overlap: `{aggregate.get('min_topk_overlap')}`",
        f"- Initial keep exact: `{aggregate.get('initial_keep_exact')}`",
        f"- Chunk-size invariant: `{aggregate.get('chunk_size_invariant')}`",
        f"- Decode score regression exact: `{aggregate.get('decode_score_allclose')}`",
        f"- Decode eviction indices exact: `{aggregate.get('decode_eviction_indices_exact')}`",
        f"- No-compression token exact: `{aggregate.get('no_compression_token_exact')}`",
        f"- Frozen Stage C unchanged: `{aggregate.get('stage_c_unchanged')}`",
        "",
        "## Boundary",
        "",
        "This is model-internal correctness validation, not a LaMP performance experiment.",
        "Formal `strict_h2o` remains locked and `STRICT_REPRODUCTION_READY=false`.",
        "",
        "## Failures",
        "",
    ]
    failures = report.get("failures") or []
    lines.extend(f"- {failure}" for failure in failures) if failures else lines.append("- None")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _synthetic_input_ids(model, length: int, device: torch.device) -> torch.Tensor:
    length = int(length)
    if length < 1:
        raise ValueError("validation prompt length must be positive")
    vocab_size = int(model.config.vocab_size)
    first_token = min(3, vocab_size - 1)
    token_span = max(1, vocab_size - first_token)
    base = torch.arange(length, dtype=torch.long, device=device)
    return ((base * 7919 + 101) % token_span + first_token).unsqueeze(0)


def _peak_memory() -> tuple[float | None, float | None]:
    if not torch.cuda.is_available():
        return None, None
    return (
        torch.cuda.max_memory_allocated() / (1024 * 1024),
        torch.cuda.max_memory_reserved() / (1024 * 1024),
    )


def _mask_validation(capture: PaperPrefillValidationCapture, chunk_size: int) -> dict:
    layer = 0
    query = torch.cat(capture.query_rows[layer], dim=2).to(capture.compute_device)
    key = capture.final_keys[layer].to(capture.compute_device)
    sequence = int(query.shape[2])
    valid_length = max(1, sequence - 3)
    padding_mask = torch.zeros(1, sequence, dtype=torch.long, device=query.device)
    padding_mask[:, :valid_length] = 1
    reference = explicit_prefill_attention_scores(
        query,
        key,
        scaling=capture.scaling[layer],
        attention_mask=padding_mask,
    )
    candidate = chunked_prefill_attention_scores(
        query,
        key,
        scaling=capture.scaling[layer],
        attention_mask=padding_mask,
        query_chunk_size=int(chunk_size),
    )
    metrics = score_metrics(candidate, reference)
    return {
        "runtime_padding_supported": False,
        "runtime_padding_note": "strict Qwen backend is batch-one/no-padding; mask math is tensor-validated",
        "valid_prompt_tokens": valid_length,
        "padding_tokens": sequence - valid_length,
        "padded_key_scores_zero": bool(torch.all(reference[..., valid_length:] == 0).item()),
        "max_abs_score_error": metrics["max_abs_score_error"],
        "mean_abs_score_error": metrics["mean_abs_score_error"],
        "pearson": metrics["pearson"],
        "spearman": metrics["spearman"],
    }


def _run_case(model, case: dict, strict_cfg: dict, validation: dict) -> tuple[dict, PaperPrefillValidationCapture]:
    case_name = str(case["name"])
    prompt_length = int(case["prompt_tokens"])
    device = next(model.parameters()).device
    input_ids = _synthetic_input_ids(model, prompt_length, device)
    capture = PaperPrefillValidationCapture(
        prompt_length=prompt_length,
        num_layers=int(model.config.num_hidden_layers),
        num_query_heads=int(model.config.num_attention_heads),
        num_kv_heads=int(model.config.num_key_value_heads),
        heavy_budget=int(strict_cfg["heavy_budget"]),
        recent_budget=int(strict_cfg["recent_budget"]),
    )
    cache = QwenStrictKVCache(
        model.config,
        H2O_STRICT_CANDIDATE,
        kv_budget=int(strict_cfg["kv_budget"]),
        heavy_budget=int(strict_cfg["heavy_budget"]),
        recent_budget=int(strict_cfg["recent_budget"]),
        h2o_attention_capture=capture,
        h2o_prefill_mode=PAPER_STYLE_FULL_PROMPT,
        prompt_length=prompt_length,
        record_retained_positions=True,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    generated = []
    logits = None
    with InstalledQwenStrictAdapters(model), torch.no_grad():
        for logical_position, token_id in enumerate(input_ids[0].tolist()):
            rope_position = cache.begin_step(logical_position)
            token = torch.tensor([[token_id]], dtype=torch.long, device=device)
            position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=device)
            output = model(
                input_ids=token,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = output.logits[:, -1, :]

        prefill = capture.finalize_prefill(
            cache,
            case_name=case_name,
            chunk_sizes=validation["query_chunk_sizes"],
            atol=float(validation["score_atol"]),
            rtol=float(validation["score_rtol"]),
        )
        for _ in range(int(validation["decode_steps"])):
            token_id = int(torch.argmax(logits, dim=-1).item())
            generated.append(token_id)
            logical_position = cache.tokens_seen
            rope_position = cache.begin_step(logical_position)
            token = torch.tensor([[token_id]], dtype=torch.long, device=device)
            position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=device)
            output = model(
                input_ids=token,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = output.logits[:, -1, :]
            capture.finalize_decode_step(cache, case_name=case_name)
    cache.validate()
    allocated, reserved = _peak_memory()
    snapshot = cache.snapshot()
    case_report = {
        **prefill,
        "generated_token_ids": generated,
        "decode": capture.decode_report(),
        "cache_shape": snapshot["layer_shapes"],
        "score_shape": prefill["candidate_score_shape"],
        "initial_selection_count": snapshot["h2o_prefill"]["initial_selection_count"],
        "initial_pruning_count": snapshot["h2o_prefill"]["initial_pruning_count"],
        "decode_eviction_count": sum(
            1 for event in snapshot["h2o_retention_events"]
            if event.get("phase") == "decode_recurrent_selection"
        ),
        "eviction_count": snapshot["eviction_count"],
        "peak_cache_length_during_prefill": snapshot["h2o_prefill"]["prefill_peak_cache_length"],
        "peak_cuda_allocated_mb": allocated,
        "peak_cuda_reserved_mb": reserved,
        "runtime_seconds": time.time() - started,
        "fallback_used": snapshot["h2o_prefill"]["fallback_used"],
        "finite_scores": all(
            torch.isfinite(scores).all().item() for scores in capture.candidate_prefill if scores is not None
        ),
    }
    return case_report, capture


def _no_compression_identity(model, tokenizer, validation: dict) -> dict:
    backend = StrictQwenGenerationBackend(
        model,
        tokenizer,
        max_new_tokens=int(validation["no_compression_decode_steps"]),
        stop_on_eos=False,
    )
    prompt = "Validate paper style H2O no compression identity with Qwen."
    budget = int(validation["no_compression_budget"])
    full = backend.generate(prompt, FULL_KV_STRICT_BACKEND, kv_budget=budget)
    h2o = backend.generate(
        prompt,
        H2O_STRICT_CANDIDATE,
        kv_budget=budget,
        heavy_budget=budget // 2,
        recent_budget=budget // 2,
        h2o_prefill_mode=PAPER_STYLE_FULL_PROMPT,
    )
    token_exact = full.generated_token_ids == h2o.generated_token_ids
    logit_exact = all(torch.equal(left, right) for left, right in zip(full.step_logits, h2o.step_logits))
    no_eviction = int(h2o.cache_snapshot["eviction_count"]) == 0
    if not token_exact or not logit_exact or not no_eviction:
        raise RuntimeError("no-compression H2O diverged from strict full")
    return {
        "prompt_tokens": len(full.prompt_token_ids),
        "generated_tokens": len(full.generated_token_ids),
        "kv_budget": budget,
        "token_exact": token_exact,
        "logit_exact": logit_exact,
        "no_eviction": no_eviction,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or timestamp_id()
    output_root = str(cfg.get("output_root", "outputs/h2o_paper_prefill_validation"))
    output_dir = Path(args.output_dir or f"{output_root}_{run_id}").resolve()
    ensure_dir(str(output_dir))
    resolved = dict(cfg)
    resolved["run_id"] = run_id
    resolved["output_dir"] = str(output_dir)
    _write_yaml(output_dir / "config_resolved.yaml", resolved)

    report = {
        "status": "PREFILL_VALIDATION_FAILED",
        "readiness": "H2O_PREFILL_VALIDATION_FAILED",
        "prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "failures": [],
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    }
    failures = []
    stage_c_root = Path(str(cfg["frozen_sources"]["stage_c_root"])).resolve()
    expected_stage_c_hash = str(cfg["frozen_sources"]["stage_c_tree_sha256"])
    frozen_files = [Path(path).resolve() for path in cfg["frozen_sources"]["files"]]
    stage_c_before = tree_fingerprint(stage_c_root)
    frozen_before = {str(path): _sha256(path) for path in frozen_files}
    score_rows = []
    selection_rows = []
    chunk_rows = []
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(int(cfg.get("seed", 42)))
        model_cfg = dict(cfg["model"])
        strict_cfg = dict(cfg["strict_backend"])
        validation = dict(cfg["validation"])
        if str(strict_cfg.get("prefill_mode")) != PAPER_STYLE_FULL_PROMPT:
            raise RuntimeError("formal H2O validation requires prefill_mode=paper_style_full_prompt")
        tokenizer = AutoTokenizer.from_pretrained(
            model_cfg["path"], local_files_only=True, trust_remote_code=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["path"],
            dtype=_dtype(model_cfg.get("dtype", "bfloat16")),
            device_map=model_cfg.get("device_map", "auto"),
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
        if str(getattr(model.config, "_attn_implementation", "")).lower() != "sdpa":
            raise RuntimeError("paper-style validation requires the SDPA model backend")
        expected_groups = int(model.config.num_attention_heads // model.config.num_key_value_heads)
        if int(model.config.num_attention_heads) % int(model.config.num_key_value_heads):
            raise RuntimeError("Qwen GQA query-head mapping is not divisible")

        cases = []
        mask_validation = None
        decode_rows = []
        decode_selection_rows = []
        for case in validation["prompt_cases"]:
            case_report, capture = _run_case(model, dict(case), strict_cfg, validation)
            cases.append(case_report)
            score_rows.extend(case_report.pop("score_rows"))
            chunk_rows.extend(case_report.pop("chunk_rows"))
            selection_rows.extend(case_report.pop("selection_rows"))
            decode_rows.extend(case_report["decode"].pop("score_rows"))
            decode_selection_rows.extend(case_report["decode"].pop("selection_rows"))
            if mask_validation is None:
                mask_validation = _mask_validation(capture, int(validation["mask_query_chunk_size"]))

        no_compression = _no_compression_identity(model, tokenizer, validation)
        stage_c_after = tree_fingerprint(stage_c_root)
        frozen_after = {str(path): _sha256(path) for path in frozen_files}
        source_integrity = {
            "stage_c_root": str(stage_c_root),
            "expected_tree_sha256": expected_stage_c_hash,
            "before_tree_sha256": stage_c_before["tree_sha256"],
            "after_tree_sha256": stage_c_after["tree_sha256"],
            "file_count": stage_c_after["file_count"],
            "stage_c_unchanged": (
                stage_c_before["tree_sha256"] == stage_c_after["tree_sha256"] == expected_stage_c_hash
            ),
            "frozen_file_hashes_before": frozen_before,
            "frozen_file_hashes_after": frozen_after,
            "frozen_files_unchanged": frozen_before == frozen_after,
        }
        decode_max_error = max(row["max_abs_score_error"] for row in decode_rows)
        decode_mean_error = sum(row["mean_abs_score_error"] for row in decode_rows) / len(decode_rows)
        aggregate = {
            "max_abs_score_error": max(case["max_abs_score_error"] for case in cases),
            "mean_abs_score_error": sum(case["mean_abs_score_error"] for case in cases) / len(cases),
            "max_reference_abs": max(case["max_reference_abs"] for case in cases),
            "max_tolerance_ratio": max(case["max_tolerance_ratio"] for case in cases),
            "min_pearson": min(case["min_pearson"] for case in cases),
            "min_spearman": min(case["min_spearman"] for case in cases),
            "min_topk_overlap": min(case["min_topk_overlap"] for case in cases),
            "prefill_score_allclose": all(case["score_allclose"] for case in cases),
            "prefill_rank_equivalent": all(case["topk_exact"] for case in cases),
            "initial_keep_exact": all(case["initial_selection_exact"] for case in cases),
            "chunk_size_invariant": all(case["chunk_size_invariant"] for case in cases),
            "initial_selection_once": all(case["initial_selection_count"] == 1 for case in cases),
            "no_nan_inf": all(case["finite_scores"] for case in cases),
            "no_fallback": all(not case["fallback_used"] for case in cases),
            "decode_max_abs_score_error": decode_max_error,
            "decode_mean_abs_score_error": decode_mean_error,
            "decode_score_allclose": decode_max_error <= float(validation["decode_atol"]),
            "decode_eviction_indices_exact": all(row["exact_match"] for row in decode_selection_rows),
            "no_compression_token_exact": no_compression["token_exact"],
            "no_compression_logit_exact": no_compression["logit_exact"],
            "stage_c_unchanged": source_integrity["stage_c_unchanged"],
            "frozen_files_unchanged": source_integrity["frozen_files_unchanged"],
            "gqa_query_heads_per_kv_head": expected_groups,
            "gqa_aggregation": "mean_softmax_probabilities_within_each_query_head_group",
        }
        required = [
            "prefill_score_allclose",
            "prefill_rank_equivalent",
            "initial_keep_exact",
            "chunk_size_invariant",
            "initial_selection_once",
            "no_nan_inf",
            "no_fallback",
            "decode_score_allclose",
            "decode_eviction_indices_exact",
            "no_compression_token_exact",
            "no_compression_logit_exact",
            "stage_c_unchanged",
            "frozen_files_unchanged",
        ]
        failures.extend(name for name in required if not aggregate[name])
        if not mask_validation["padded_key_scores_zero"]:
            failures.append("padding mask did not zero padded key scores")
        if mask_validation["max_abs_score_error"] > float(validation["score_atol"]):
            failures.append("chunked padding-mask score differs from explicit reference")

        report.update({
            "status": "H2O_PREFILL_VALIDATED" if not failures else "PREFILL_VALIDATION_FAILED",
            "readiness": "H2O_PREFILL_VALIDATED" if not failures else "H2O_PREFILL_VALIDATION_FAILED",
            "substatuses": {
                "prefill_score": "PREFILL_SCORE_ALLCLOSE" if aggregate["prefill_score_allclose"] else "PREFILL_VALIDATION_FAILED",
                "prefill_rank": "PREFILL_RANK_EQUIVALENT" if aggregate["prefill_rank_equivalent"] else "PREFILL_VALIDATION_FAILED",
                "initial_selection": "INITIAL_SELECTION_EXACT" if aggregate["initial_keep_exact"] else "PREFILL_VALIDATION_FAILED",
            },
            "run_id": run_id,
            "output_dir": str(output_dir),
            "cases": cases,
            "aggregate": aggregate,
            "mask_validation": mask_validation,
            "no_compression_identity": no_compression,
            "decode_regression": {
                "max_abs_score_error": decode_max_error,
                "mean_abs_score_error": decode_mean_error,
                "eviction_indices_exact_match": aggregate["decode_eviction_indices_exact"],
                "rows": decode_rows,
                "selection_rows": decode_selection_rows,
            },
            "source_integrity": source_integrity,
            "model": {
                "path": model_cfg["path"],
                "attention_backend": "sdpa",
                "num_layers": int(model.config.num_hidden_layers),
                "num_attention_heads": int(model.config.num_attention_heads),
                "num_key_value_heads": int(model.config.num_key_value_heads),
                "query_heads_per_kv_head": expected_groups,
            },
            "strict_config": strict_cfg,
            "targeted_revalidation_allowed": not failures,
            "targeted_revalidation_submitted": False,
            "failures": failures,
        })
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        report.update({
            "status": "PREFILL_VALIDATION_FAILED",
            "readiness": "H2O_PREFILL_VALIDATION_FAILED",
            "failures": failures,
            "traceback": traceback.format_exc(),
            "targeted_revalidation_allowed": False,
            "targeted_revalidation_submitted": False,
        })

    write_json(output_dir / "paper_prefill_validation.json", report)
    _write_markdown(output_dir / "paper_prefill_validation.md", report)
    write_csv(
        output_dir / "score_comparison.csv",
        score_rows + chunk_rows,
        [
            "case", "implementation", "query_chunk_size", "layer", "kv_head",
            "max_abs_score_error", "mean_abs_score_error", "relative_error",
            "max_reference_abs", "max_tolerance_ratio", "score_allclose", "pearson", "spearman",
            "topk_overlap", "topk_exact", "candidate_topk", "reference_topk",
        ],
    )
    write_jsonl(output_dir / "selection_comparison.jsonl", selection_rows)
    write_json(output_dir / "chunk_invariance.json", {
        "rows": chunk_rows,
        "selection_invariance": [
            row
            for case in report.get("cases") or []
            for row in case.get("chunk_selection") or []
        ],
        "status": report.get("substatuses", {}).get("prefill_score", "PREFILL_VALIDATION_FAILED"),
    })
    write_json(output_dir / "decode_regression.json", report.get("decode_regression") or {})
    write_json(output_dir / "readiness.json", {
        "state": report["readiness"],
        "status": "PASS" if report["status"] == "H2O_PREFILL_VALIDATED" else "FAIL",
        "targeted_revalidation_allowed": bool(report.get("targeted_revalidation_allowed")),
        "maximum_allowed_state": "H2O_PREFILL_VALIDATED",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "pending": (
            ["12-context targeted revalidation"]
            if report["status"] == "H2O_PREFILL_VALIDATED"
            else ["resolve prefill validation failures"]
        ),
    })
    write_jsonl(output_dir / "failures.jsonl", [{"failure": failure} for failure in report["failures"]])
    slurm_dir = output_dir / "slurm"
    ensure_dir(str(slurm_dir))
    write_json(slurm_dir / "slurm_context.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "job_name": os.environ.get("SLURM_JOB_NAME"),
        "submit_dir": os.environ.get("SLURM_SUBMIT_DIR"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    write_json(output_dir / "run_manifest.json", {
        "status": report["status"],
        "readiness": report["readiness"],
        "run_id": run_id,
        "config_path": str(Path(args.config).resolve()),
        "output_dir": str(output_dir),
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    })
    print(f"status={report['status']} readiness={report['readiness']} output_dir={output_dir}")
    return 0 if report["status"] == "H2O_PREFILL_VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
