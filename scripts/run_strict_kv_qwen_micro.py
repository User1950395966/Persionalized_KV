"""Run original-SDPA calibration and real-Qwen strict-KV micro sanity."""
from __future__ import annotations

import argparse
import gc
import os
import sys
import traceback
from typing import Dict, List

import torch

from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.calibration import (
    compare_generation_results,
    generate_original_sdpa,
    validate_calibration_report_schema,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend, encode_chat_prompt
from src.kv.strict_backend.readiness import evaluate_readiness
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json
from src.utils.seed import set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run real-Qwen strict KV micro sanity.")
    parser.add_argument("--config", default="configs/kv_strict/strict_kv_qwen_micro.yaml")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args(argv)


def _dtype(name: str):
    normalized = str(name).lower()
    if normalized == "bfloat16":
        return torch.bfloat16
    if normalized in {"float16", "fp16"}:
        return torch.float16
    if normalized in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def _prompt_token_count(tokenizer, prompt: str) -> int:
    encoded = encode_chat_prompt(tokenizer, prompt, torch.device("cpu"))
    return int(encoded["input_ids"].shape[1])


def _build_fixed_prompt(tokenizer, spec: dict) -> tuple[str, int]:
    prompt = str(spec["seed_text"])
    filler = str(spec["filler"])
    target = int(spec["target_prompt_tokens"])
    previous = -1
    for _ in range(target * 2):
        count = _prompt_token_count(tokenizer, prompt)
        if count >= target:
            return prompt, count
        if count <= previous:
            raise RuntimeError(f"prompt builder stopped growing for {spec['name']}")
        previous = count
        prompt = f"{prompt} {filler}"
    raise RuntimeError(f"could not build fixed prompt target for {spec['name']}")


def _release_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _first_divergence(left: List[int], right: List[int]):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


def _candidate_comparison(full_result, candidate_result) -> dict:
    return {
        "generated_tokens_exact": full_result.generated_token_ids == candidate_result.generated_token_ids,
        "generated_token_exact_match_rate": sum(
            left == right for left, right in zip(full_result.generated_token_ids, candidate_result.generated_token_ids)
        ) / max(len(full_result.generated_token_ids), len(candidate_result.generated_token_ids), 1),
        "final_text_exact": full_result.decoded_text == candidate_result.decoded_text,
        "first_divergence_step": _first_divergence(
            full_result.generated_token_ids,
            candidate_result.generated_token_ids,
        ),
    }


def _validate_prompt_categories(prompt_rows: List[dict], kv_budget: int) -> None:
    by_category = {row["category"]: row for row in prompt_rows}
    if by_category["short"]["prompt_tokens"] >= kv_budget:
        raise RuntimeError("short prompt unexpectedly triggers compression")
    if by_category["boundary"]["prompt_tokens"] <= kv_budget:
        raise RuntimeError("boundary prompt does not cross the KV budget")
    if by_category["long"]["prompt_tokens"] <= kv_budget + 8:
        raise RuntimeError("long prompt is too short for multi-eviction sanity")


def _micro_checks(rows: List[dict], kv_budget: int) -> tuple[bool, List[str]]:
    failures = []
    for row in rows:
        category = row["category"]
        streaming = row["streamingllm"]["result"]["policy_checks"]
        h2o = row["h2o"]["result"]["policy_checks"]
        if category == "short":
            if not row["streamingllm"]["comparison_to_strict_full"]["generated_tokens_exact"]:
                failures.append("short StreamingLLM is not token-exact with strict full KV")
            if not row["h2o"]["comparison_to_strict_full"]["generated_tokens_exact"]:
                failures.append("short H2O is not token-exact with strict full KV")
        if not streaming.get("cache_length_within_budget"):
            failures.append(f"{row['name']} StreamingLLM exceeded KV budget")
        if streaming.get("sink_retention_rate") != 1.0:
            failures.append(f"{row['name']} StreamingLLM sink retention failed")
        if streaming.get("recent_retention_rate") != 1.0:
            failures.append(f"{row['name']} StreamingLLM recent retention failed")
        if not streaming.get("position_plan_valid"):
            failures.append(f"{row['name']} StreamingLLM position plan failed")
        if not h2o.get("cache_length_within_budget"):
            failures.append(f"{row['name']} H2O exceeded KV budget")
        for field in (
            "attention_score_nonempty",
            "attention_score_finite",
            "attention_score_nonzero",
            "attention_score_has_variance",
        ):
            if not h2o.get(field):
                failures.append(f"{row['name']} H2O failed {field}")
        if category != "short":
            for field in (
                "heavy_selection_not_zero_tie",
                "per_layer_selection_difference",
                "per_kv_head_selection_difference",
            ):
                if not h2o.get(field):
                    failures.append(f"{row['name']} H2O failed {field}")
    long_row = next(row for row in rows if row["category"] == "long")
    if long_row["streamingllm"]["result"]["cache_snapshot"]["eviction_step_count"] <= 1:
        failures.append("long StreamingLLM did not perform multiple evictions")
    if long_row["h2o"]["result"]["cache_snapshot"]["eviction_step_count"] <= 1:
        failures.append("long H2O did not perform multiple evictions")
    return not failures, failures


def _write_markdown(path: str, report: dict) -> None:
    lines = [
        "# Qwen Strict KV Micro Sanity",
        "",
        f"- Status: **{report['status']}**",
        f"- Readiness: **{report['readiness_state']}**",
        f"- Calibration passed: `{report['calibration_passed']}`",
        f"- Micro sanity passed: `{report['micro_sanity_passed']}`",
        f"- Formal strict names unlocked: `{report['formal_strict_names_unlocked']}`",
        "",
        "## Prompt Results",
        "",
        "| Prompt | Tokens | Calibration | Full Repeat | Streaming Exact | H2O Exact |",
        "|---|---:|---|---|---|---|",
    ]
    for row in report.get("prompts", []):
        lines.append(
            f"| {row['name']} | {row['prompt_tokens']} | {row['calibration']['calibration_level']} | "
            f"{row['strict_full_repeat']['calibration_level']} | "
            f"{row['streamingllm']['comparison_to_strict_full']['generated_tokens_exact']} | "
            f"{row['h2o']['comparison_to_strict_full']['generated_tokens_exact']} |"
        )
    lines.extend(["", "## Failures", ""])
    if report.get("failed_items"):
        lines.extend([f"- {item}" for item in report["failed_items"]])
    else:
        lines.append("- None")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "This is a model-level micro sanity, not a completed strict paper reproduction.",
        "READY_FOR_10SAMPLE_LAMP_SANITY permits preparation of a later 10-sample LaMP sanity only after review.",
        "The formal strict_streamingllm and strict_h2o registry names remain locked.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))
    run_id = args.run_id or timestamp_id()
    output_dir = args.output_dir or f"{cfg.get('output_root', 'outputs/strict_kv_qwen_micro')}_{run_id}"
    ensure_dir(output_dir)
    report_path = os.path.join(output_dir, "strict_kv_qwen_micro.json")
    markdown_path = os.path.join(output_dir, "strict_kv_qwen_micro.md")
    calibration_path = os.path.join(output_dir, "calibration_report.json")
    readiness_path = os.path.join(output_dir, "readiness.json")
    manifest_path = os.path.join(output_dir, "run_manifest.json")

    report: Dict[str, object] = {
        "status": "RUNNING",
        "readiness_state": "CANDIDATE_ONLY",
        "formal_strict_names_unlocked": False,
        "prompts": [],
        "failed_items": [],
    }
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_cfg = cfg["model"]
        tokenizer = AutoTokenizer.from_pretrained(
            model_cfg["path"], local_files_only=True, trust_remote_code=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["path"],
            torch_dtype=_dtype(model_cfg["dtype"]),
            device_map=model_cfg.get("device_map", "auto"),
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
        if str(model.config._attn_implementation).lower() != "sdpa":
            raise RuntimeError(f"Qwen micro expected SDPA, got {model.config._attn_implementation}")

        generation_cfg = cfg["generation"]
        strict_cfg = cfg["strict_backend"]
        calibration_cfg = cfg["calibration"]
        backend = StrictQwenGenerationBackend(
            model,
            tokenizer,
            max_new_tokens=int(generation_cfg["max_new_tokens"]),
            top_k=int(generation_cfg["top_k_logits"]),
        )

        prompt_rows = []
        for spec in cfg["prompt_specs"]:
            prompt, prompt_tokens = _build_fixed_prompt(tokenizer, spec)
            prompt_rows.append({
                "name": spec["name"],
                "category": spec["category"],
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
            })
        _validate_prompt_categories(prompt_rows, int(strict_cfg["kv_budget"]))

        calibration_reports = []
        result_rows = []
        for prompt_row in prompt_rows:
            prompt = prompt_row["prompt"]
            original = generate_original_sdpa(
                model,
                tokenizer,
                prompt,
                max_new_tokens=int(generation_cfg["max_new_tokens"]),
                top_k=int(generation_cfg["top_k_logits"]),
            )
            _release_cuda_cache()
            strict_full = backend.generate(
                prompt,
                FULL_KV_STRICT_BACKEND,
                kv_budget=int(strict_cfg["kv_budget"]),
            )
            _release_cuda_cache()
            strict_full_repeat = backend.generate(
                prompt,
                FULL_KV_STRICT_BACKEND,
                kv_budget=int(strict_cfg["kv_budget"]),
            )
            calibration = compare_generation_results(
                original,
                strict_full,
                atol=float(calibration_cfg["atol"]),
                rtol=float(calibration_cfg["rtol"]),
            )
            strict_repeat = compare_generation_results(
                strict_full,
                strict_full_repeat,
                atol=float(calibration_cfg["atol"]),
                rtol=float(calibration_cfg["rtol"]),
            )
            validate_calibration_report_schema(calibration)
            validate_calibration_report_schema(strict_repeat)
            calibration_reports.append({
                "name": prompt_row["name"],
                "original_vs_strict_full": calibration,
                "strict_full_repeat": strict_repeat,
            })
            _release_cuda_cache()

            streaming = backend.generate(
                prompt,
                STREAMINGLLM_STRICT_CANDIDATE,
                kv_budget=int(strict_cfg["kv_budget"]),
                sink_size=int(strict_cfg["sink_size"]),
            )
            _release_cuda_cache()
            h2o = backend.generate(
                prompt,
                H2O_STRICT_CANDIDATE,
                kv_budget=int(strict_cfg["kv_budget"]),
                heavy_budget=int(strict_cfg["heavy_budget"]),
                recent_budget=int(strict_cfg["recent_budget"]),
            )
            _release_cuda_cache()
            result_rows.append({
                **prompt_row,
                "calibration": calibration,
                "strict_full_repeat": strict_repeat,
                "full_kv_strict_backend": strict_full.to_report_dict(),
                "streamingllm": {
                    "comparison_to_strict_full": _candidate_comparison(strict_full, streaming),
                    "result": streaming.to_report_dict(),
                },
                "h2o": {
                    "comparison_to_strict_full": _candidate_comparison(strict_full, h2o),
                    "result": h2o.to_report_dict(),
                },
            })

        accepted_levels = set(calibration_cfg["accepted_levels"])
        calibration_failures = []
        for row in result_rows:
            if row["calibration"]["calibration_level"] not in accepted_levels:
                calibration_failures.append(
                    f"{row['name']} original-vs-strict calibration={row['calibration']['calibration_level']}"
                )
            if row["strict_full_repeat"]["calibration_level"] != "LOGIT_ALLCLOSE":
                calibration_failures.append(
                    f"{row['name']} strict backend repeat={row['strict_full_repeat']['calibration_level']}"
                )
        calibration_passed = not calibration_failures
        micro_passed, micro_failures = _micro_checks(result_rows, int(strict_cfg["kv_budget"]))
        readiness = evaluate_readiness(
            model_integrated=True,
            calibration_passed=calibration_passed,
            micro_sanity_passed=micro_passed,
        )
        failures = calibration_failures + micro_failures
        report.update({
            "status": "PASS" if calibration_passed and micro_passed else "FAIL",
            "readiness_state": readiness.value,
            "calibration_passed": calibration_passed,
            "micro_sanity_passed": micro_passed,
            "formal_strict_names_unlocked": False,
            "failed_items": failures,
            "prompts": result_rows,
            "model": {
                "path": model_cfg["path"],
                "class": f"{model.__class__.__module__}.{model.__class__.__name__}",
                "transformers_attention_backend": str(model.config._attn_implementation),
                "num_hidden_layers": int(model.config.num_hidden_layers),
                "num_attention_heads": int(model.config.num_attention_heads),
                "num_key_value_heads": int(model.config.num_key_value_heads),
                "query_heads_per_kv_head": int(model.config.num_attention_heads // model.config.num_key_value_heads),
            },
            "strict_backend_config": strict_cfg,
            "notes": [
                "full_kv_strict_backend is a calibration reference and does not replace frozen v2 SDPA full KV.",
                "H2O scores are mean-aggregated softmax probabilities within each GQA query-head group.",
                "Prompt processing is tokenwise and does not materialize square prefill attention matrices.",
                "Passing this micro sanity cannot set STRICT_REPRODUCTION_READY.",
            ],
        })
        write_json(calibration_path, {
            "status": "PASS" if calibration_passed else "FAIL",
            "accepted_levels": sorted(accepted_levels),
            "reports": calibration_reports,
            "failed_items": calibration_failures,
        })
        write_json(readiness_path, {
            "state": readiness.value,
            "model_integrated": True,
            "calibration_passed": calibration_passed,
            "micro_sanity_passed": micro_passed,
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        })
    except Exception as exc:
        report.update({
            "status": "FAIL",
            "readiness_state": "MICRO_SANITY_FAILED",
            "calibration_passed": False,
            "micro_sanity_passed": False,
            "formal_strict_names_unlocked": False,
            "failed_items": [f"{type(exc).__name__}: {exc}"],
            "traceback": traceback.format_exc(),
        })

    if not os.path.exists(calibration_path):
        write_json(calibration_path, {"status": "FAIL", "failed_items": report.get("failed_items", [])})
    if not os.path.exists(readiness_path):
        write_json(readiness_path, {
            "state": report["readiness_state"],
            "model_integrated": False,
            "calibration_passed": False,
            "micro_sanity_passed": False,
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        })
    write_json(report_path, report)
    _write_markdown(markdown_path, report)
    write_json(manifest_path, {
        "run_name": cfg.get("run_name"),
        "run_id": run_id,
        "status": report["status"],
        "readiness_state": report["readiness_state"],
        "config": os.path.abspath(args.config),
        "output_dir": os.path.abspath(output_dir),
        "outputs": {
            "micro_report": os.path.abspath(report_path),
            "micro_markdown": os.path.abspath(markdown_path),
            "calibration_report": os.path.abspath(calibration_path),
            "readiness": os.path.abspath(readiness_path),
        },
        "lamp_experiment_executed": False,
        "formal_strict_names_unlocked": False,
    })
    print(f"status={report['status']}")
    print(f"readiness_state={report['readiness_state']}")
    print(f"output_dir={os.path.abspath(output_dir)}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
