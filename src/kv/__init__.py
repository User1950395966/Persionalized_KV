from src.kv.full_kv import FullKVPolicy
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.h2o import H2OPolicy
from src.kv.strict_h2o import H2OStrictCandidate
from src.kv.strict_streamingllm import StreamingLLMStrictCandidate
from src.kv.streamingllm import StreamingLLMPolicy
from src.kv.window_kv import WindowKVPolicy


KV_POLICY_METADATA = {
    "full_kv": {
        "status": "reference",
        "paper_claim": "full KV cache",
    },
    "streamingllm_approx": {
        "status": "approximate",
        "paper_claim": "not strict StreamingLLM",
    },
    "h2o_shared": {
        "status": "approximate",
        "paper_claim": "not strict H2O",
    },
    "streamingllm_strict_candidate": {
        "status": "candidate",
        "paper_claim": "not paper-final strict StreamingLLM",
    },
    "h2o_strict_candidate": {
        "status": "candidate",
        "paper_claim": "not paper-final strict H2O",
    },
}


def canonical_kv_method(method: str) -> str:
    method = str(method).lower()
    aliases = {
        "streamingllm": "streamingllm_approx",
        "streamingllm_hf_prune": "streamingllm_approx",
        "h2o": "h2o_shared",
        "h2o_approx": "h2o_shared",
        "local_kv": "window_kv",
    }
    return aliases.get(method, method)


def kv_policy_metadata(method: str) -> dict:
    method = canonical_kv_method(method)
    return dict(KV_POLICY_METADATA.get(method, {"status": "unknown"}))


def build_kv_policy(method: str, cfg: dict):
    method = canonical_kv_method(method)
    if method == "full_kv":
        return FullKVPolicy(kv_budget=cfg.get("kv_budget"))
    if method == "window_kv":
        return WindowKVPolicy(kv_budget=cfg.get("kv_budget", 1024))
    if method == "streamingllm_approx":
        recent_size = cfg.get("recent_size") if cfg.get("recent_size_explicit", False) else None
        return StreamingLLMPolicy(
            kv_budget=cfg.get("kv_budget", 1024),
            sink_size=cfg.get("sink_size", 4),
            recent_size=recent_size,
        )
    if method == "h2o_shared":
        return H2OPolicy(
            kv_budget=cfg.get("kv_budget", 1024),
            heavy_ratio=cfg.get("heavy_ratio", 0.5),
            recent_ratio=cfg.get("recent_ratio", 0.5),
        )
    if method == "streamingllm_strict_candidate":
        return StreamingLLMStrictCandidate(
            kv_budget=cfg.get("kv_budget", 1024),
            sink_size=cfg.get("sink_size", 4),
        )
    if method == "h2o_strict_candidate":
        num_layers = cfg.get("num_layers", cfg.get("expected_num_layers"))
        num_kv_heads = cfg.get("num_kv_heads")
        if num_layers is None or num_kv_heads is None:
            raise ValueError("h2o_strict_candidate requires num_layers and num_kv_heads")
        prefill_mode = str(
            cfg.get("h2o_prefill_mode", cfg.get("prefill_mode", PAPER_STYLE_FULL_PROMPT))
        )
        if prefill_mode != PAPER_STYLE_FULL_PROMPT:
            raise ValueError(
                "formal h2o_strict_candidate registry construction requires paper_style_full_prompt"
            )
        return H2OStrictCandidate(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            kv_budget=cfg.get("kv_budget", 1024),
            heavy_budget=cfg.get("heavy_budget"),
            recent_budget=cfg.get("recent_budget"),
            prefill_mode=prefill_mode,
        )
    if method in {"strict_streamingllm", "strict_h2o"}:
        raise ValueError(
            f"{method} is not registered: the formal reproduction name remains locked "
            "pending validation, audit review, and explicit user approval; use the candidate name"
        )
    raise ValueError(f"Unknown KV cache method: {method}")
