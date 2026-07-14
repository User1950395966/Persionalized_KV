from src.kv.full_kv import FullKVPolicy
from src.kv.h2o import H2OPolicy
from src.kv.streamingllm import StreamingLLMPolicy
from src.kv.window_kv import WindowKVPolicy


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
        return H2OPolicy(kv_budget=cfg.get("kv_budget", 1024), heavy_ratio=cfg.get("heavy_ratio", 0.5), recent_ratio=cfg.get("recent_ratio", 0.5))
    raise ValueError(f"Unknown KV cache method: {method}")
