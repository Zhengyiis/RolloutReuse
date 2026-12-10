"""Translate RR2D's independent K/V switch to native OpenWAM deploy overrides."""
import os


def deploy_overrides():
    mode = os.environ.get("RR_KV", "off")
    refresh = os.environ.get("RR_KV_REFRESH", "split")
    if mode not in {"off", "plan", "lifetime"} or refresh not in {"full", "split"}:
        raise ValueError("Expected RR_KV=off|plan|lifetime and RR_KV_REFRESH=split|full")
    if mode == "off":
        return ["optimization.conditioning_kv_cache.enabled=false"]
    return [
        "optimization.conditioning_kv_cache.enabled=true",
        f"optimization.conditioning_kv_cache.mode={mode}",
        f"optimization.conditioning_kv_cache.dynamic_projection={refresh}",
    ]
