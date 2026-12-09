"""Configuration loading and schema validation for spark-ergo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SINGLE_HOST_TRANSPORT = "single-host-pcie"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLUSTER_CONFIG = REPO_ROOT / "config" / "cluster.json"
DEFAULT_UPSTREAMS_LOCK = REPO_ROOT / "upstreams.lock.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_cluster_config(path: Path = DEFAULT_CLUSTER_CONFIG) -> dict[str, Any]:
    return load_json(path)


def load_upstreams_lock(path: Path = DEFAULT_UPSTREAMS_LOCK) -> dict[str, Any]:
    return load_json(path)



def profile_decode_graph_sizes(profile: dict[str, Any]) -> list[int]:
    """Resolve request counts for the EXL3 decode graph captures."""
    max_seqs = profile["max_num_seqs"]
    if type(max_seqs) is not int or max_seqs < 1:
        raise ValueError("max_num_seqs must be a positive integer")
    if "decode_cudagraph_capture_request_sizes" not in profile:
        return [size for size in (1, 2, 4, 8) if size <= max_seqs]
    sizes = profile["decode_cudagraph_capture_request_sizes"]
    if (not isinstance(sizes, list) or not sizes
            or any(type(size) is not int or not 1 <= size <= max_seqs for size in sizes)
            or sizes != sorted(set(sizes))):
        raise ValueError("decode_cudagraph_capture_request_sizes needs increasing unique sizes within max_num_seqs")
    return sizes


def validate_cluster_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of validation errors (empty list means valid)."""
    errors: list[str] = []
    required_top = ("architecture", "dspark_architecture", "models", "drafters", "host", "profiles")
    for key in required_top:
        if key not in cfg:
            errors.append(f"Missing top-level key: {key}")

    if errors:
        return errors

    arch = cfg["architecture"]
    kv_heads = arch.get("num_key_value_heads", 0)
    models = cfg["models"]
    drafters = cfg["drafters"]
    default_profile = cfg.get("default_profile")
    if default_profile not in cfg["profiles"]:
        errors.append(f"default_profile '{default_profile}' not found in profiles")

    for name, prof in cfg["profiles"].items():
        tp = prof.get("tp_size", 0)
        if tp <= 0:
            errors.append(f"Profile '{name}': invalid tp_size {tp}")
        elif kv_heads % tp != 0:
            errors.append(
                f"Profile '{name}': num_key_value_heads ({kv_heads}) not divisible by tp_size ({tp})"
            )
        if prof.get("model") not in models:
            errors.append(f"Profile '{name}': unknown model '{prof.get('model')}'")
        if prof.get("drafter") not in drafters:
            errors.append(f"Profile '{name}': unknown drafter '{prof.get('drafter')}'")
        if prof.get("engine") == "vllm-tilelang-exl3":
            try:
                profile_decode_graph_sizes(prof)
            except (KeyError, ValueError) as exc:
                errors.append(f"Profile '{name}': {exc}")
        elif "decode_cudagraph_capture_request_sizes" in prof:
            errors.append(f"Profile '{name}': decode graph sizes require an EXL3 vLLM profile")
        if "rope_cache_cap" in prof and type(prof["rope_cache_cap"]) is not bool:
            errors.append(f"Profile '{name}': rope_cache_cap must be a boolean")
        if prof.get("rope_cache_cap") and (
            prof.get("engine") != "vllm-tilelang-exl3" or prof.get("transport") != SINGLE_HOST_TRANSPORT
        ):
            errors.append(f"Profile '{name}': rope_cache_cap requires single-host EXL3 vLLM")
        if "route_stats" in prof and type(prof["route_stats"]) is not bool:
            errors.append(f"Profile '{name}': route_stats must be a boolean")
        if prof.get("route_stats") and prof.get("engine") != "vllm-tilelang-exl3":
            errors.append(f"Profile '{name}': route_stats requires an EXL3 vLLM profile")
        if "route_stats_path" in prof and (
            not isinstance(prof["route_stats_path"], str) or not prof["route_stats_path"].strip()
        ):
            errors.append(f"Profile '{name}': route_stats_path must be a nonempty string")
        stream = prof.get("expert_streaming", {})
        frac = stream.get("resident_expert_fraction", 1.0)
        if not (0.0 < frac <= 1.0):
            errors.append(f"Profile '{name}': resident_expert_fraction must be in (0, 1], got {frac}")
        if not stream.get("enabled", False) and frac != 1.0:
            errors.append(
                f"Profile '{name}': expert_streaming disabled but resident_expert_fraction={frac}"
            )
        if prof.get("transport") == SINGLE_HOST_TRANSPORT:
            prefix = f"Profile '{name}': "
            if tp != 4 or prof.get("engine") != "vllm-tilelang-exl3" or stream.get("enabled"):
                errors.append(prefix + "single-host requires EXL3 TP4 with resident experts")
            if prof.get("load_format") != "direct" or not prof.get("local_model_shards"):
                errors.append(prefix + "single-host requires direct loading and a local TP shard root")
            if prof.get("speculative_decoding", True) and not prof.get("local_drafter"):
                errors.append(prefix + "single-host speculation requires a local drafter")
            host = cfg.get("pcie_host", {})
            for key in ("gpu_memory_gib_per_rank", "system_memory_gib", "container_memory_gib", "load_host_ram_gib"):
                value = host.get(key)
                if type(value) not in (int, float) or not value > 0:
                    errors.append(prefix + f"pcie_host.{key} must be positive")
            required_budget = ["resident_weights_gib_per_rank", "kv_pool_gib_per_rank"]
            if "startup_memory_reference" in prof:
                ref = prof["startup_memory_reference"]
                if not isinstance(ref, dict) or any(
                    type(ref.get(key)) not in (int, float) or ref[key] <= 0
                    for key in ("driver_used_mib_per_rank", "kv_pool_gib_per_rank")
                ):
                    errors.append(prefix + "startup_memory_reference requires positive driver MiB and KV GiB")
            else:
                required_budget.append("runtime_overhead_gib_per_rank")
            for key in required_budget:
                value = prof.get(key)
                if type(value) not in (int, float) or not value > 0:
                    errors.append(prefix + f"{key} must be positive")
            if isinstance(prof.get("kv_pool_gib_per_rank"), (int, float)) and (
                prof.get("kv_cache_memory_bytes") != round(prof["kv_pool_gib_per_rank"] * 1024**3)
            ):
                errors.append(prefix + "KV pool GiB must match kv_cache_memory_bytes")
        if "kv_transfer_config" in prof:
            from spark_ergo.render import kv_transfer_config_json

            try:
                kv_transfer_config_json(prof["kv_transfer_config"])
            except ValueError as exc:
                errors.append(f"Profile '{name}': {exc}")

    return errors
