"""Deterministic Docker and serving command renderer for spark-ergo."""

from __future__ import annotations

import json
import shlex
from typing import Any

from spark_ergo.config import SINGLE_HOST_TRANSPORT, profile_decode_graph_sizes

EXL3_308_PROFILE = "tp4-ring-exl3-308"
EXL3_MIA_PROFILE = "tp4-ring-exl3-250"
EXL3_RING_PROFILES = (EXL3_308_PROFILE, EXL3_MIA_PROFILE)

KV_ROLES = ("kv_producer", "kv_consumer", "kv_both")


def kv_transfer_config_json(ktc: Any) -> str:
    """Validate a profile's kv_transfer_config and return deterministic compact JSON."""
    if not isinstance(ktc, dict):
        raise ValueError(f"kv_transfer_config must be an object, got {type(ktc).__name__}")
    if not isinstance(ktc.get("kv_connector"), str) or not ktc["kv_connector"]:
        raise ValueError("kv_transfer_config.kv_connector must be a non-empty string")
    if ktc.get("kv_role") not in KV_ROLES:
        raise ValueError(f"kv_transfer_config.kv_role must be one of {KV_ROLES}, got {ktc.get('kv_role')!r}")
    if not isinstance(ktc.get("kv_connector_extra_config", {}), dict):
        raise ValueError("kv_transfer_config.kv_connector_extra_config must be an object")
    return json.dumps(ktc, sort_keys=True, separators=(",", ":"))


def build_vllm_serve_args(
    cfg: dict[str, Any],
    profile_name: str,
    model_path: str,
    drafter_path: str,
    *,
    rank: int = 0,
    head_ip: str | None = None,
    bind_host: str = "0.0.0.0",
    route_stats: bool = False,
) -> list[str]:
    """Build exact vllm serve CLI args for Amazon-FMR/Ergo (+ optional Ergo-dspark)."""
    prof = cfg["profiles"][profile_name]
    is_exl3 = prof.get("engine") == "vllm-tilelang-exl3"
    # Prefix caching defaults off on EXL3 ring profiles unless explicitly enabled in profile config.
    enable_prefix_caching = prof.get("enable_prefix_caching", profile_name not in EXL3_RING_PROFILES)
    prefix_cache_arg = "--enable-prefix-caching" if enable_prefix_caching else "--no-enable-prefix-caching"
    spec_cfg: dict[str, Any] = {
        "method": "dspark",
        "model": drafter_path,
        "num_speculative_tokens": (
            int(prof.get("num_speculative_tokens", 4))
            if is_exl3 else int(cfg["dspark_architecture"]["block_size"])
        ),
        "attention_backend": "TRITON_ATTN" if is_exl3 else "FLASH_ATTN",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
    }
    if is_exl3:
        spec_cfg["kv_cache_dtype"] = prof.get("drafter_kv_cache_dtype", "bfloat16")
    args: list[str] = [] if is_exl3 else ["vllm", "serve"]
    args.extend(
        [
            model_path,
            "--served-model-name",
            prof.get("served_model_name", f"amazon-ergo-{profile_name}"),
            "--tensor-parallel-size",
            str(prof["tp_size"]),
        ]
    )
    if not is_exl3:
        args.append("--enable-expert-parallel")
    if head_ip is not None:
        args.extend(
            [
                "--distributed-executor-backend",
                "mp",
                "--nnodes",
                str(prof["tp_size"]),
                "--node-rank",
                str(rank),
                "--master-addr",
                head_ip,
                "--master-port",
                "29500",
            ]
        )
    if prof.get("transport") == SINGLE_HOST_TRANSPORT:
        args.extend(["--distributed-executor-backend", "mp"])
    args.extend(
        [
            "--max-model-len",
            str(prof["max_model_len"]),
            "--max-num-seqs",
            str(prof["max_num_seqs"]),
            "--kv-cache-dtype",
            str(prof["kv_cache_dtype"]),
            "--override-generation-config",
            # Server defaults only: explicit request sampling fields still win.
            json.dumps(
                {"max_new_tokens": 131072, **prof.get("override_generation_config", {})},
                separators=(",", ":"),
            ),
            prefix_cache_arg,
            "--async-scheduling",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "ergo",
            "--tool-strict-level",
            "function",
            "--reasoning-parser",
            "ergo",
        ]
    )
    if "kv_cache_memory_bytes" in prof:
        args.extend(["--kv-cache-memory-bytes", str(prof["kv_cache_memory_bytes"])])
    # KV offload spill dirs live under the always-mounted /cache volume, so they survive restarts.
    if "kv_transfer_config" in prof:
        args.extend(["--kv-transfer-config", kv_transfer_config_json(prof["kv_transfer_config"])])
    if is_exl3:
        enforce_eager = prof.get("enforce_eager") or prof.get("route_stats") or route_stats
        args.extend(
            [
                "--max-num-batched-tokens",
                str(prof.get("max_num_batched_tokens", 1024)),
                "--gpu-memory-utilization",
                str(prof.get("gpu_memory_utilization", 0.85)),
                "--no-enable-flashinfer-autotune",
                "--attention-config",
                json.dumps({"backend": "TRITON_ATTN"}, separators=(",", ":")),
            ]
        )
        if prof.get("speculative_decoding", True):
            args.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])
        args.extend(
            [
                "--compilation-config",
                json.dumps(
                    {
                        "mode": 0,
                        "cudagraph_mode": "NONE" if enforce_eager else "FULL_DECODE_ONLY",
                        "decode_cudagraph_capture_request_sizes": profile_decode_graph_sizes(prof),
                    },
                    separators=(",", ":"),
                ),
            ]
        )
        if enforce_eager:
            args.append("--enforce-eager")
    else:
        args.extend(
            [
                "--speculative-config",
                json.dumps(spec_cfg, separators=(",", ":")),
                "--draft-kv-pool",
            ]
        )
    if prof.get("prefix_cache_retention_interval") is not None:
        args.extend(["--prefix-cache-retention-interval", str(prof["prefix_cache_retention_interval"])])
    if rank == 0:
        args.extend(["--host", bind_host, "--port", str(prof.get("port", 8000))])
    else:
        args.append("--headless")
    stream = prof.get("expert_streaming", {})
    load_format = prof.get("load_format")
    if load_format is None and not stream.get("enabled", False) and stream.get("loader") == "direct":
        load_format = "direct"
    if load_format is not None:
        args.extend(["--load-format", str(load_format)])
    if prof.get("disable_hybrid_kv_cache_manager"):
        args.append("--disable-hybrid-kv-cache-manager")
    return args


def build_tensorfold_args(
    cfg: dict[str, Any], profile_name: str, model_path: str, drafter_path: str,
    *, bind_host: str = "0.0.0.0",
) -> list[str]:
    """Build TensorFold native server launch args for backend comparison."""
    prof = cfg["profiles"][profile_name]
    return [
        "tensorfold-server",
        "--model",
        model_path,
        "--draft-model",
        drafter_path,
        "--tp-size",
        str(prof["tp_size"]),
        "--max-context",
        str(prof["max_model_len"]),
        "--max-seqs",
        str(prof["max_num_seqs"]),
        "--kv-dtype",
        str(prof["kv_cache_dtype"]),
        "--host",
        bind_host,
        "--port",
        "8000",
    ]


def build_dgpp_args(cfg: dict[str, Any], profile_name: str, model_path: str, drafter_path: str) -> list[str]:
    """Build native dgpp-cluster launch args for HawkBearPig/dgpp v0.3.3 on 4x DGX Sparks."""
    prof = cfg["profiles"][profile_name]
    return [
        "python3",
        "scripts/dgpp-cluster",
        "up",
        "--config",
        f"deploy/cluster_ergo_{profile_name}.json",
        "--model",
        model_path,
        "--dflash-model",
        drafter_path,
        "--kv-capacity",
        str(prof["max_model_len"]),
    ]


def render_rank_command(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    rank: int,
    image: str | None = None,
    hf_cache_host_dir: str = "$HOME/.cache/huggingface",
    cache_host_dir: str = "$HOME/spark-ergo-cache",
    *,
    bind_host: str = "0.0.0.0",
    restart_policy: str = "unless-stopped",
) -> dict[str, Any]:
    """Render deterministic docker run command and env for a single rank."""
    prof = cfg["profiles"][profile_name]
    single_host = prof.get("transport") == SINGLE_HOST_TRANSPORT
    host = cfg["pcie_host"] if single_host else cfg["host"]
    model = cfg["models"][prof["model"]]
    drafter = cfg["drafters"][prof["drafter"]]

    if single_host:
        if rank != 0:
            raise ValueError("The single-host profile renders one container at rank 0")
        node = {"name": host["name"], "management_ip": None, "head": True}
        head_ip = None
    else:
        nodes = nodes_cfg["nodes"]
        matching = [n for n in nodes if int(n["rank"]) == rank]
        if not matching:
            raise ValueError(f"Rank {rank} not found in nodes config")
        node = matching[0]
        heads = [n for n in nodes if n.get("head")]
        if not heads:
            raise ValueError("No head node marked in nodes config")
        head_ip = heads[0]["management_ip"]

    engine = prof["engine"]
    if image:
        resolved_image = image
    elif single_host:
        resolved_image = "spark-ergo-sm120:dev"
    elif engine == "tensorfold-native":
        resolved_image = "spark-ergo-tensorfold:dev"
    elif engine == "vllm-tilelang-exl3":
        resolved_image = "spark-ergo-exl3:dev"
    else:
        resolved_image = "spark-ergo:dev"

    env: dict[str, str] = dict(host["environment"])
    env.update(prof.get("environment", {}))
    if prof.get("route_stats"):
        env["SPARK_ERGO_ROUTE_STATS"] = "1"
    route_stats = env.get("SPARK_ERGO_ROUTE_STATS") == "1"
    if route_stats:
        if engine != "vllm-tilelang-exl3":
            raise ValueError("Route statistics require an EXL3 vLLM profile")
        from spark_ergo.vllm_plugin.route_stats import DEFAULT_PATH

        env.setdefault("SPARK_ERGO_ROUTE_STATS_PATH", prof.get("route_stats_path", DEFAULT_PATH))
    if prof.get("compact_decode_workspace"):
        from spark_ergo.vllm_plugin.decode_moe_sm121 import MAX_DECODE_MOE_ROWS

        if engine != "vllm-tilelang-exl3" or not single_host:
            raise ValueError("Compact decode workspace requires single-host EXL3 vLLM")
        depth = prof.get("num_speculative_tokens", 4) if prof.get("speculative_decoding", True) else 0
        env["SPARK_ERGO_DECODE_WORKSPACE_ROWS"] = str(min(
            MAX_DECODE_MOE_ROWS, prof["max_num_seqs"] * (depth + 1)
        ))
    if prof.get("trim_startup_scratch"):
        env["SPARK_ERGO_TRIM_STARTUP_SCRATCH"] = "1"
    if "rope_cache_cap" in prof:
        if prof["rope_cache_cap"] and (engine != "vllm-tilelang-exl3" or not single_host):
            raise ValueError("RoPE cache cap requires single-host EXL3 vLLM")
        env["SPARK_ERGO_ROPE_CACHE_CAP"] = "1" if prof["rope_cache_cap"] else "0"
    if prof.get("startup_memory_report"):
        env["SPARK_ERGO_STARTUP_MEMORY_REPORT"] = "1"
    if prof.get("host_embedding"):
        if engine != "vllm-tilelang-exl3" or not single_host:
            raise ValueError("Host embedding requires single-host EXL3 vLLM")
        env["SPARK_ERGO_HOST_EMBEDDING"] = "1"
    mgmt_if = node.get("management_ifname") or nodes_cfg.get("management_ifname")
    if mgmt_if and any(
        k in env for k in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
    ):
        clean_if = str(mgmt_if).lstrip("=")
        if "GLOO_SOCKET_IFNAME" in env:
            env["GLOO_SOCKET_IFNAME"] = clean_if
        if "NCCL_SOCKET_IFNAME" in env:
            env["NCCL_SOCKET_IFNAME"] = f"={clean_if}"
        if "TP_SOCKET_IFNAME" in env:
            env["TP_SOCKET_IFNAME"] = clean_if
    env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    env["SPARK_ERGO_PROFILE"] = profile_name
    if single_host:
        env.update(SPARK_ERGO_SPARKNET="0", SPARK_ERGO_TP_SHARD_ROOT="/model")
    else:
        env["VLLM_HOST_IP"] = str(node["management_ip"])
        env["SPARK_ERGO_RANK"] = str(rank)
        env["SPARK_ERGO_WORLD_SIZE"] = str(prof["tp_size"])
        env["MASTER_ADDR"] = head_ip
        env["MASTER_PORT"] = "29500"
        env["SPARKNET_TRANSPORT"] = prof["transport"]
    if prof["transport"] == "oneshot-ring4":
        subnets = node.get("roce_subnets")
        env.update(
            SPARK_ERGO_SPARKNET="1",
            TILELANG_CACHE_DIR="/cache/tilelang",
            SPARKNET_ROCE_TOPOLOGY=nodes_cfg["topology"],
            SPARKNET_ROCE_PEER_HCAS=json.dumps(
                node["roce_peer_hcas"], sort_keys=True, separators=(",", ":")
            ),
            SPARKNET_ROCE_SUBNETS=(
                json.dumps(subnets, sort_keys=True, separators=(",", ":"))
                if subnets
                else ""
            ),
            SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES="2097152",
            SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=(
                "2097152" if engine == "vllm-tilelang-exl3" else "1048576"
            ),
            SPARKNET_ROCE_ALLGATHER_MAX_BYTES="2097152",
            SPARKNET_ROCE_PROXY_CPU="fast",
        )
        env.setdefault("SPARKNET_ROCE_TIMEOUT_MS", "10000")
    if engine == "vllm-tilelang-exl3":
        env["OMP_NUM_THREADS"] = "1"
        env["SPARK_ERGO_FAST_LOADER"] = "1"
        env["SPARK_ERGO_EMBED_BF16"] = "1"
        env["SPARK_ERGO_EXL3_MGEMM_MAX_SLOTS"] = "1024"
        if "tp_moe_chunk_tokens" in prof:
            env["SPARK_ERGO_TP_MOE_CHUNK_TOKENS"] = str(prof["tp_moe_chunk_tokens"])
        else:
            env.setdefault(
                "SPARK_ERGO_TP_MOE_CHUNK_TOKENS",
                str(prof.get("max_num_batched_tokens", 1024)),
            )
        # A profile opts in after qualifying the fused path on its serving stack.
        env.setdefault("SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS", "0")
    if profile_name in EXL3_RING_PROFILES:
        env.setdefault("SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS", "0")
    if profile_name == EXL3_308_PROFILE:
        env.setdefault("SPARK_ERGO_TP_MOE_COOP", "1")
        env.setdefault("SPARK_ERGO_TRITON_EXPERT_NORM", "1")
        # The qualification image also accepts the experimental collective flag.
        env["SPARK_ERGO_TP_MOE_REDUCE_SCATTER"] = "0"
    if "fp8_dense" in prof:
        env["SPARK_ERGO_FP8_DENSE"] = "1" if prof["fp8_dense"] else "0"
    stream = prof.get("expert_streaming", {})
    if stream.get("enabled"):
        env["SPARK_ERGO_EXPERT_STREAMING"] = "1"
        env["SPARK_ERGO_RESIDENT_EXPERT_FRACTION"] = str(stream["resident_expert_fraction"])
        env["SPARK_ERGO_EXPERT_LOADER"] = str(stream["loader"])

    docker_run_args = host["docker_run_args"]
    if single_host:
        limit = int(host["container_memory_gib"] * (1024 ** 3))
        docker_run_args = [*docker_run_args, f"--memory={limit}", f"--memory-swap={limit}"]
    if not prof.get("pin_container_cpus", True):
        docker_run_args = [arg for arg in docker_run_args if not arg.startswith("--cpuset-cpus=")]
    docker_cmd: list[str] = [
        "docker",
        "run",
        "-d",
        "--name",
        "spark-ergo-pcie" if single_host else f"spark-ergo-r{rank}",
        "--restart",
        restart_policy,
        *docker_run_args,
        "-v",
        f"{hf_cache_host_dir}:/root/.cache/huggingface:rw",
        "-v",
        f"{cache_host_dir}:/cache:rw",
    ]
    model_ref = model["repo"]
    drafter_ref = drafter["repo"]
    if single_host:
        docker_cmd.extend(["-v", f"{prof['local_model_shards']}:/model:ro"])
        model_ref = "/model/rank-0"
    elif "local_model_shards" in prof:
        docker_cmd.extend(["-v", f"{prof['local_model_shards']}/rank-{rank}:/model:ro"])
        model_ref = "/model"
    if "local_drafter" in prof and prof.get("speculative_decoding", True):
        docker_cmd.extend(["-v", f"{prof['local_drafter']}:/dspark:ro"])
        drafter_ref = "/dspark"

    for k in sorted(env):
        docker_cmd.extend(["-e", f"{k}={env[k]}"])

    docker_cmd.append(resolved_image)

    if engine == "dgpp-native":
        inner_cmd = build_dgpp_args(cfg, profile_name, model_ref, drafter_ref)
        full_cmd = inner_cmd
    elif engine == "tensorfold-native":
        inner_cmd = build_tensorfold_args(cfg, profile_name, model_ref, drafter_ref, bind_host=bind_host)
        full_cmd = docker_cmd + inner_cmd
    else:
        inner_cmd = build_vllm_serve_args(
            cfg,
            profile_name,
            model_ref,
            drafter_ref,
            rank=rank,
            head_ip=head_ip,
            bind_host=bind_host,
            route_stats=route_stats,
        )
        full_cmd = docker_cmd + inner_cmd
    return {
        "node": node["name"],
        "rank": rank,
        "management_ip": node["management_ip"],
        "head": bool(node.get("head", False)),
        "profile": profile_name,
        "engine": engine,
        "image": resolved_image,
        "argv": full_cmd,
        "shell": " ".join(
            '"$HOME"/' + shlex.quote(tok.removeprefix("$HOME/"))
            if tok.startswith("$HOME/") else shlex.quote(tok)
            for tok in full_cmd
        ),
    }


def render_cluster_plan(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    image: str | None = None,
    *,
    bind_host: str = "0.0.0.0",
    restart_policy: str = "unless-stopped",
    hf_cache_host_dir: str = "$HOME/.cache/huggingface",
    cache_host_dir: str = "$HOME/spark-ergo-cache",
) -> list[dict[str, Any]]:
    prof = cfg["profiles"][profile_name]
    tp = 1 if prof.get("transport") == SINGLE_HOST_TRANSPORT else int(prof["tp_size"])
    return [
        render_rank_command(
            cfg, nodes_cfg, profile_name, rank=rank, image=image,
            bind_host=bind_host, restart_policy=restart_policy,
            hf_cache_host_dir=hf_cache_host_dir, cache_host_dir=cache_host_dir,
        )
        for rank in range(tp)
    ]
