"""Exact memory, KV-cache, and bandwidth roofline calculator for Amazon Ergo on DGX Spark."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

from spark_ergo.config import SINGLE_HOST_TRANSPORT

GIB = 1024 ** 3


@dataclass(frozen=True)
class ProfileBudget:
    profile: str
    phase: str
    engine: str
    tp_size: int
    model_id: str
    drafter_id: str | None
    checkpoint_gib: float
    resident_expert_fraction: float
    resident_weights_gib_per_rank: float
    drafter_gib_per_rank: float
    kv_pool_gib_per_rank: float
    runtime_overhead_gib_per_rank: float
    total_used_gib_per_rank: float
    container_limit_gib: float
    free_headroom_gib_per_rank: float
    kv_bytes_per_tok_per_rank: int
    local_kv_mib_per_seq_per_rank: float
    full_256k_contexts_held: float
    full_1m_contexts_held: float
    active_read_gb_per_step: float
    aggregate_bandwidth_gb_s: float | None
    raw_decode_roofline_tok_s: float | None
    fits_container_limit: bool
    minimum_kv_gib_per_rank: float | None = None
    unpadded_kv_floor_gib_per_rank: float | None = None
    fits_context: bool | None = None
    gpu_capacity_gib_per_rank: float | None = None
    startup_reference_mib_per_rank: float | None = None
    rope_cache_bytes_per_rank: int | None = None
    rope_cache_savings_bytes_per_rank: int | None = None
    gpu_measurements: dict[str, Any] | None = None
    host_ram_gib: float | None = None
    host_container_limit_gib: float | None = None
    estimated_load_host_ram_gib: float | None = None


def kv_dtype_bytes(dtype: str) -> int:
    mapping = {"fp8": 1, "bf16": 2, "bfloat16": 2, "auto": 2, "fp16": 2, "fp4": 1}
    if dtype not in mapping:
        raise ValueError(f"Unsupported kv_cache_dtype: {dtype}")
    return mapping[dtype]


def compute_ergo_kv_metrics(arch: dict[str, Any], tp_size: int, kv_dtype: str) -> tuple[int, float]:
    """Return (global_kv_bytes_per_tok_per_rank, local_kv_mib_per_seq_per_rank)."""
    num_layers = int(arch["num_hidden_layers"])
    global_every = int(arch["global_attention_every_n_layers"])
    local_window = int(arch["local_attention_window"])
    kv_heads = int(arch["num_key_value_heads"])
    head_dim = int(arch["head_dim"])
    elem_bytes = kv_dtype_bytes(kv_dtype)

    if kv_heads % tp_size != 0:
        raise ValueError(f"num_key_value_heads={kv_heads} not divisible by tp_size={tp_size}")

    global_layers = num_layers // global_every
    local_layers = num_layers - global_layers
    kv_heads_per_rank = kv_heads // tp_size

    # K + V per layer per token per rank
    bytes_per_layer_tok_rank = 2 * kv_heads_per_rank * head_dim * elem_bytes
    global_bytes_per_tok_rank = global_layers * bytes_per_layer_tok_rank
    local_bytes_per_seq_rank = local_layers * local_window * bytes_per_layer_tok_rank
    return global_bytes_per_tok_rank, local_bytes_per_seq_rank / (1024 ** 2)


def compute_ergo_param_breakdown(arch: dict[str, Any]) -> dict[str, int]:
    """Compute exact parameter counts for ErgoForCausalLM (verified 2-matrix up/down MLP)."""
    num_layers = int(arch["num_hidden_layers"])
    num_dense = int(arch["num_dense_blocks"])
    num_moe = num_layers - num_dense
    h = int(arch["hidden_size"])
    n_heads = int(arch["num_attention_heads"])
    n_kv = int(arch["num_key_value_heads"])
    head_dim = int(arch["head_dim"])
    vocab = int(arch["vocab_size"])

    attn = num_layers * (2 * h * (n_heads * head_dim) + 2 * h * (n_kv * head_dim))
    dense0 = num_dense * 2 * h * int(arch["first_dense_intermediate_size"])
    shared = num_moe * 2 * h * int(arch["shared_intermediate_size"])
    routers = num_moe * h * int(arch["num_experts"])
    embed = vocab * h
    lm_head = vocab * h if not arch.get("tie_word_embeddings", False) else 0
    routed_total = num_moe * int(arch["num_experts"]) * 2 * h * int(arch["moe_intermediate_size"])
    routed_active = num_moe * int(arch["num_experts_per_tok"]) * 2 * h * int(arch["moe_intermediate_size"])

    non_expert_total = attn + dense0 + shared + routers + embed + lm_head
    active_non_expert = attn + dense0 + shared + routers + lm_head
    return {
        "routed_total": routed_total,
        "routed_active": routed_active,
        "non_expert_total": non_expert_total,
        "active_non_expert": active_non_expert,
        "total_params": routed_total + non_expert_total,
        "active_params": routed_active + active_non_expert,
    }



def _ergo_image_kv_minimum(arch, draft, prof, global_bytes_per_token):
    """Estimate the shared-pool admission floor for the image's FP8/BF16 layout."""
    from spark_ergo.vllm_plugin.memory_tuning import COMPACT_GROUP_WIDTH

    # Observed normalized block geometry. The two dtypes give the same physical
    # page bytes: 128 FP8 target slots or 64 BF16 draft slots.
    target_block, draft_block = 128, 64
    global_layers = arch["num_hidden_layers"] // arch["global_attention_every_n_layers"]
    local_layers = arch["num_hidden_layers"] - global_layers
    group_width = global_layers
    if prof.get("environment", {}).get("SPARK_ERGO_COMPACT_KV_GROUPS") == "1":
        group_width = COMPACT_GROUP_WIDTH
    group_bytes = group_width * target_block * (global_bytes_per_token // global_layers)
    context = prof["max_model_len"]

    # The async configuration is budgeted for two in-flight scheduler batches.
    # Sliding windows also retain the partial block at the old end of the window.
    steps = prof["hybrid_kv_max_concurrent_batches"]
    in_flight = steps * prof["max_num_batched_tokens"]
    lookahead = prof["num_speculative_tokens"]
    local_window = arch["local_attention_window"]
    draft_window = draft["sliding_window"]
    full_blocks = ceil(context / target_block)
    local_blocks = ceil(min(context, local_window - 1 + in_flight) / target_block) + 1
    draft_window_blocks = ceil(min(context, draft_window - 1 + in_flight + lookahead) / draft_block) + 1
    draft_tail_blocks = ceil((draft_window + (steps + 1) * lookahead) / draft_block) + 1
    draft_blocks = min(draft_window_blocks, (steps + 1) * draft_tail_blocks)

    # Every group consumes IDs from one pool strided by its largest group.
    # get_kv_cache_configs reserves one null block before checking admission.
    total_blocks = (
        ceil(global_layers / group_width) * full_blocks
        + ceil(local_layers / group_width) * local_blocks
        + draft_blocks + 1
    )
    return group_bytes * total_blocks / GIB


def compute_profile_budget(cfg: dict[str, Any], profile_name: str) -> ProfileBudget:
    arch = cfg["architecture"]
    prof = cfg["profiles"][profile_name]
    single_host = prof.get("transport") == SINGLE_HOST_TRANSPORT
    host = cfg["pcie_host"] if single_host else cfg["host"]
    model = cfg["models"][prof["model"]]
    drafter = cfg["drafters"][prof["drafter"]]

    tp = int(prof["tp_size"])
    checkpoint_gib = float(model["checkpoint_gib"])
    non_expert_gib = float(model["non_expert_gib"])
    routed_gib = max(0.0, checkpoint_gib - non_expert_gib)

    stream = prof.get("expert_streaming", {})
    frac = float(stream.get("resident_expert_fraction", 1.0)) if stream.get("enabled") else 1.0

    # Non-expert weights + resident fraction of routed experts are sharded across TP ranks.
    resident_total_gib = non_expert_gib + (routed_gib * frac)
    resident_per_rank = (float(prof["resident_weights_gib_per_rank"]) if single_host
                         else resident_total_gib / tp)

    drafter_gib = float(drafter["checkpoint_gib"])
    reference_drafter = drafter_gib if drafter.get("replicated_across_tp") else drafter_gib / tp
    if "draft_weight_payload_bytes_per_rank" in prof:
        reference_drafter = prof["draft_weight_payload_bytes_per_rank"] / GIB
    speculative = prof.get("speculative_decoding", True)
    drafter_per_rank = reference_drafter if speculative else 0.0

    kv_pool = float(prof["kv_pool_gib_per_rank"])
    startup_reference = prof.get("startup_memory_reference")
    rope_bytes = rope_saving = None
    if startup_reference:
        # Keep the measured host-embedding startup as the driver-memory
        # baseline. This is not a prediction of post-start request peaks.
        from spark_ergo.vllm_plugin.rope_cache import rope_margin

        draft_arch = cfg["dspark_architecture"]
        spec_tokens = prof.get("num_speculative_tokens", 4) if speculative else 0
        # This recipe uses DSpark anchor sampling and one prefill lookahead.
        margin = rope_margin(lookahead=spec_tokens, prefill_lookahead=int(speculative),
                             verify_rows=spec_tokens + 1)
        rope_shapes = ((arch["max_position_embeddings"], arch["head_dim"]),)
        if speculative:
            rope_shapes += ((draft_arch["max_position_embeddings"], draft_arch["head_dim"]),)
        rope_full_bytes = sum(rows * width * 4 for rows, width in rope_shapes)
        enabled = prof.get("rope_cache_cap", prof.get("environment", {}).get("SPARK_ERGO_ROPE_CACHE_CAP") == "1")
        rope_bytes = (
            sum(min(rows, prof["max_model_len"] + margin) * width * 4 for rows, width in rope_shapes)
            if enabled else rope_full_bytes
        )
        rope_saving = rope_full_bytes - rope_bytes
        reference_used = startup_reference["driver_used_mib_per_rank"] / 1024
        overhead = (
            reference_used - resident_per_rank - reference_drafter
            - startup_reference["kv_pool_gib_per_rank"] - rope_saving / GIB
        )
        if not speculative:
            # The measured run included the draft RoPE table separately from draft weights.
            overhead -= draft_arch["max_position_embeddings"] * draft_arch["head_dim"] * 4 / GIB
    else:
        overhead = float(prof["runtime_overhead_gib_per_rank"])
    container_limit = float(host["container_memory_gib"] if single_host
                            else prof.get("container_memory_gib", host["container_memory_gib"]))
    gpu_capacity = float(host["gpu_memory_gib_per_rank"]) if single_host else None

    total_used = resident_per_rank + drafter_per_rank + kv_pool + overhead
    headroom = (gpu_capacity if single_host else container_limit) - total_used

    kv_b_per_tok_rank, local_mib_per_seq_rank = compute_ergo_kv_metrics(
        arch, tp_size=tp, kv_dtype=prof["kv_cache_dtype"]
    )
    kv_pool_bytes = kv_pool * GIB
    if single_host:
        if prof.get("disable_hybrid_kv_cache_manager"):
            global_layers = arch["num_hidden_layers"] // arch["global_attention_every_n_layers"]
            kv_b_per_tok_rank = kv_b_per_tok_rank * arch["num_hidden_layers"] // global_layers
            local_mib_per_seq_rank = 0.0
        else:
            kv_pool_bytes = max(0, kv_pool_bytes - local_mib_per_seq_rank * 1024**2 * prof["max_num_seqs"])
    full_256k = kv_pool_bytes / (262_144 * kv_b_per_tok_rank)
    full_1m = kv_pool_bytes / (1_048_576 * kv_b_per_tok_rank)

    minimum_kv = None
    unpadded_floor = None
    if single_host:
        context = prof["max_model_len"]
        if prof.get("disable_hybrid_kv_cache_manager"):
            minimum_kv = context * kv_b_per_tok_rank / GIB
        elif (
            "hybrid_kv_max_concurrent_batches" in prof
            and prof.get("speculative_decoding", True)
            and prof["kv_cache_dtype"] == "fp8"
            and prof.get("drafter_kv_cache_dtype", "bfloat16") in ("bf16", "bfloat16")
        ):
            draft = cfg["dspark_architecture"]
            draft_bytes_per_token = 2 * (draft["num_key_value_heads"] // tp) * draft["head_dim"] * 2
            unpadded_floor = (
                ceil(context / 128) * 128 * kv_b_per_tok_rank
                + local_mib_per_seq_rank * 1024**2
                + draft["num_hidden_layers"] * draft["sliding_window"] * draft_bytes_per_token
            ) / GIB
            minimum_kv = _ergo_image_kv_minimum(arch, draft, prof, kv_b_per_tok_rank)

    # Bandwidth roofline for single-stream decode (before speculative decoding):
    # Exact 2-matrix ErgoForCausalLM active parameters (~33.8B routed + ~20.9B non-expert ~= 54.8B).
    params = compute_ergo_param_breakdown(arch)
    routed_bpw = float(model["routed_bpw"])
    active_routed_gb = (params["routed_active"] * routed_bpw / 8.0) / 1e9
    active_non_expert_ratio = params["active_non_expert"] / params["non_expert_total"]
    active_non_expert_gb = (non_expert_gib * 1.073741824) * active_non_expert_ratio
    active_read_gb = active_routed_gb + active_non_expert_gb

    agg_bw = None if single_host else float(host["node_bandwidth_gb_s"]) * tp
    # Effective LPDDR5X utilization ~0.80 for decode GEMV + RoCE all-reduce overhead.
    raw_roofline = None if agg_bw is None else (agg_bw * 0.80) / active_read_gb

    return ProfileBudget(
        profile=profile_name,
        phase=prof["phase"],
        engine=prof["engine"],
        tp_size=tp,
        model_id=model["repo"],
        drafter_id=drafter["repo"] if prof.get("speculative_decoding", True) else None,
        checkpoint_gib=checkpoint_gib,
        resident_expert_fraction=frac,
        resident_weights_gib_per_rank=resident_per_rank,
        drafter_gib_per_rank=drafter_per_rank,
        kv_pool_gib_per_rank=kv_pool,
        runtime_overhead_gib_per_rank=overhead,
        total_used_gib_per_rank=total_used,
        container_limit_gib=container_limit,
        free_headroom_gib_per_rank=headroom,
        kv_bytes_per_tok_per_rank=kv_b_per_tok_rank,
        local_kv_mib_per_seq_per_rank=local_mib_per_seq_rank,
        full_256k_contexts_held=full_256k,
        full_1m_contexts_held=full_1m,
        active_read_gb_per_step=active_read_gb,
        aggregate_bandwidth_gb_s=agg_bw,
        raw_decode_roofline_tok_s=raw_roofline,
        fits_container_limit=(headroom >= 0.0 and (
            not single_host or host["load_host_ram_gib"] <= container_limit <= host["system_memory_gib"]
        )),
        minimum_kv_gib_per_rank=minimum_kv,
        unpadded_kv_floor_gib_per_rank=unpadded_floor,
        fits_context=kv_pool >= minimum_kv if minimum_kv is not None else None,
        gpu_capacity_gib_per_rank=gpu_capacity,
        startup_reference_mib_per_rank=startup_reference["driver_used_mib_per_rank"] if startup_reference else None,
        rope_cache_bytes_per_rank=rope_bytes,
        rope_cache_savings_bytes_per_rank=rope_saving,
        gpu_measurements=prof.get("gpu_measurements"),
        host_ram_gib=float(host["system_memory_gib"]) if single_host else None,
        host_container_limit_gib=container_limit if single_host else None,
        estimated_load_host_ram_gib=float(host["load_host_ram_gib"]) if single_host else None,
    )
