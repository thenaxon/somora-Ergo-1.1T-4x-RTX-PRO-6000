"""vLLM general plugin registering `ergoq-1` EXL3 quantization and model support for Amazon Ergo."""

from __future__ import annotations

import os
from dataclasses import replace


def _install_kv_alloc_cache_flush_patch() -> None:
    """Release cached allocator segments after profile_run when kv_cache_memory_bytes is set.

    When `kv_cache_memory_bytes` is configured, vLLM skips `memory_profiling()` and
    therefore skips both `_scoped_allocator_max_split` and `gc.collect() + empty_cache()`
    between `profile_run()` (which exercises multi-stream prefill + DSpark scratch) and
    `initialize_from_config()` (which allocates the contiguous KV cache pool). On 112 GiB
    UMA Sparks, stranded caching-allocator segments can cause KV allocation OOMs.
    """
    import gc
    import os
    import torch

    try:
        from vllm.v1.worker.gpu_worker import Worker
    except Exception:
        return
    if getattr(Worker.determine_available_memory, "_spark_ergo_flush_patched", False):
        return
    orig = Worker.determine_available_memory

    def _wrapped(self):
        explicit_kv = getattr(self.cache_config, "kv_cache_memory_bytes", None)
        trim_scratch = os.environ.get("SPARK_ERGO_TRIM_STARTUP_SCRATCH") == "1"
        if not explicit_kv and not trim_scratch:
            return orig(self)
        scoped = getattr(self, "_scoped_allocator_max_split", None)
        if explicit_kv and callable(scoped):
            with scoped(max_split_size_mb=512):
                out = orig(self)
        else:
            out = orig(self)
        if torch.cuda.is_available():
            from spark_ergo.vllm_plugin.grouped_prefill import clear_grouped_prefill_workspaces

            before_free = torch.cuda.mem_get_info()[0] / (1024**3)
            torch.cuda.synchronize()
            clear_grouped_prefill_workspaces()
            if trim_scratch:
                from spark_ergo.vllm_plugin.decode_moe_sm121 import clear_decode_workspaces
                from spark_ergo.vllm_plugin.kernels import clear_mixedk_workspaces

                clear_decode_workspaces()
                clear_mixedk_workspaces()
            gc.collect()
            torch.cuda.empty_cache()
            after_free = torch.cuda.mem_get_info()[0] / (1024**3)
            print(
                f"[spark-ergo] post-profile_run cache flush: cuda free {before_free:.2f} GiB -> {after_free:.2f} GiB",
                flush=True,
            )
        return out

    _wrapped._spark_ergo_flush_patched = True  # type: ignore[attr-defined]
    Worker.determine_available_memory = _wrapped  # type: ignore[method-assign]


def _install_nccl_high_priority_patch() -> None:
    """Enable high-priority NCCL CUDA streams so Ring-FP8-RS overlaps MoE compute on 48-SM GB10."""
    import os
    import torch.distributed as dist

    if os.environ.get("SPARK_ERGO_NCCL_HIGH_PRIORITY", "0") != "1":
        return
    if getattr(dist.new_group, "_spark_ergo_hp_patched", False):
        return
    orig_new_group = dist.new_group
    pg_opts_cls = getattr(getattr(dist, "ProcessGroupNCCL", None), "Options", None)
    if pg_opts_cls is None:
        return

    def _wrapped_new_group(*args, **kwargs):
        backend = kwargs.get("backend")
        if backend is None and len(args) >= 3:
            backend = args[2]
        if backend == "nccl" and kwargs.get("pg_options") is None:
            opts = pg_opts_cls()
            opts.is_high_priority_stream = True
            kwargs["pg_options"] = opts
        return orig_new_group(*args, **kwargs)

    _wrapped_new_group._spark_ergo_hp_patched = True  # type: ignore[attr-defined]
    dist.new_group = _wrapped_new_group  # type: ignore[assignment]


def _install_dspark_cache_backed_blocks_patch() -> None:
    """Keep already backed DSpark blocks eligible for prefix reuse (upstream 73cb08f).

    The dense sentinel bypasses the draft's sparse mask. The target's own
    retention rules still apply. In a shared pool, draft and target blocks
    compete for cache residency within the existing allocation.
    """
    if os.environ.get("SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS", "0") != "1":
        return
    try:
        from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

        original = DFlashSlidingWindowManager.reachable_block_mask
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS requires the vLLM DFlash reachable_block_mask hook"
        ) from exc
    if getattr(original, "_spark_ergo_cache_backed_patched", False):
        return

    def _cache_all_backed(cls, *args, **kwargs):
        return None

    _cache_all_backed._spark_ergo_cache_backed_patched = True  # type: ignore[attr-defined]
    DFlashSlidingWindowManager.reachable_block_mask = classmethod(_cache_all_backed)  # type: ignore[method-assign]
    print(
        "[spark-ergo] SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS=1: "
        "DFlashSlidingWindowManager.reachable_block_mask -> cache all backed draft blocks",
        flush=True,
    )


def register() -> None:
    """Entry point invoked by vLLM via `vllm.general_plugins`."""
    try:
        import vllm  # noqa: F401
    except ImportError:
        return
    from spark_ergo.vllm_plugin.ergoq_loader import register_ergo_exl3_quant
    from spark_ergo.vllm_plugin.prefill_profiler import install_prefill_profiler
    from spark_ergo.vllm_plugin.rope_cache import install_rope_cache_cap
    from spark_ergo.vllm_plugin.sparknet_comm import install_sparknet_communicator_patch
    from spark_ergo.vllm_plugin.startup_memory_report import install_startup_memory_report
    from spark_ergo.vllm_plugin.startup_tuning import install_startup_tuning
    from spark_ergo.vllm_plugin.triton_attn_sm121 import install_sm121_triton_attn_patch

    from spark_ergo.vllm_plugin.memory_tuning import install_memory_tuning

    install_memory_tuning()
    register_ergo_exl3_quant()
    install_sparknet_communicator_patch()
    install_sm121_triton_attn_patch()
    _install_nccl_high_priority_patch()
    _install_kv_alloc_cache_flush_patch()
    install_startup_tuning()
    install_rope_cache_cap()
    install_startup_memory_report()
    _install_dspark_cache_backed_blocks_patch()
    install_prefill_profiler()

    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    class DirectModelLoader(DefaultModelLoader):
        def __init__(self, load_config: LoadConfig) -> None:
            # Ergo streams its local files itself. DSpark and other fallback
            # paths still use the standard iterator, which recognizes "auto".
            super().__init__(replace(load_config, load_format="auto"))

    register_model_loader("direct")(DirectModelLoader)

    try:
        from vllm.model_executor.models.registry import ModelRegistry

        ModelRegistry.register_model(
            "ErgoForCausalLM",
            "spark_ergo.vllm_plugin.ergo_exl3_model:ErgoExl3ForCausalLM",
        )
        ModelRegistry.register_model(
            "Qwen3DSparkModel",
            "spark_ergo.vllm_plugin.dspark_exl3_model:ErgoDSparkExl3ForCausalLM",
        )
    except Exception:
        return
