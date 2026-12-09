"""Opt-in per-rank allocator and named-storage reports at startup boundaries."""

from collections import defaultdict
from functools import wraps
import json
import logging
import os
import re

LOG = logging.getLogger(__name__)
_LAYER_INDEX = re.compile(r"(?<=\.)\d+(?=\.|$)")


def named_storage_groups(models, runtime, device, tensor_type):
    """Count unique storage across target, drafter and visible runtime buffers."""
    device_bytes = defaultdict(int)
    host_bytes = defaultdict(int)
    seen_device = set()
    seen_host = set()

    def add(name, value, depth=2):
        if isinstance(value, tensor_type):
            pinned = getattr(value, "_spark_ergo_pinned_embedding", None)
            if pinned is not None:
                tensor = pinned
                seen, totals = seen_host, host_bytes
            elif value.device == device:
                tensor = value
                seen, totals = seen_device, device_bytes
            else:
                return
            try:
                storage = tensor.untyped_storage()
                address = storage.data_ptr()
                size = storage.nbytes()
            except (NotImplementedError, RuntimeError):
                return
            if address and size and address not in seen:
                seen.add(address)
                totals[_LAYER_INDEX.sub("*", name)] += size
        elif depth and isinstance(value, (tuple, list)):
            for item in value:
                add(name, item, depth - 1)
        elif depth and isinstance(value, dict):
            for key, item in value.items():
                add(f"{name}.{key}" if isinstance(key, str) else name, item, depth - 1)

    for label, model in models.items():
        if model is None:
            continue
        for name, value in model.named_parameters():
            add(f"{label}.{name}", value)
        for name, value in model.named_buffers():
            add(f"{label}.{name}", value)

    # Raw EXL3 tables and runner workspaces are not always registered buffers.
    for label, model in models.items():
        if model is None:
            continue
        for module_name, module in model.named_modules():
            prefix = f"{label}.{module_name}" if module_name else label
            for name, value in vars(module).items():
                if name not in ("_parameters", "_buffers", "_modules"):
                    add(f"{prefix}.{name}", value)
    for name, value in runtime.items():
        add(name, value)
    return dict(device_bytes), dict(host_bytes)



def rotary_table_report(models, device):
    from spark_ergo.vllm_plugin.rope_cache import rope_buffers

    tables = []
    seen = set()
    for label, model in models.items():
        if model is not None:
            for name, cache in rope_buffers(model):
                if cache.device != device:
                    continue
                storage = cache.untyped_storage()
                key = storage.data_ptr()
                if key not in seen:
                    seen.add(key)
                    tables.append({
                        "name": f"{label}.{name}.cos_sin_cache",
                        "rows": int(cache.shape[0]),
                        "bytes": storage.nbytes(),
                        "dtype": str(cache.dtype),
                    })
    return tables


def _report(worker, phase):
    import torch

    from spark_ergo.vllm_plugin import decode_moe_sm121, grouped_prefill, kernels

    device = worker.device
    if device.type != "cuda":
        return
    runner = worker.model_runner
    runtime = {f"runner.{name}": value for name, value in vars(runner).items()}
    for name in ("input_buffers", "block_tables"):
        container = getattr(runner, name, None)
        if hasattr(container, "__dict__"):
            runtime.update({f"runner.{name}.{item}": value for item, value in vars(container).items()})
    # Count the current worker thread's eager caches without allocating scratch.
    runtime.update({
        "eager_scratch.decode": getattr(decode_moe_sm121._WORKSPACES, "buffers", None),
        "eager_scratch.prefill": getattr(grouped_prefill._TLS, "cache", None),
        "eager_scratch.mixedk": getattr(kernels._TP_MOE_WORKSPACE, "buffers", None),
    })
    draft = worker.get_draft_model() if worker.vllm_config.speculative_config is not None else None
    models = {"target": worker.get_model(), "drafter": draft}
    device_groups, host_groups = named_storage_groups(models, runtime, device, torch.Tensor)
    rotary_tables = rotary_table_report(models, device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    weight_bytes = getattr(runner, "model_memory_usage", None)
    payload = {
        "phase": phase,
        "rank": worker.rank,
        "device": str(device),
        "runner_reported_weight_bytes": int(weight_bytes) if weight_bytes is not None else None,
        "torch_allocated_bytes": torch.cuda.memory_allocated(device),
        "torch_reserved_bytes": torch.cuda.memory_reserved(device),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "cuda_free_bytes": free_bytes,
        "cuda_capacity_bytes": total_bytes,
        "kv_blocks": getattr(worker.cache_config, "num_gpu_blocks", None),
        "extensible_kv_cache": bool(getattr(worker.cache_config, "enable_extensible_kv_cache", False)),
        "named_device_storage_bytes": sum(device_groups.values()),
        "top_device_groups": sorted(device_groups.items(), key=lambda item: (-item[1], item[0]))[:15],
        "mapped_host_groups": host_groups,
        "rotary_tables": rotary_tables,
        "rotary_total_bytes": sum(table["bytes"] for table in rotary_tables),
    }
    print(f"[spark-ergo] startup_memory {json.dumps(payload, separators=(',', ':'))}", flush=True)


def _try_report(worker, phase):
    try:
        _report(worker, phase)
    except Exception:
        # Keep instrumentation from hiding either the original CUDA failure
        # or a successful startup on an image with different runner internals.
        LOG.warning("Ergo startup memory report failed at %s", phase, exc_info=True)


def _wrap_phase(worker_cls, method, phase):
    original = getattr(worker_cls, method, None)
    if original is None:
        LOG.warning("Ergo startup memory cannot report %s: Worker.%s is unavailable", phase, method)
        return
    if getattr(original, "_spark_ergo_memory_report", False):
        return

    @wraps(original)
    def wrapped(worker, *args, **kwargs):
        try:
            result = original(worker, *args, **kwargs)
        except Exception:
            _try_report(worker, f"{phase}_failed")
            raise
        _try_report(worker, phase)
        return result

    wrapped._spark_ergo_memory_report = True
    setattr(worker_cls, method, wrapped)


def install_startup_memory_report():
    if os.environ.get("SPARK_ERGO_STARTUP_MEMORY_REPORT") != "1":
        return
    try:
        from vllm.v1.worker.gpu_worker import Worker
    except ImportError:
        LOG.warning("Ergo startup memory report requires the vLLM GPU worker")
        return
    _wrap_phase(Worker, "load_model", "after_load")
    _wrap_phase(Worker, "initialize_from_config", "after_kv_init")
    _wrap_phase(Worker, "compile_or_warm_up_model", "after_warmup")
    if hasattr(Worker, "extend_kv_cache"):
        _wrap_phase(Worker, "extend_kv_cache", "after_kv_commit")
