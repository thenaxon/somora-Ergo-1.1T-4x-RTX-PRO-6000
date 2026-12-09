"""Opt-in CUDA-mapped storage for Ergo's sharded input embedding."""

import logging

LOG = logging.getLogger(__name__)


def _storage_key(tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def _embedding_aliases(target, draft, embedding):
    """Find aliases of the input shard and reject any output head using it."""
    key = _storage_key(embedding.weight)
    aliases = [embedding]
    for model in (target, draft):
        if model is None:
            continue
        head = getattr(model, "lm_head", None)
        if head is not None and any(_storage_key(param) == key for param in head.parameters()):
            raise RuntimeError("Host embedding requires input weights independent of all output heads")
        inner = getattr(model, "model", None)
        alias = getattr(inner, "embed_tokens", None)
        if alias is None or alias is embedding or not hasattr(alias, "weight"):
            continue
        if _storage_key(alias.weight) == key:
            aliases.append(alias)
    return aliases


def move_input_embedding_to_host(worker):
    """Move the loaded rank-local shard without changing GPU-side token lookup."""
    import torch

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    target = worker.get_model()
    if not getattr(target, "_use_tp_moe", False) or getattr(target, "_use_ep4_moe", False):
        raise RuntimeError("Host embedding requires the EXL3 Ergo tensor-parallel model")
    config = worker.vllm_config
    if config.model_config.enable_sleep_mode or config.weight_transfer_config is not None:
        raise RuntimeError("Host embedding does not support sleep mode or weight transfer")
    draft = worker.get_draft_model() if config.speculative_config is not None else None
    if config.speculative_config is not None and draft is None:
        raise RuntimeError("Host embedding must run after the draft model and its aliases are installed")
    embedding = target.model.embed_tokens
    weight = embedding.weight
    if hasattr(weight, "_spark_ergo_pinned_embedding"):
        return
    if not weight.is_cuda or weight.dtype not in (torch.bfloat16, torch.float32) or not weight.is_contiguous():
        raise RuntimeError("Host embedding requires a contiguous BF16 or FP32 CUDA input shard")

    aliases = _embedding_aliases(target, draft, embedding)
    for alias in aliases:
        other = alias.weight
        if (type(alias) is not VocabParallelEmbedding
                or type(alias.quant_method) is not UnquantizedEmbeddingMethod
                or other.shape != weight.shape or other.data_ptr() != weight.data_ptr()
                or other.stride() != weight.stride() or other.dtype != weight.dtype):
            raise RuntimeError("Host embedding requires matching unquantized vocabulary shards")

    # CUDA kernels read only the indexed rows over PCIe. Keep the CPU owner
    # alive for graph replay and preserve Parameter identity for draft aliases.
    pinned = torch.empty_like(weight, device="cpu", pin_memory=True)
    pinned.copy_(weight.detach())
    with torch.cuda.device(weight.device):
        mapped = get_accelerator_view_from_cpu_tensor(pinned)
    if mapped.device != weight.device or mapped.shape != weight.shape or mapped.dtype != weight.dtype:
        raise RuntimeError("vLLM did not return a compatible CUDA view of the pinned embedding")
    for alias in aliases:
        alias.weight.data = mapped
        alias.weight._spark_ergo_pinned_embedding = pinned
        # Both TP paths now use the same local CUDA embedding operation.
        # vLLM still masks nonlocal IDs and does its original TP reduction.
        alias.use_fused_embedding = False
    LOG.info("Ergo host embedding: mapped %d pinned bytes over %d embedding module(s)",
             pinned.numel() * pinned.element_size(), len(aliases))
