"""Opt-in allocation cap for the image's Ergo and DSpark default rotary tables."""

from functools import wraps
import os


def rope_margin(*, lookahead: int, prefill_lookahead: int, verify_rows: int) -> int:
    """Reserve the largest relative lookahead span, without adding them twice."""
    return max(lookahead, prefill_lookahead, verify_rows)


def capped_rope_factory(factory, limit):
    """Reuse the image's constructor, dtype, style and frequency calculation."""
    @wraps(factory)
    def get_rope(head_size, max_position, *args, **kwargs):
        # The image's first two optional positional arguments are
        # is_neox_style and rope_parameters. Other RoPE variants may use
        # max_position to change the frequencies, so refuse to shorten them.
        params = kwargs.get("rope_parameters", args[1] if len(args) > 1 else None)
        if max_position > limit and (params or {}).get("rope_type", "default") != "default":
            raise ValueError("Ergo RoPE cache cap only supports the default rotary frequencies")
        return factory(head_size, min(max_position, limit), *args, **kwargs)

    return get_rope


def check_rope_positions(positions, rows: int) -> None:
    valid = ((positions >= 0) & (positions < rows)).all()
    message = f"Ergo capped RoPE position outside [0, {rows}); increase the table cap or disable it"
    if positions.is_cuda:
        import torch

        # Keep the check in captured graphs, ordered before the lookup, without
        # synchronizing the worker or extracting a host scalar during capture.
        torch._assert_async(valid, message)
    elif not bool(valid):
        raise ValueError(message)


def _guard_method(model, name, position_arg, rows):
    original = getattr(model, name)

    @wraps(original)
    def guarded(*args, **kwargs):
        # Both image entry points take positions as their second argument.
        positions = kwargs[position_arg] if position_arg in kwargs else args[1]
        check_rope_positions(positions, rows)
        return original(*args, **kwargs)

    setattr(model, name, guarded)


def rope_buffers(model):
    """Yield the image's RoPE buffers, with aliases resolved by named_modules."""
    for name, module in model.named_modules():
        cache = getattr(module, "cos_sin_cache", None)
        if cache is not None:
            yield name, cache


def _verify_tables(model, rows):
    import torch

    caches = [cache for _, cache in rope_buffers(model)]
    if not caches or any(cache.ndim != 2 or cache.shape[0] != rows or cache.dtype != torch.float32 for cache in caches):
        raise RuntimeError(f"Expected {rows}-row FP32 RoPE tables in {type(model).__name__}; check the vLLM image")


def install_rope_cache_cap():
    if os.environ.get("SPARK_ERGO_ROPE_CACHE_CAP") != "1":
        return

    from vllm.model_executor.models import qwen3_dflash
    from vllm.models.ergo import model as ergo
    from vllm.v1.worker.gpu_worker import Worker

    original = Worker.load_model
    if getattr(original, "_spark_ergo_rope_cache_cap", False):
        return

    @wraps(original)
    def load_model(worker, *args, **kwargs):
        cfg = worker.vllm_config
        model_config = cfg.model_config
        target_arch = model_config.hf_config
        spec = cfg.speculative_config
        if (target_arch.model_type != "ergo" or cfg.compilation_config.mode != 0
                or (spec is not None and spec.method != "dspark")):
            raise RuntimeError("RoPE cache cap requires Ergo, compilation mode 0 and either DSpark or no drafter")
        limit = model_config.max_model_len + rope_margin(
            lookahead=cfg.num_lookahead_tokens,
            prefill_lookahead=cfg.num_prefill_lookahead_tokens,
            verify_rows=cfg.uniform_decode_query_len,
        )
        target_rows = min(limit, target_arch.max_position_embeddings)
        draft_rows = min(limit, spec.draft_model_config.hf_config.max_position_embeddings) if spec else None

        # These image modules import get_rope directly. Override just their
        # allocation arguments while the worker constructs its models.
        target_factory, draft_factory = ergo.get_rope, qwen3_dflash.get_rope
        ergo.get_rope = capped_rope_factory(target_factory, target_rows)
        qwen3_dflash.get_rope = capped_rope_factory(draft_factory, draft_rows) if spec else draft_factory
        try:
            result = original(worker, *args, **kwargs)
        finally:
            ergo.get_rope, qwen3_dflash.get_rope = target_factory, draft_factory

        target = worker.get_model()
        _verify_tables(target, target_rows)
        _guard_method(target.model, "forward", "positions", target_rows)

        if spec is not None:
            draft = worker.get_draft_model()
            if draft is None:
                raise RuntimeError("RoPE cache cap could not find the loaded DSpark model")
            _verify_tables(draft, draft_rows)
            _guard_method(draft.model, "forward", "positions", draft_rows)
            # Context K/V uses a cached table pointer and bypasses forward.
            _guard_method(draft.model, "precompute_and_store_context_kv", "context_positions", draft_rows)
        return result

    load_model._spark_ergo_rope_cache_cap = True
    Worker.load_model = load_model
