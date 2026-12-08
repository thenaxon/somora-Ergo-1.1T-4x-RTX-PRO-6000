"""Opt-in vLLM memory tuning for the single-host Ergo recipe."""

import logging
import os
from functools import wraps
from importlib import import_module

LOG = logging.getLogger(__name__)
COMPACT_GROUP_WIDTH = 8


def compact_ergo_kv_groups(layer_configs, planner):
    """Build compact Ergo groups after vLLM has normalized physical pages."""
    if len(layer_configs) != 69 or len({lc.spec.page_size_bytes for lc in layer_configs.values()}) != 1:
        return None

    buckets = planner._bucket_layers(layer_configs)
    if sorted(map(len, buckets)) != [5, 16, 48]:
        return None
    for bucket in buckets:
        wanted_manager = planner.FullAttentionManager if len(bucket) == 16 else planner.SlidingWindowManager
        if not all(
            lc.is_draft == (len(bucket) == 5) and issubclass(lc.manager_cls, wanted_manager)
            for lc in bucket.values()
        ):
            return None

    # Eight is the smallest divisor of both target counts that can hold
    # the entire drafter. Its proposer shares one attention metadata group.
    groups = []
    for bucket in buckets:
        names = list(bucket)
        count = (len(names) + COMPACT_GROUP_WIDTH - 1) // COMPACT_GROUP_WIDTH
        for offset in range(count):
            groups.append(planner.KVCacheGroup.from_layers({
                name: bucket[name] for name in names[offset::count]
            }))
    return groups


def _unavailable(feature, error):
    message = f"{feature} unavailable on this vLLM build: {error}"
    if os.environ.get("SPARK_ERGO_MEMORY_TUNING_STRICT") == "1":
        raise RuntimeError(message) from error
    LOG.warning("%s. Using vLLM defaults.", message)


def _install_compact_grouping():
    try:
        planner = import_module("vllm.v1.core.kv_cache_planning")
        original = planner._get_kv_cache_groups_uniform_page_size
        hooks = (original, planner._bucket_layers, planner.KVCacheGroup.from_layers,
                 planner.FullAttentionManager, planner.SlidingWindowManager)
        if not all(callable(hook) for hook in hooks):
            raise TypeError("uniform-page grouping hooks are not callable")
    except (ImportError, AttributeError, TypeError) as exc:
        _unavailable("Compact Ergo KV grouping", exc)
        return
    if getattr(original, "_spark_ergo_compact", False):
        return

    @wraps(original)
    def group_uniform_pages(layer_configs):
        try:
            groups = compact_ergo_kv_groups(layer_configs, planner)
        except (AttributeError, TypeError) as exc:
            _unavailable("Compact Ergo KV grouping", exc)
            groups = None
        if groups is None:
            return original(layer_configs)
        LOG.info("Compact Ergo KV grouping: %s layers per group; %s tokens per block",
                 [len(group.layer_names) for group in groups],
                 [group.block_size for group in groups])
        return groups

    group_uniform_pages._spark_ergo_compact = True
    # Native packed/private-pool planning runs upstream of this fallback.
    planner._get_kv_cache_groups_uniform_page_size = group_uniform_pages


def _set_prompt_logprob_chunk_rows(chunk_rows):
    try:
        prompt_logprob = import_module("vllm.v1.worker.gpu.sample.prompt_logprob")
        current_rows = prompt_logprob.CHUNK_SIZE
        if type(current_rows) is not int or current_rows <= 0 or not callable(
            prompt_logprob.compute_prompt_logprobs_with_chunking
        ):
            raise TypeError("expected a positive prompt_logprob.CHUNK_SIZE and scoring function")
    except (ImportError, AttributeError, TypeError) as exc:
        _unavailable("Prompt-logprob chunk limit", exc)
        return

    # Both top-k and selected-token scoring read this module global. Keep
    # upstream's result allocation, three-tensor return, and separate top-k cap.
    prompt_logprob.CHUNK_SIZE = min(chunk_rows, current_rows)
    LOG.info("Ergo prompt-logprob chunk: at most %d rows", prompt_logprob.CHUNK_SIZE)


def install_memory_tuning():
    # UNVERIFIED(sm_120): GPU parity and allocator peak remain to be measured.
    if os.environ.get("SPARK_ERGO_COMPACT_KV_GROUPS") == "1":
        _install_compact_grouping()

    chunk_rows = int(os.environ.get("SPARK_ERGO_PROMPT_LOGPROB_CHUNK_ROWS", "0"))
    if chunk_rows < 0:
        raise ValueError("Prompt logprob chunk rows must be nonnegative")
    if chunk_rows:
        _set_prompt_logprob_chunk_rows(chunk_rows)
