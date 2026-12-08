"""Opt-in vLLM memory tuning for the single-host Ergo recipe."""

import os
from collections import defaultdict


def compact_ergo_kv_groups(specs):
    """Use eight-layer groups for Ergo with a single five-layer draft group."""
    layers_by_spec = defaultdict(list)
    for name, spec in specs.items():
        layers_by_spec[spec].append(name)
    if sorted(map(len, layers_by_spec.values())) != [5, 16, 48]:
        return None

    # Eight is the smallest divisor of both target counts that can hold
    # the entire drafter. Its proposer shares one attention metadata group.
    groups = []
    for layers in layers_by_spec.values():
        count = (len(layers) + 7) // 8
        groups.extend(layers[offset::count] for offset in range(count))
    return groups


def install_memory_tuning():
    # UNVERIFIED(sm_120): qualify against the vLLM version in the serving image.
    if os.environ.get("SPARK_ERGO_COMPACT_KV_GROUPS") == "1":
        from vllm.v1.core import kv_cache_utils

        # Preserve spec merging, page normalization and the scheduler's block
        # manager. Only replace the uniform-page padding heuristic.
        original_grouping = getattr(kv_cache_utils, "_get_kv_cache_groups_uniform_page_size", None)
        create_groups = getattr(kv_cache_utils, "create_kv_cache_group_specs", None)
        if original_grouping is None or create_groups is None:
            raise RuntimeError("This vLLM build does not expose the uniform-page KV grouping hooks")

        def group_uniform_pages(kv_cache_spec):
            groups = compact_ergo_kv_groups(kv_cache_spec)
            if groups is None:
                return original_grouping(kv_cache_spec)
            return create_groups(kv_cache_spec, groups)

        kv_cache_utils._get_kv_cache_groups_uniform_page_size = group_uniform_pages

    chunk_rows = int(os.environ.get("SPARK_ERGO_PROMPT_LOGPROB_CHUNK_ROWS", "0"))
    if chunk_rows:
        from vllm.v1.worker.gpu.sample import prompt_logprob

        import torch

        if chunk_rows < 0:
            raise ValueError("Prompt logprob chunk rows must be positive")
        original = prompt_logprob.compute_prompt_logprobs_with_chunking

        def bounded(prompt_token_ids, prompt_hidden_states, *args, **kwargs):
            if prompt_token_ids.shape[0] <= chunk_rows:
                return original(prompt_token_ids, prompt_hidden_states, *args, **kwargs)
            results = [
                original(prompt_token_ids[start : start + chunk_rows],
                         prompt_hidden_states[start : start + chunk_rows], *args, **kwargs)
                for start in range(0, prompt_token_ids.shape[0], chunk_rows)
            ]
            return tuple(torch.cat(parts, dim=0) for parts in zip(*results))

        prompt_logprob.compute_prompt_logprobs_with_chunking = bounded
