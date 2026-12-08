"""CPU contracts for the vLLM image's memory tuning hooks."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin import memory_tuning


class FullAttentionManager:
    pass


class SlidingWindowManager:
    pass


class DFlashSlidingWindowManager(SlidingWindowManager):
    pass


@dataclass(frozen=True)
class Spec:
    block_size: int
    page_size_bytes: int
    dcp_sharded: bool = False


@dataclass(frozen=True)
class ManagerConfig:
    manager_cls: type
    window: int = 0


@dataclass(frozen=True)
class LayerConfig:
    manager_config: ManagerConfig
    spec: Spec
    is_draft: bool = False

    @property
    def manager_cls(self):
        return self.manager_config.manager_cls


@dataclass
class KVCacheGroup:
    kv_cache_specs: dict
    manager_config: ManagerConfig
    block_size: int

    @classmethod
    def from_layers(cls, layers):
        first = next(iter(layers.values()))
        assert all(
            item.manager_config == first.manager_config
            and item.spec.block_size == first.spec.block_size
            and item.spec.dcp_sharded == first.spec.dcp_sharded
            for item in layers.values()
        )
        return cls({name: item.spec for name, item in layers.items()}, first.manager_config, first.spec.block_size)

    @property
    def layer_names(self):
        return list(self.kv_cache_specs)


def bucket_layers(layer_configs):
    buckets = {}
    for name, layer in layer_configs.items():
        key = layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded
        buckets.setdefault(key, {})[name] = layer
    return list(buckets.values())


def layers():
    full = LayerConfig(ManagerConfig(FullAttentionManager), Spec(128, 65536))
    local = LayerConfig(ManagerConfig(SlidingWindowManager, 512), Spec(128, 65536))
    draft = LayerConfig(ManagerConfig(DFlashSlidingWindowManager, 32768), Spec(64, 65536), is_draft=True)
    return {
        **dict.fromkeys((f"g{i}" for i in range(16)), full),
        **dict.fromkeys((f"l{i}" for i in range(48)), local),
        **dict.fromkeys((f"d{i}" for i in range(5)), draft),
    }


class TestMemoryTuning(unittest.TestCase):
    def setUp(self):
        self.stock = object()
        self.planner = SimpleNamespace(
            _get_kv_cache_groups_uniform_page_size=lambda layer_configs: self.stock,
            _bucket_layers=bucket_layers,
            KVCacheGroup=KVCacheGroup,
            FullAttentionManager=FullAttentionManager,
            SlidingWindowManager=SlidingWindowManager,
        )

    def test_compact_groups_keep_the_draft_block_table(self):
        configs = layers()
        groups = memory_tuning.compact_ergo_kv_groups(configs, self.planner)
        self.assertEqual([len(g.layer_names) for g in groups], [8] * 8 + [5])
        self.assertEqual(groups[-1].layer_names, [f"d{i}" for i in range(5)])
        self.assertEqual([g.block_size for g in groups], [128] * 8 + [64])
        self.assertCountEqual([name for g in groups for name in g.layer_names], configs.keys())
        for group in groups:
            for name, spec in group.kv_cache_specs.items():
                self.assertIs(spec, configs[name].spec)

    def test_install_targets_planning_fallback_and_preserves_other_geometries(self):
        with patch.dict("os.environ", {"SPARK_ERGO_COMPACT_KV_GROUPS": "1"}, clear=True):
            with patch.object(memory_tuning, "import_module", return_value=self.planner) as importer:
                memory_tuning.install_memory_tuning()
                hook = self.planner._get_kv_cache_groups_uniform_page_size
                memory_tuning.install_memory_tuning()
                self.assertIs(self.planner._get_kv_cache_groups_uniform_page_size, hook)
                importer.assert_called_with("vllm.v1.core.kv_cache_planning")
        configs = layers()
        self.assertEqual(len(hook(layer_configs=configs)), 9)
        self.assertIs(hook(layer_configs={}), self.stock)
        configs["d0"] = replace(configs["d0"], is_draft=False)
        self.assertIs(hook(layer_configs=configs), self.stock)
        configs["d0"] = replace(configs["d0"], spec=Spec(64, 32768), is_draft=True)
        self.assertIs(hook(layer_configs=configs), self.stock)

    def test_prompt_limit_preserves_upstream_callable(self):
        def score(prompt_token_ids, prompt_hidden_states, logits_fn, num_prompt_logprobs, logprobs_mode="raw_logprobs"):
            return prompt_token_ids, prompt_hidden_states, logits_fn

        scorer = SimpleNamespace(CHUNK_SIZE=1024, TOPK_MAX_ELEMENTS=64 << 20,
                                 compute_prompt_logprobs_with_chunking=score)
        env = {"SPARK_ERGO_PROMPT_LOGPROB_CHUNK_ROWS": "64"}
        with patch.dict("os.environ", env, clear=True), patch.object(memory_tuning, "import_module", return_value=scorer):
            memory_tuning.install_memory_tuning()
        self.assertEqual(scorer.CHUNK_SIZE, 64)
        self.assertEqual(scorer.TOPK_MAX_ELEMENTS, 64 << 20)
        self.assertIs(scorer.compute_prompt_logprobs_with_chunking, score)

    def test_missing_hooks_warn_or_fail_in_strict_mode(self):
        env = {"SPARK_ERGO_COMPACT_KV_GROUPS": "1", "SPARK_ERGO_PROMPT_LOGPROB_CHUNK_ROWS": "64"}
        with patch.dict("os.environ", env, clear=True), patch.object(
            memory_tuning, "import_module", return_value=SimpleNamespace(),
        ):
            with self.assertLogs(memory_tuning.LOG, level="WARNING") as logs:
                memory_tuning.install_memory_tuning()
            self.assertIn("Compact Ergo KV grouping", logs.output[0])
            self.assertIn("Prompt-logprob chunk limit", logs.output[1])
            with patch.dict("os.environ", {"SPARK_ERGO_MEMORY_TUNING_STRICT": "1"}):
                with self.assertRaisesRegex(RuntimeError, "Compact Ergo KV grouping unavailable"):
                    memory_tuning.install_memory_tuning()
