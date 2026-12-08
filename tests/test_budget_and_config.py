"""Unit tests for spark-ergo configuration, KV math, and 4x DGX Spark memory budgets."""

from __future__ import annotations

import unittest

from spark_ergo.budget import (
    compute_ergo_kv_metrics,
    compute_ergo_param_breakdown,
    compute_profile_budget,
)
from spark_ergo.config import (
    load_cluster_config,
    load_upstreams_lock,
    validate_cluster_config,
)


class TestSparkErgoRecipe(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_cluster_config()
        self.lock = load_upstreams_lock()

    def test_cluster_config_validates_cleanly(self) -> None:
        self.assertEqual(validate_cluster_config(self.cfg), [])

    def test_upstreams_lock_has_core_sources(self) -> None:
        sources = self.lock["sources"]
        for key in ("ergo_mxfp4", "ergo_bf16", "ergo_dspark", "sparknet", "tilelang", "exl3_fast_quant"):
            self.assertIn(key, sources)

    def test_ergo_kv_cache_math_tp4_fp8(self) -> None:
        # 64 layers, global every 4 -> 16 global layers, 48 local layers (window=512).
        # 8 KV heads / TP4 = 2 KV heads/rank, head_dim = 128, FP8 = 1 byte.
        # Global bytes/tok/rank = 16 * 2 * 2 * 128 * 1 = 8192 bytes (8 KiB).
        # Local bytes/seq/rank = 48 * 512 * (2 * 2 * 128 * 1) = 12 MiB.
        global_b, local_mib = compute_ergo_kv_metrics(self.cfg["architecture"], tp_size=4, kv_dtype="fp8")
        self.assertEqual(global_b, 8192)
        self.assertAlmostEqual(local_mib, 12.0, places=6)

    def test_all_profiles_fit_112gib_container_limit(self) -> None:
        for name in self.cfg["profiles"]:
            if name.startswith("tp4-pcie-"):
                continue
            budget = compute_profile_budget(self.cfg, name)
            self.assertTrue(
                budget.fits_container_limit,
                f"Profile {name} exceeded 112 GiB container limit: used={budget.total_used_gib_per_rank:.2f} GiB",
            )
            self.assertGreaterEqual(budget.free_headroom_gib_per_rank, 1.0)

    def test_pcie_budget_keeps_vram_and_host_ram_separate(self) -> None:
        first = compute_profile_budget(self.cfg, "tp4-pcie-exl3-250")
        full = compute_profile_budget(self.cfg, "tp4-pcie-exl3-250-full")
        self.assertEqual(first.gpu_capacity_gib_per_rank, 95.6)
        self.assertEqual(first.host_ram_gib, 246)
        self.assertEqual(first.host_container_limit_gib, 224)
        self.assertEqual(first.drafter_gib_per_rank, 0)
        self.assertEqual(first.total_used_gib_per_rank * 1024, 91886)
        self.assertGreater(full.drafter_gib_per_rank, 0)
        self.assertEqual(first.kv_bytes_per_tok_per_rank, 32768)
        self.assertEqual(full.kv_bytes_per_tok_per_rank, 8192)
        self.assertGreaterEqual(full.full_1m_contexts_held * 1048576, 500000)
        self.cfg["pcie_host"]["gpu_memory_gib_per_rank"] = 80
        self.assertFalse(compute_profile_budget(self.cfg, first.profile).fits_container_limit)
        self.cfg["pcie_host"]["gpu_memory_gib_per_rank"] = 95.6
        self.cfg["pcie_host"]["container_memory_gib"] = 16
        self.assertFalse(compute_profile_budget(self.cfg, first.profile).fits_container_limit)

    def test_measured_hybrid_budget_and_500k_target(self) -> None:
        baseline = compute_profile_budget(self.cfg, "tp4-pcie-exl3-250-full-256k")
        self.assertAlmostEqual(baseline.minimum_kv_gib_per_rank, 2.59)
        self.assertAlmostEqual(baseline.total_used_gib_per_rank * 1024, 96548)
        self.assertTrue(baseline.fits_context)
        target_name = "tp4-pcie-exl3-250-full"
        target = compute_profile_budget(self.cfg, target_name)
        self.assertAlmostEqual(target.minimum_kv_gib_per_rank, 4.16)
        self.assertAlmostEqual(target.unpadded_kv_floor_gib_per_rank, 3.9834, places=3)
        self.assertTrue(target.fits_context)
        self.assertFalse(target.fits_container_limit)
        profile = self.cfg["profiles"][target_name]
        profile["environment"]["SPARK_ERGO_COMPACT_KV_GROUPS"] = "0"
        profile["kv_pool_gib_per_rank"] = 4.0
        stock = compute_profile_budget(self.cfg, target_name)
        self.assertAlmostEqual(stock.minimum_kv_gib_per_rank, 4.41)
        self.assertFalse(stock.fits_context)

    def test_compact_kv_groups_preserve_the_draft_group(self) -> None:
        from spark_ergo.vllm_plugin.memory_tuning import compact_ergo_kv_groups

        target = {**{f"g{i}": "global" for i in range(16)},
                  **{f"l{i}": "local" for i in range(48)}}
        self.assertIsNone(compact_ergo_kv_groups(target))
        draft = [f"d{i}" for i in range(5)]
        specs = {**target, **dict.fromkeys(draft, "draft")}
        groups = compact_ergo_kv_groups(specs)
        self.assertEqual([len(group) for group in groups], [8] * 8 + [5])
        self.assertEqual(groups[-1], draft)
        self.assertCountEqual([layer for group in groups for layer in group], specs.keys())

    def test_pcie_validation_requires_local_shards_and_consistent_kv(self) -> None:
        prof = self.cfg["profiles"]["tp4-pcie-exl3-250"]
        del prof["local_model_shards"]
        prof["kv_cache_memory_bytes"] = 1
        errors = validate_cluster_config(self.cfg)
        self.assertTrue(any("local TP shard root" in error for error in errors))
        self.assertTrue(any("must match kv_cache_memory_bytes" in error for error in errors))

    def test_ergo_param_breakdown_matches_hf_safetensors(self) -> None:
        params = compute_ergo_param_breakdown(self.cfg["architecture"])
        reported = self.cfg["architecture"]["reported_total_params"]
        rel_err = abs(params["total_params"] - reported) / reported
        self.assertLess(rel_err, 0.001)  # within 0.1% of 1,105,550,933,760
        self.assertAlmostEqual(params["active_params"] / 1e9, 54.76, delta=0.5)

    def test_250bpw_target_holds_multi_256k_bf16_contexts(self) -> None:
        budget = compute_profile_budget(self.cfg, "tp4-ring-exl3-250")
        self.assertEqual(budget.resident_expert_fraction, 1.0)
        self.assertAlmostEqual(budget.resident_weights_gib_per_rank, 90.75, places=2)
        self.assertGreaterEqual(budget.full_256k_contexts_held, 2.0)
        self.assertGreaterEqual(budget.free_headroom_gib_per_rank, 5.0)
        self.assertGreater(budget.raw_decode_roofline_tok_s, 25.0)

    def test_mxfp4_streaming_keeps_majority_experts_resident(self) -> None:
        budget = compute_profile_budget(self.cfg, "tp4-ring-mxfp4-stream")
        self.assertGreaterEqual(budget.resident_expert_fraction, 0.60)
        self.assertLess(budget.resident_expert_fraction, 1.0)
        self.assertGreaterEqual(budget.full_256k_contexts_held, 3.5)


if __name__ == "__main__":
    unittest.main()
