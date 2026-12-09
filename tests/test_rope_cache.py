"""CPU checks for bounded rotary allocation and trial rendering."""

import contextlib
import io
import json
import math
import struct
from types import SimpleNamespace
import unittest

from spark_ergo.budget import compute_profile_budget
from spark_ergo.cli import main as cli_main
from spark_ergo.config import load_cluster_config
from spark_ergo.vllm_plugin import rope_cache
from spark_ergo.vllm_plugin.startup_memory_report import rotary_table_report

PROFILE = "tp4-pcie-exl3-250-full-rope-trial"


class TestRopeCache(unittest.TestCase):
    def test_factory_changes_only_row_count_and_preserves_prefix_bits(self):
        def factory(head_size, max_position, *, dtype, keep_cache_dtype, rope_parameters):
            self.assertEqual((dtype, keep_cache_dtype, rope_parameters), ("float32", True, {"rope_theta": 1e6}))
            frequencies = [rope_parameters["rope_theta"] ** (-i / head_size) for i in range(0, head_size, 2)]
            return [
                struct.pack(f"{head_size}f", *[
                    transform(pos * frequency)
                    for transform in (math.cos, math.sin) for frequency in frequencies
                ])
                for pos in range(max_position)
            ]

        options = dict(dtype="float32", keep_cache_dtype=True, rope_parameters={"rope_theta": 1e6})
        full = factory(16, 1024, **options)
        cap = 121 + rope_cache.rope_margin(lookahead=7, prefill_lookahead=1, verify_rows=8)
        limited = rope_cache.capped_rope_factory(factory, cap)
        self.assertEqual(limited(16, max_position=1024, **options), full[:129])
        self.assertEqual(limited(16, 32, **options), full[:32])
        self.assertEqual(options["rope_parameters"], {"rope_theta": 1e6})

    def test_cpu_position_guard_rejects_an_invalid_lookup(self):
        class Flag(int):
            def __and__(self, other):
                return Flag(super().__and__(other))

            def all(self):
                return bool(self)

        class Position(int):
            is_cuda = False

            def __ge__(self, other):
                return Flag(super().__ge__(other))

            def __lt__(self, other):
                return Flag(super().__lt__(other))

        core = SimpleNamespace(forward=lambda input_ids, positions: positions)
        rope_cache._guard_method(core, "forward", "positions", 129)
        self.assertEqual(core.forward(None, positions=Position(128)), 128)
        for pos in (-1, 129):
            with self.subTest(pos=pos), self.assertRaisesRegex(ValueError, "capped RoPE position outside"):
                core.forward(None, Position(pos))

    def test_factory_rejects_nondefault_frequencies(self):
        capped = rope_cache.capped_rope_factory(lambda *args, **kwargs: None, 10)
        with self.assertRaisesRegex(ValueError, "default rotary frequencies"):
            capped(128, 100, True, {"rope_type": "yarn"})

    def test_cpu_torch_prefix_bits_and_guard(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the image-style tensor calculation")

        def factory(head_size, max_position):
            # The same elementwise FP32 construction as the image's RotaryEmbedding.
            inverse = 1 / (1e6 ** (torch.arange(0, head_size, 2, dtype=torch.float32) / head_size))
            freqs = torch.einsum("i,j -> ij", torch.arange(max_position, dtype=torch.float32), inverse)
            return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

        full = factory(128, 1024)
        capped = rope_cache.capped_rope_factory(factory, 513)(128, 1024)
        self.assertTrue(torch.equal(full[:513].view(torch.int32), capped.view(torch.int32)))

        core = SimpleNamespace(forward=lambda input_ids, positions: capped[positions])
        rope_cache._guard_method(core, "forward", "positions", 513)
        self.assertTrue(torch.equal(core.forward(None, positions=torch.tensor([512])), full[512:513]))
        for pos in (-1, 513):
            with self.subTest(pos=pos), self.assertRaisesRegex(ValueError, "capped RoPE position outside"):
                core.forward(None, torch.tensor([pos]))

    def test_budget_anchors_to_measured_driver_and_keeps_context(self):
        cfg = load_cluster_config()
        budget = compute_profile_budget(cfg, PROFILE)
        self.assertEqual(budget.startup_reference_mib_per_rank, 94880)
        self.assertEqual(budget.rope_cache_bytes_per_rank, 2 * 500008 * 128 * 4)
        self.assertEqual(budget.rope_cache_savings_bytes_per_rank, 561733632)
        self.assertAlmostEqual(budget.total_used_gib_per_rank, 94880 / 1024 - 561733632 / 2**30)
        self.assertTrue(budget.fits_context)
        cfg["profiles"][PROFILE]["max_num_batched_tokens"] = 1024
        self.assertEqual(compute_profile_budget(cfg, PROFILE).minimum_kv_gib_per_rank * 1024, 4243.5)
        cfg["profiles"][PROFILE]["rope_cache_cap"] = False
        self.assertAlmostEqual(compute_profile_budget(cfg, PROFILE).total_used_gib_per_rank, 94880 / 1024)

    def test_trial_render_overrides_scheduler_and_moe_chunks_independently(self):
        def render(profile, *extra):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli_main(["render", "--profile", profile, "--json", *extra]), 0)
            return json.loads(stdout.getvalue())[0]["argv"]

        trial = render(PROFILE, "--max-num-seqs", "8", "--decode-graph-sizes", "1,2,4,8",
                       "--max-num-batched-tokens", "1024", "--moe-chunk-tokens", "512")
        self.assertIn("SPARK_ERGO_ROPE_CACHE_CAP=1", trial)
        self.assertIn("SPARK_ERGO_HOST_EMBEDDING=1", trial)
        self.assertIn("SPARK_ERGO_COMPACT_KV_GROUPS=1", trial)
        self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=512", trial)
        self.assertEqual(trial[trial.index("--max-model-len") + 1], "500000")
        self.assertEqual(trial[trial.index("--max-num-batched-tokens") + 1], "1024")
        self.assertEqual(trial[trial.index("--max-num-seqs") + 1], "8")
        self.assertIn("SPARK_ERGO_ROPE_CACHE_CAP=0", render(PROFILE, "--no-rope-cache-cap"))
        self.assertNotIn("SPARK_ERGO_ROPE_CACHE_CAP=1", render("tp4-pcie-exl3-250-full"))
        self.assertIn("SPARK_ERGO_ROPE_CACHE_CAP=1", render("tp4-pcie-exl3-250-full", "--rope-cache-cap"))

    def test_recommended_render_matches_measured_trial_and_allows_overrides(self):
        def render(profile, *extra):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli_main(["render", "--profile", profile, "--json", *extra]), 0)
            return json.loads(stdout.getvalue())[0]["argv"]

        name = "tp4-pcie-exl3-250-500k"
        trial = render(PROFILE, "--max-num-seqs", "8", "--decode-graph-sizes", "1,2,4,8",
                       "--max-num-batched-tokens", "1024", "--moe-chunk-tokens", "1024")
        recommended = render(name)
        trial[trial.index(f"SPARK_ERGO_PROFILE={PROFILE}")] = f"SPARK_ERGO_PROFILE={name}"
        model_arg = trial.index("--served-model-name") + 1
        self.assertEqual(trial[model_arg], f"amazon-ergo-{PROFILE}")
        self.assertEqual(recommended[model_arg], f"amazon-ergo-{name}")
        trial[model_arg] = recommended[model_arg]
        self.assertEqual(recommended, trial)
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", recommended)
        self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=1024", recommended)
        compilation = json.loads(recommended[recommended.index("--compilation-config") + 1])
        self.assertEqual(compilation["decode_cudagraph_capture_request_sizes"], [1, 2, 4, 8])
        spec = json.loads(recommended[recommended.index("--speculative-config") + 1])
        self.assertEqual(spec["num_speculative_tokens"], 7)
        override = render(name, "--max-num-seqs", "2", "--decode-graph-sizes", "1",
                          "--max-num-batched-tokens", "512", "--moe-chunk-tokens", "256",
                          "--spec-tokens", "5", "--no-rope-cache-cap")
        self.assertIn("SPARK_ERGO_ROPE_CACHE_CAP=0", override)
        self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=256", override)
        self.assertEqual(override[override.index("--max-num-batched-tokens") + 1], "512")
        self.assertEqual(override[override.index("--max-num-seqs") + 1], "2")
        compilation = json.loads(override[override.index("--compilation-config") + 1])
        self.assertEqual(compilation["decode_cudagraph_capture_request_sizes"], [1])
        spec = json.loads(override[override.index("--speculative-config") + 1])
        self.assertEqual(spec["num_speculative_tokens"], 5)

    def test_recommended_budget_exposes_gpu_observations(self):
        budget = compute_profile_budget(load_cluster_config(), "tp4-pcie-exl3-250-500k")
        measured = budget.gpu_measurements
        self.assertEqual(measured["startup_mib_per_rank_at_2_seqs_512"]["capped"], 94404)
        self.assertEqual(measured["successful_sweep"][-1]["loaded_mib_per_rank"], 95420)
        self.assertEqual(measured["failed_startup"]["chunk_tokens"], 2048)
        self.assertTrue(budget.fits_context)

    def test_memory_report_deduplicates_rotary_tables(self):
        def cache(address):
            storage = SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: 500008 * 128 * 4)
            return SimpleNamespace(
                device="cuda:0", shape=(500008, 128), dtype="torch.float32",
                untyped_storage=lambda: storage,
            )

        def model(table):
            return SimpleNamespace(named_modules=lambda: [
                ("layers.0.rotary_emb", SimpleNamespace(cos_sin_cache=table)),
                ("layers.1.rotary_emb", SimpleNamespace(cos_sin_cache=table)),
            ])

        report = rotary_table_report({"target": model(cache(1)), "drafter": model(cache(2))}, "cuda:0")
        self.assertEqual([table["rows"] for table in report], [500008, 500008])
        self.assertEqual(sum(table["bytes"] for table in report), 2 * 500008 * 128 * 4)
