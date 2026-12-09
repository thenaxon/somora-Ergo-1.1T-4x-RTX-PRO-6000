"""CPU checks for bounded decode warm-up scratch and startup controls."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_ergo.config import load_cluster_config
from spark_ergo.render import render_cluster_plan
from spark_ergo.vllm_plugin import decode_moe_sm121 as decode


class TestStartupTuning(unittest.TestCase):
    def test_eager_scratch_reuses_one_capacity_per_stream(self):
        allocate = lambda _, slots, hidden, inter, words: (object(), slots, hidden, inter, words)
        stream = SimpleNamespace(cuda_stream=42)
        other_stream = SimpleNamespace(cuda_stream=43)

        def scratch(slots, stream=stream):
            return decode._cached_workspace("cuda:0", stream, slots, 8192, 1024, 1281, 128)

        with patch.object(decode, "_allocate_workspace", side_effect=allocate) as allocations:
            with decode.temporary_eager_decode_workspaces():
                held = scratch(8)
                self.assertIs(scratch(128), held)
                self.assertIsNot(scratch(8, other_stream), held)
                self.assertIsNot(scratch(256), scratch(256))
                self.assertEqual(allocations.call_count, 4)
                with decode.temporary_eager_decode_workspaces():
                    self.assertIsNot(scratch(8), held)
                self.assertIs(scratch(8), held)
                decode.clear_decode_workspaces()
                self.assertIsNot(scratch(8), held)

    def test_compact_workspace_uses_verification_rows(self):
        cfg = load_cluster_config()
        profile = "tp4-pcie-exl3-250-full"
        options = cfg["profiles"][profile]
        options["max_num_seqs"] = 2
        (default,) = render_cluster_plan(cfg, {}, profile)
        self.assertFalse(any("SPARK_ERGO_DECODE_WORKSPACE_ROWS" in arg for arg in default["argv"]))
        options.update(compact_decode_workspace=True, trim_startup_scratch=True)
        (trial,) = render_cluster_plan(cfg, {}, profile)
        self.assertIn("SPARK_ERGO_DECODE_WORKSPACE_ROWS=16", trial["argv"])
        self.assertIn("SPARK_ERGO_TRIM_STARTUP_SCRATCH=1", trial["argv"])
        options["speculative_decoding"] = False
        (eager_draftless,) = render_cluster_plan(cfg, {}, profile)
        self.assertIn("SPARK_ERGO_DECODE_WORKSPACE_ROWS=2", eager_draftless["argv"])

    def test_host_embedding_requires_a_separate_trial_profile(self):
        cfg = load_cluster_config()
        (baseline,) = render_cluster_plan(cfg, {}, "tp4-pcie-exl3-250-full")
        (trial,) = render_cluster_plan(cfg, {}, "tp4-pcie-exl3-250-full-host-embed")
        self.assertNotIn("SPARK_ERGO_HOST_EMBEDDING=1", baseline["argv"])
        self.assertIn("SPARK_ERGO_HOST_EMBEDDING=1", trial["argv"])
        self.assertNotIn("--enforce-eager", trial["argv"])

    def test_embedding_aliases_preserve_draft_sharing_and_reject_a_tied_head(self):
        from spark_ergo.vllm_plugin.host_embedding import _embedding_aliases

        def weight(address):
            return SimpleNamespace(
                device="cuda:0", untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: address)
            )

        embedding = SimpleNamespace(weight=weight(1))
        draft_alias = SimpleNamespace(weight=weight(1))
        head = SimpleNamespace(parameters=lambda: [weight(2)])
        target = SimpleNamespace(lm_head=head, model=SimpleNamespace(embed_tokens=embedding))
        draft = SimpleNamespace(lm_head=head, model=SimpleNamespace(embed_tokens=embedding))
        self.assertEqual(_embedding_aliases(target, draft, embedding), [embedding])
        draft.model.embed_tokens = draft_alias
        self.assertEqual(_embedding_aliases(target, draft, embedding), [embedding, draft_alias])
        draft.lm_head = SimpleNamespace(parameters=lambda: [weight(1)])
        with self.assertRaisesRegex(RuntimeError, "independent of all output heads"):
            _embedding_aliases(target, draft, embedding)
