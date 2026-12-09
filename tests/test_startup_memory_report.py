"""CPU checks for per-rank startup memory attribution and phase hooks."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_ergo.config import load_cluster_config
from spark_ergo.render import render_cluster_plan
from spark_ergo.vllm_plugin import startup_memory_report as report


class Tensor:
    def __init__(self, address, size, device="cuda:0"):
        self.device = device
        self.storage = SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: size)

    def untyped_storage(self):
        return self.storage


def model(params=(), buffers=(), modules=()):
    return SimpleNamespace(
        named_parameters=lambda: params,
        named_buffers=lambda: buffers,
        named_modules=lambda: modules,
    )


class TestStartupMemoryReport(unittest.TestCase):
    def test_counts_shared_weights_and_views_once(self):
        embed = Tensor(100, 1024)
        head = Tensor(200, 768)
        view = Tensor(400, 4096)
        expert0 = Tensor(300, 2048)
        expert1 = Tensor(301, 2048)
        scales = Tensor(302, 32)
        mapped = Tensor(500, 8192)
        mapped._spark_ergo_pinned_embedding = Tensor(600, 8192, "cpu")
        target = model(
            params=[
                ("model.embed_tokens.weight", embed),
                ("lm_head.weight", head),
                ("model.layers.0.moe.up_trellis", expert0),
                ("model.layers.1.moe.up_trellis", expert1),
                ("mapped.weight", mapped),
            ],
            buffers=[("layers.0.kv_cache", view)],
            modules=[("model.layers.0.moe", SimpleNamespace(_exl3_up_ptrs=(scales,)))],
        )
        draft = model(params=[("embed.weight", embed), ("head.weight", head), ("mapped.weight", mapped)])
        runtime = {"runner.kv_caches": [view, Tensor(401, 4096)], "runner.cpu_buf": Tensor(700, 100000, "cpu")}
        cuda, host = report.named_storage_groups({"target": target, "drafter": draft}, runtime, "cuda:0", Tensor)
        self.assertEqual(cuda, {
            "target.model.embed_tokens.weight": 1024,
            "target.lm_head.weight": 768,
            "target.model.layers.*.moe.up_trellis": 4096,
            "target.layers.*.kv_cache": 4096,
            "target.model.layers.*.moe._exl3_up_ptrs": 32,
            "runner.kv_caches": 4096,
        })
        self.assertEqual(host, {"target.mapped.weight": 8192})

    def test_reports_success_and_original_warmup_failure(self):
        class Worker:
            def load_model(self, *, load_dummy_weights=False):
                return load_dummy_weights

            def warmup(self):
                raise RuntimeError("original CUDA OOM")

        with patch.object(report, "_try_report") as emit:
            report._wrap_phase(Worker, "load_model", "after_load")
            report._wrap_phase(Worker, "warmup", "after_warmup")
            report._wrap_phase(Worker, "load_model", "after_load")
            worker = Worker()
            self.assertTrue(worker.load_model(load_dummy_weights=True))
            with self.assertRaisesRegex(RuntimeError, "original CUDA OOM"):
                worker.warmup()
            self.assertEqual([call.args for call in emit.call_args_list], [
                (worker, "after_load"), (worker, "after_warmup_failed"),
            ])

    def test_report_is_opt_in_for_existing_profiles(self):
        cfg = load_cluster_config()
        profile = "tp4-pcie-exl3-250-full"
        (off,) = render_cluster_plan(cfg, {}, profile)
        self.assertNotIn("SPARK_ERGO_STARTUP_MEMORY_REPORT=1", off["argv"])
        cfg["profiles"][profile]["startup_memory_report"] = True
        (on,) = render_cluster_plan(cfg, {}, profile)
        self.assertIn("SPARK_ERGO_STARTUP_MEMORY_REPORT=1", on["argv"])
