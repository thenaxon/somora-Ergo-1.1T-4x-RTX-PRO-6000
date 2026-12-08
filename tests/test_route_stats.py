"""CPU contracts for routed expert diagnostics and static residency reports."""

import contextlib
from decimal import Decimal
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

from spark_ergo.config import REPO_ROOT, load_cluster_config
from spark_ergo.render import render_cluster_plan
from spark_ergo.vllm_plugin.route_stats import RouteStats

spec = importlib.util.spec_from_file_location("route_stats_report", REPO_ROOT / "scripts/route_stats_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def sample(epoch=0, sequence=0, hits=(8, 2, 1, 0), touches=(3, 2, 1, 0)):
    return {
        "schema_version": 1, "tp_rank": 0, "session": "session", "epoch": epoch,
        "sequence": sequence, "decode_max_rows": 64,
        "phases": {"decode": {"layer": {"calls": 3, "hits": hits, "touches": touches}}},
    }


class TestRouteStats(unittest.TestCase):
    def test_cpu_counting_wrap_and_reset(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is needed to exercise tensor counters on CPU")
        with tempfile.TemporaryDirectory() as tmp:
            collector = RouteStats(Path(tmp), "test")
            self.addCleanup(collector.close)
            try:
                def router(ids):
                    return "weights", ids

                counted = collector.wrap(router, "layer", 4)
                ids = torch.tensor([[0, 0, 1], [1, -1, 4]])
                self.assertIs(counted(ids)[1], ids)
                counted(torch.tensor([[0, 2]]))
                counted(torch.full((65, 1), 3))
                data = json.loads(collector.snapshot("test", reset=True).read_text())
                self.assertEqual(data["phases"]["decode"]["layer"], {
                    "calls": 2, "hits": [3, 2, 1, 0], "touches": [2, 1, 1, 0],
                })
                self.assertEqual(data["phases"]["prefill"]["layer"], {
                    "calls": 1, "hits": [0, 0, 0, 65], "touches": [0, 0, 0, 1],
                })
                counted(torch.tensor([[2]]))
                after = json.loads(collector.snapshot("test").read_text())
                self.assertEqual(after["epoch"], 1)
                self.assertEqual(after["phases"]["decode"]["layer"]["hits"], [0, 0, 1, 0])
            finally:
                collector.close()

    def test_control_file_dumps_and_resets_while_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            collector = RouteStats(path, "test")
            try:
                (path / "control").write_text("dump-reset warmup\n")
                output = path / "warmup.json"
                deadline = time.monotonic() + 4
                while not output.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(output.exists())
                self.assertEqual(json.loads(output.read_text())["epoch"], 0)
                self.assertEqual(json.loads(collector.snapshot("test").read_text())["epoch"], 1)
            finally:
                collector.close()
            self.assertEqual(len(list(path.glob("*-shutdown.json"))), 1)

    def test_residency_report_uses_training_masks_and_cold_touches(self):
        train = sample()
        held_out = sample(epoch=1, hits=(1, 1, 6, 2), touches=(1, 1, 3, 2))
        a, b = [report.combine([snap])["decode"] for snap in (train, held_out)]
        self.assertEqual(report.evaluate(a, a, Decimal("0.5")), (1 / 11, 1 / 3))
        self.assertEqual(report.evaluate(a, b, Decimal("0.5")), (0.8, 5 / 3))
        self.assertEqual(report.evaluate(a, b, Decimal("0.82")), (0.2, 2 / 3))
        newer = sample(sequence=1, hits=(9, 3, 1, 0))
        self.assertEqual(report.combine([train, newer]), report.combine([newer]))

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stdout:
            files = [Path(tmp) / name for name in ("train.json", "held-out.json")]
            for path, data in zip(files, (train, held_out)):
                path.write_text(json.dumps(data))
            self.assertEqual(report.main([*map(str, files), "--resident-325-500k", "0.5"]), 0)
            output = stdout.getvalue()
            self.assertIn("Held-out (training masks)", output)
            self.assertIn("top 50% by bytes: 20.00% route coverage", output)
            self.assertIn("325-500k at 50.0%: 80.00% misses, 1.67 distinct", output)

    def test_route_stats_render_forces_eager_only_when_enabled(self):
        cfg = load_cluster_config()
        name = "tp4-pcie-exl3-250-full-256k"
        (off,) = render_cluster_plan(cfg, {}, name)
        self.assertNotIn("--enforce-eager", off["argv"])
        self.assertIn('"cudagraph_mode":"FULL_DECODE_ONLY"', off["argv"][off["argv"].index("--compilation-config") + 1])
        cfg["profiles"][name]["route_stats"] = True
        cfg["profiles"][name]["route_stats_path"] = "/cache/alternate"
        (on,) = render_cluster_plan(cfg, {}, name)
        self.assertIn("--enforce-eager", on["argv"])
        self.assertIn("SPARK_ERGO_ROUTE_STATS=1", on["argv"])
        self.assertIn("SPARK_ERGO_ROUTE_STATS_PATH=/cache/alternate", on["argv"])
