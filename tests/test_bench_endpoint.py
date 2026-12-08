"""OpenAI-compatible streaming fixtures for the endpoint benchmark."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from threading import Barrier, Thread
import unittest

from spark_ergo.cli import main as cli_main
from spark_ergo.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("bench_endpoint", REPO_ROOT / "scripts/bench_endpoint.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkServer(ThreadingHTTPServer):
    request_queue_size = 16


class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.arrivals.wait()
        rows = [
            {"choices": [{"text": "first"}]},
            {"choices": [{"text": "second", "finish_reason": "length"}]},
        ]
        if not (self.server.omit_usage and payload["prompt"].startswith("Request #0:")):
            rows.append({"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": payload["max_tokens"]}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for row in rows:
            self.wfile.write(f"data: {json.dumps(row)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class TestEndpointBenchmark(unittest.TestCase):
    def test_simultaneous_c4_and_c8_use_usage_and_mark_missing_counts(self):
        with BenchmarkServer(("127.0.0.1", 0), StreamHandler) as server:
            runner = Thread(target=server.serve_forever)
            runner.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                for concurrency, omit_usage in ((4, False), (8, False), (8, True)):
                    with self.subTest(concurrency=concurrency, omit_usage=omit_usage):
                        server.arrivals = Barrier(concurrency, timeout=5)
                        server.omit_usage = omit_usage
                        run = bench._bench_concurrency(
                            base_url, "test-model", concurrency, 512, timeout_s=10, ignore_eos=True,
                        )
                        self.assertEqual(len(run["requests"]), concurrency)
                        self.assertEqual(run["total_text_chunks"], concurrency * 2)
                        self.assertEqual(run["requests_without_completion_usage"], int(omit_usage))
                        self.assertEqual(run["total_completion_tokens"], None if omit_usage else concurrency * 512)
                        self.assertEqual(run["requests"][0]["finish_reason"], "length")
                        if omit_usage:
                            self.assertIsNone(run["aggregate_tok_s"])
                            self.assertEqual(run["requests"][0]["completion_count_source"], "text_chunks_only")
                        else:
                            self.assertGreater(run["aggregate_tok_s"], 0)
                            self.assertEqual(run["requests"][0]["completion_count_source"], "server_usage")
            finally:
                server.shutdown()
                runner.join()

    def test_render_fixed_speculation_depth(self):
        for depth in (0, 5, 8):
            with self.subTest(depth=depth), contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli_main([
                    "render", "--profile", "tp4-pcie-exl3-250-full-256k", "--json",
                    "--spec-tokens", str(depth),
                ]), 0)
                argv = json.loads(stdout.getvalue())[0]["argv"]
                if depth == 0:
                    self.assertNotIn("--speculative-config", argv)
                    self.assertFalse(any(":/dspark:ro" in arg for arg in argv))
                else:
                    config = json.loads(argv[argv.index("--speculative-config") + 1])
                    self.assertEqual(config["num_speculative_tokens"], depth)
                    self.assertEqual(config["model"], "/dspark")
        with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
            cli_main(["render", "--spec-tokens", "9"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("between 0 and 8", stderr.getvalue())
