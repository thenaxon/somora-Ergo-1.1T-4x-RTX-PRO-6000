#!/usr/bin/env python3
"""Reproducible OpenAI-compatible decode, concurrency, and prefill benchmark for spark-ergo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from threading import Barrier
import time
from typing import Any
import urllib.request
from uuid import uuid4



DEFAULT_DECODE_PROMPT = (
    "Write a clean, idiomatic C++20 lock-free ring buffer implementation "
    "with acquire/release atomics, bounded capacity, and a brief explanation "
    "of memory ordering choices.\n\n```cpp\n"
)


def _fetch_metrics(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if "spec_decode" in line or "generation_tokens_total" in line:
            m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+-]+)$", line.strip())
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def _stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int = 300,
    *,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    last_text_s: float | None = None
    finish_reason = None
    chunks = 0
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage.update(obj["usage"])
            choices = obj.get("choices") or []
            if choices:
                if choices[0].get("finish_reason") is not None:
                    finish_reason = choices[0]["finish_reason"]
                if choices[0].get("text"):
                    last_text_s = time.perf_counter() - t0
                    if ttft is None:
                        ttft = last_text_s
                    chunks += 1
    total_s = time.perf_counter() - t0
    comp_toks = usage.get("completion_tokens")
    prompt_toks = usage.get("prompt_tokens")
    decode_s = last_text_s - ttft if last_text_s is not None and ttft is not None else None
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "completion_count_source": "server_usage" if comp_toks is not None else "text_chunks_only",
        "text_chunks": chunks,
        "finish_reason": finish_reason,
        "ttft_s": ttft,
        "total_s": total_s,
        "e2e_tok_s": round(comp_toks / max(total_s, 1e-6), 2) if comp_toks is not None else None,
        # SSE may batch multiple tokens in the first chunk. This rate is an
        # estimate using server usage minus one token, not a per-token trace.
        "decode_tok_s": (
            round((comp_toks - 1) / decode_s, 2)
            if comp_toks is not None and comp_toks > 1 and decode_s else None
        ),
    }


def _bench_concurrency(
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    *,
    timeout_s: int = 300,
    ignore_eos: bool = False,
    prompt: str = DEFAULT_DECODE_PROMPT,
) -> dict[str, Any]:
    prompts = [f"Request #{i}: {prompt}" for i in range(concurrency)]
    m_before = _fetch_metrics(base_url)
    aligned_start = []
    barrier = Barrier(concurrency + 1, action=lambda: aligned_start.append(time.perf_counter()), timeout=30)

    def send(text: str):
        barrier.wait()
        return _stream_completion(base_url, model, text, max_tokens, timeout_s, ignore_eos=ignore_eos)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(send, text) for text in prompts]
        barrier.wait()
        results = [f.result() for f in futures]
        wall_s = time.perf_counter() - aligned_start[0]
    m_after = _fetch_metrics(base_url)

    token_counts = [r["completion_tokens"] for r in results]
    missing_usage = sum(count is None for count in token_counts)
    tot_comp = None if missing_usage else sum(token_counts)
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    rates = [r["decode_tok_s"] for r in results if r["decode_tok_s"] is not None]
    spec_delta = {
        key: round(m_after[key] - before, 2)
        for key, before in m_before.items()
        if "spec_decode" in key and key in m_after and m_after[key] >= before
    }

    return {
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "requests_without_completion_usage": missing_usage,
        "total_text_chunks": sum(r["text_chunks"] for r in results),
        "aggregate_tok_s": round(tot_comp / max(wall_s, 1e-6), 2) if tot_comp is not None else None,
        "mean_per_req_decode_tok_s": round(sum(rates) / len(rates), 2) if len(rates) == concurrency else None,
        "mean_ttft_s": round(sum(ttfts) / len(ttfts), 4) if len(ttfts) == concurrency else None,
        "spec_metrics_delta": spec_delta,
        "requests": results,
    }


def _bench_prefill(
    base_url: str,
    model: str,
    target_tokens: int,
    timeout_s: int = 300,
) -> dict[str, Any]:
    # Unique prefix prevents cross-run prefix-cache hits when measuring cold prefill.
    filler = "Systems telemetry packet check ring fabric latency bandwidth memory alignment. "
    approx_words = max(32, int(target_tokens * 0.72))
    unit_words = len(filler.split())
    reps = max(1, approx_words // unit_words)
    prompt = f"[cold-prefill-bench-id-{uuid4().hex}] " + (filler * reps) + "\nSummary:"
    res = _stream_completion(base_url, model, prompt, max_tokens=1, timeout_s=timeout_s)
    ptoks = res["prompt_tokens"]
    ttft = res["ttft_s"]
    prefill_tok_s = round(ptoks / ttft, 1) if ptoks is not None and ttft else None
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": ptoks,
        "prompt_count_source": "server_usage" if ptoks is not None else "unavailable",
        "ttft_s": res["ttft_s"],
        "prefill_tok_s": prefill_tok_s,
    }


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _sizes(value: str) -> list[int]:
    try:
        return [_positive(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers") from exc


def _revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _display(value: Any) -> Any:
    return "n/a" if value is None else value


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark spark-ergo decode and prefill throughput.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--decode-tokens", type=_positive, default=128)
    ap.add_argument("--decode-prompt", default=DEFAULT_DECODE_PROMPT)
    ap.add_argument("--ignore-eos", action="store_true", help="Ask vLLM to decode to the configured token budget")
    ap.add_argument("--skip-warmup", action="store_true", help="Omit the warmup request for route collection")
    ap.add_argument("--timeout-s", type=_positive, default=300, help="Per-request socket timeout")
    ap.add_argument("--concurrencies", type=_sizes, default="1,4,8")
    ap.add_argument("--prefills", type=_sizes, default="512,2048,8192")
    ap.add_argument("--profile", default=None, help="Serving profile for the result manifest")
    ap.add_argument("--hardware", default=None, help="Serving hardware for the result manifest")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    started = datetime.now(timezone.utc).isoformat()
    if not args.skip_warmup:
        _stream_completion(args.base_url, args.model, "Warmup: count 1 2 3 4 5.", 16, args.timeout_s)

    decode_runs = []
    for c in args.concurrencies:
        r = _bench_concurrency(
            args.base_url, args.model, c, args.decode_tokens,
            timeout_s=args.timeout_s, ignore_eos=args.ignore_eos, prompt=args.decode_prompt,
        )
        decode_runs.append(r)
        print(
            f"[decode c={c}] agg={_display(r['aggregate_tok_s'])} tok/s  "
            f"per_req={_display(r['mean_per_req_decode_tok_s'])} tok/s  "
            f"ttft={_display(r['mean_ttft_s'])}s  wall={r['wall_s']}s  "
            f"missing_usage={r['requests_without_completion_usage']}  spec={r['spec_metrics_delta']}",
            flush=True,
        )

    prefill_runs = []
    for p in args.prefills:
        r = _bench_prefill(args.base_url, args.model, p, args.timeout_s)
        prefill_runs.append(r)
        print(
            f"[prefill ~{p}] actual={_display(r['actual_prompt_tokens'])} toks  "
            f"ttft={_display(r['ttft_s'])}s  prefill={_display(r['prefill_tok_s'])} tok/s",
            flush=True,
        )

    report = {
        "model": args.model,
        "profile": args.profile,
        "hardware": args.hardware,
        "benchmark_commit": _revision(),
        "started_utc": started,
        "command": shlex.join([sys.executable, *sys.argv]),
        "decode": decode_runs,
        "prefill": prefill_runs,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
