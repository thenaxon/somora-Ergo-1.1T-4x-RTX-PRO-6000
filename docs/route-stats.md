# Route statistics on the PCIe host

`UNVERIFIED(sm_120)` · `UNVERIFIED(sm_121)`

The EXL3 route diagnostics are disabled by default. Enable them with
`render --route-stats`, with `"route_stats": true` in an EXL3 profile, or
with `SPARK_ERGO_ROUTE_STATS=1` and `--enforce-eager` for direct vLLM
launches. The output directory defaults to `/cache/route-stats`. Override
it with `route_stats_path` or `SPARK_ERGO_ROUTE_STATS_PATH`. Give each
engine process group its own directory.

The eager diagnostic counts on TP rank zero. TP peers receive the same
input after reduction and use the same replicated router and bias, so
counting each peer would duplicate the route traffic. The hook runs
after top-k routing and before the standalone decode, MGEMM, grouped
prefill and optional FP8 paths diverge. Counters stay on the GPU until
snapshotting. Each router invocation counts one call, including each
separately routed chunk or microchunk. A call of 1–64 rows is classified
as decode and a larger call as prefill. This heuristic can include short
prefill tails and mixed scheduler calls as decode. Speculative verify
rows count even if the draft tokens are later rejected. The router
does not receive vLLM's valid-row metadata here, so any scheduler-level
padding in its input also counts. MoE-internal padding applied after
routing does not count.

The renderer forces eager and the worker rejects a graph-enabled route
diagnostic. Eager MGEMM is observable where selected. Capture-only
dispatch, graph padding and replay cannot be measured by this diagnostic.
Run throughput measurements with the counters disabled, and compare the
quality gate and routing behavior against an eager control at the same
configuration. Compare eager and graph output separately. Disable
prefix reuse or use unique prefixes for cold route workloads.

## Collect two independent workloads

Build the image from the checkout for the target GPU and use an isolated
test window with the cards and port available. The recipe uses model paths
from the chosen profile. Run from the repository root:

```bash
run=$(mktemp -d "$PWD/route-run.XXXXXX")
mkdir -p "$run/route-stats"
./bin/spark-ergo render --profile tp4-pcie-exl3-250-full-256k \
  --route-stats --spec-tokens 7 --bind-host 127.0.0.1 --restart-policy no \
  --cache-dir "$run" > "$run/launch.sh"
bash -e "$run/launch.sh"
```

Wait for the API to become ready. Issue one command at a time between
workloads, and wait for its labeled JSON file. The atomic rename
prevents partial reads by the polling worker.

```bash
route_dump() {
  printf '%s %s\n' "$1" "$2" > "$run/route-stats/.control.tmp"
  mv "$run/route-stats/.control.tmp" "$run/route-stats/control"
  timeout 30 bash -c 'until test -s "$1"; do sleep 0.2; done' \
    _ "$run/route-stats/$2.json"
}
```

Begin with `route_dump dump-reset warmup` to clear startup/profile/health-check routes.
Use `route_dump dump-reset train` after the training workload and
`route_dump dump held-out` after the held-out workload. Periodic
snapshots are written every 60 s and cleanup attempts a final snapshot
during orderly process exit. Use an explicit dump before container
teardown, since a forced worker exit or SIGKILL can bypass Python
cleanup. `dump-reset` writes the outgoing epoch and starts a fresh one.
Choose new labels for subsequent runs. Diagnostic dumps can pause
routing updates while the device counters are copied.

One file gives an in-sample report. Two files give train and held-out
scores using masks fit on the first file. More files, or two with
`--aggregate`, combine independent sessions/epochs and keep only the
latest cumulative snapshot per epoch. Resident fractions default to
82% for 3.08 bpw and 78% for 3.25 bpw at either context. Use
`--resident-308-256k`, `--resident-325-256k`, `--resident-308-500k`
and `--resident-325-500k` to enter the available expert byte shares after
reserving KV and scratch. The 500k defaults are comparison points, not
evidence of fit. Each uniform expert slice is assumed equal-sized
within its layer. Layers select whole experts in descending route-hit
order, and mean cold touches uses all recorded layer calls as its
denominator. Phase-specific rankings show separate potential masks.
A production mask shared across phases requires a combined policy.

## Endpoint smoke workloads and fixed-K sweep

The following example is a smoke test for the counter workflow. For a
resident-set study, replace the synthetic workload with representative,
disjoint train and held-out traces that include long prefill and C1/C4/C8
decode. Run these commands after the `route_dump` function above is defined:

```bash
profile=tp4-pcie-exl3-250-full-256k
bench_route() {
  python3 scripts/bench_endpoint.py --base-url http://127.0.0.1:8000 \
    --model "amazon-ergo-$profile" --profile "$profile" \
    --hardware "4x RTX PRO 6000 Blackwell" --concurrencies 1,4,8 \
    --decode-tokens 512 --ignore-eos --skip-warmup --prefills 2048,8192 \
    --decode-prompt "$2" --output "$run/$1-bench.json"
}
route_dump dump-reset warmup
bench_route train "Implement and explain a bounded queue in C++20."
route_dump dump-reset train
bench_route held-out "Write a museum guide to the history of optical instruments."
route_dump dump held-out
python3 scripts/route_stats_report.py \
  "$run/route-stats/train.json" "$run/route-stats/held-out.json"
```

For throughput, omit `--route-stats` and render a separate launch for
each fixed K. For example, render K=5 as follows:

```bash
./bin/spark-ergo render --profile tp4-pcie-exl3-250-full-256k \
  --spec-tokens 5 --bind-host 127.0.0.1 --restart-policy no \
  --cache-dir "$run" > "$run/k5-launch.sh"
```

Valid explicit depths are 0–8 for the configured Ergo drafter. Depth 0
disables speculation and omits the draft mount. Use the same context,
prompts and decode token cap across the sweep, and launch each setting
only in a free test window. The benchmark opens C4 and C8 streams from a
common barrier. It records server usage and marks text-chunk-only results
with unavailable token throughput. Per-request decode rate uses the span
between first and last text events and subtracts one token from usage.
This is an estimate when a single SSE event contains multiple tokens.

## Local verification

On 2026-12-08, `python3 -m unittest discover -s tests -v` ran on an
x86_64 AMD EPYC 7232P against Part A (`f76d0fd`) with the benchmark
changes applied. The run had 129 passes and 63 skips. It exercised
control-file reset, report math and held-out selection, and concurrent
C4/C8 streaming on loopback. The CPU tensor-counting test skipped because
PyTorch was unavailable. The PCIe route and benchmark measurements above
remain pending.
