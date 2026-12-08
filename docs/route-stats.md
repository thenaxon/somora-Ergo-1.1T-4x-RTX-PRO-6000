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
  --route-stats --bind-host 127.0.0.1 --restart-policy no \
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
route_dump dump-reset warmup
# Run the training workload to completion.
route_dump dump-reset train
# Run a disjoint held-out workload to completion.
route_dump dump held-out
python3 scripts/route_stats_report.py \
  "$run/route-stats/train.json" "$run/route-stats/held-out.json"
```

The first dump clears startup/profile/health-check routes. Periodic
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
