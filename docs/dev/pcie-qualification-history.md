# PCIe context and recipe qualification record

Date 2026-12-08. GPU measurements below are the supplied reference results
from four RTX PRO 6000 Blackwell cards (97,887 MiB each). The reference
command lines, image digest and measured commit were unavailable. Configuration
names identify the closest profiles in this checkout.

| Profile and experiment | Result |
| --- | --- |
| `tp4-pcie-exl3-250` first light | 5.5 min load, 91,886 MiB/card, 6/6 quality gate, 20 tok/s |
| `tp4-pcie-exl3-250-full-256k`, 2.8 GiB KV | 96,020 MiB/card after start, 96,548 MiB under load, 6/6 gate, 94–120 tok/s single decode, 139 tok/s for two, 1200–1700 tok/s prefill. A 247,597-token prompt answered correctly in 193 s. |
| Stock 500k, 4.0 GiB KV | Rejected by the engine's 4.41 GiB minimum. The stock minimum at 262,144 was 2.59 GiB. |
| Stock 500k, 4.5 GiB KV | Rejected after CUDA OOM during prompt-logprob vocab gather in warm-up. CUDA reported 94.90 of 94.97 GiB in use. |
| Tuned 500k | Compact KV initialized on `17ea734` with 505,343 available KV tokens and 1.01× reported capacity at 500k. Warm-up OOM blocked serving. Quality and throughput at 500k remain unverified. |

Local hardware was x86_64 AMD EPYC 7232P with no accessible CUDA device.
The starting commit was `4c7633a`. The pre-change
`python3 -m unittest discover -s tests -q` ran 182 tests with 62 skips
and one sandbox-denied loopback fixture. The Part A budget/config suite
passed all 11 tests. With loopback enabled,
`python3 -m unittest discover -s tests -v` on Part A commit `3bb3be8`
plus the Part B changes ran 186 tests, with 124 passes and 62 dependency or
GPU skips. This includes the live-doctor tokenizer fixture. Torch-dependent
sharder and CUDA parity cases still need the serving image.

A separate mount smoke test copied `test_grouped_prefill_fp8.py`,
`test_prefill_profiler.py` and `test_tp_moe.py` to a temporary directory.
Running `PYTHONPATH="$PWD" python3 -m unittest discover -s "$test_mount" -q`
from the checkout ran 37 tests with 14 passes and 23 skips.

Use the [PCIe qualification checklist](../pcie-port.md) for GPU follow-up.
Record the command, profile, image digest, hardware, commit and date with
each result. Repeat the 256k baseline to establish noise before attributing
TTFT and throughput changes to a control.

## Image planner compatibility follow-up

On 2026-12-09, the reported GPU launch at checkout `10ab488` failed in plugin
registration with image vLLM `0.1.dev26190+g7fd7b0f93.d20261201`. The plugin
looked for uniform-page grouping in `kv_cache_utils`, while this image
uses `kv_cache_planning`. No 500k serving measurements were produced.

Local verification on x86_64 AMD EPYC 7232P used
`python3 -m unittest discover -s tests -v` against `10ab488` with the
compatibility changes applied. It ran 195 tests with 132 passes and
63 skips. A separate CPU check exercised the copied planner's
`_bucket_layers` and `KVCacheGroup.from_layers` with synthetic layer
configs and confirmed eight 8-layer groups and one 5-layer draft group.
The [500k planner estimate](../pcie-port.md#hybrid-kv-cache) and the scoring
chunk limit remain GPU-unverified.

## 500k capture follow-up

The supplied GPU run used checkout `17ea734`, profile
`tp4-pcie-exl3-250-full`, and the four-card PCIe host. The rebuilt
image resolved eight 128-token groups and one 64-token group and
reported a 4.16 GiB configured KV pool. All four ranks failed in the
eager forward inside the decode capture loop. The standalone MoE
workspace allocation requested 20 MiB with only 18.19 MiB available
on the reported rank. CUDA capacity was 94.97 GiB, and the worker
reported 89.16 GiB for model load. The full command and image digest
were unavailable. This result verifies cache planning and allocation
only. A 500k request was never served.

On 2026-12-09, `python3 -m unittest discover -s tests -v` ran on the
x86_64 AMD EPYC 7232P development host at `a9eb0a3` plus the memory
report changes. It reported 140 passes and 63 skips. CPU tests cover
graph request-size rendering, eager workspace capacity and isolation,
embedding alias safeguards, and memory-report phases and storage
deduplication. No GPU tests were run for the new controls.
