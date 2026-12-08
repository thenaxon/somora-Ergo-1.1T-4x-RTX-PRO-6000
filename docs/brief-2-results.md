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
| Tuned 500k | `UNVERIFIED(sm_120)`. Capacity, quality and performance measurements pending. |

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

Use the [PCIe qualification checklist](pcie-port.md) for GPU follow-up.
Record the command, profile, image digest, hardware, commit and date with
each result. Repeat the 256k baseline to establish noise before attributing
TTFT and throughput changes to a control.
