# somora-Ergo-1.1T-4x-RTX-PRO-6000

![Amazon Ergo 1.1T on 4× RTX PRO 6000 — 500k context, one box](.github/image.webp)

**Release v1.1**

This recipe serves Amazon Ergo 1.1T on four RTX PRO 6000 Blackwell cards in one x86-64 Linux host. It pairs Mia's 2.50 bpw EXL3 target weights with HawkBearPig's 4-bit DSpark draft through vLLM's OpenAI-compatible API. The release profile configures 500,000 total tokens per request and eight sequence slots. The v1.1 qualification retrieved the exact needles at 250,000 and 480,000 prompt tokens.

v1.1 backports Mike Hjazeen's [DSpark prefix-cache fix](https://github.com/mjjjjaazing/spark-ergo/commit/73cb08f) from spark-ergo to this recipe's shared PCIe KV pool. The base remains spark-ergo `f207fcb`. The new profile enables 8,192-token prefix retention and cache-backed draft blocks with the released decode RS threshold of 16.

| PCIe qualification | v1.0 | v1.1 recipe |
| --- | ---: | ---: |
| First-probe cache hits after cold 40,960 and 106,496-token requests | 0% | 85.66% at both lengths |
| First-probe latency | ~17.0 s | ~2.57 s |
| Fixed-history 250k decode, two captures per arm | 142.86 tok/s | 142.61 tok/s |
| Fixed-history 250k accepted draft tokens per step | 5.119 | 5.119 |
| Task quality, deterministic replay | 6/6, zero differences | 6/6, zero differences |

![First follow-up after a long prompt: 17.0 s on v1.0, 2.6 s on v1.1; other metrics unchanged](docs/v11-prefix-cache.png)

The 480k pressure probe had zero prefix hits on both recipes. The fixed-history decode control matched output hashes across all four captures. See the [changelog](CHANGELOG.md). Historical performance charts below are v1.0 measurements.

## Hardware and OS

- Four NVIDIA RTX PRO 6000 Blackwell Max-Q cards with 96 GB each on PCIe, without NVLink. The launcher checks for four compute capability 12.0 GPUs and requires at least 94 GiB free per card by default.
- x86-64 Linux with the NVIDIA driver, Docker Engine and NVIDIA Container Toolkit. Install Bash, Python 3, curl, the Hugging Face `hf` CLI and Docker Buildx if using build limits.
- At least 192 GiB of installed host RAM is recommended and checked by default. The release container has a 224 GiB memory cap.
- Budget about 750 GiB for a fresh default install. The raw target and draft take about 365 GiB and the TP4 expert slices add about 316 GiB. An install that needs to build shards in separate bind mounts can also need about 48 GiB per rank for dense copies. The launcher checks free space for missing artifacts on their destination filesystems. Docker image and build-cache space is separate. [Disk layout and memory accounting](docs/pcie-port.md#load-and-memory-accounting)

## Quick start

Sign in with `hf auth login` and accept the Amazon Ergo weight license on Hugging Face. Use a writable model directory. [Amazon Ergo on Hugging Face](https://huggingface.co/Amazon-FMR/Ergo)

```bash
MODEL_ROOT="$HOME/models" ./start.sh
```

To persist overrides, copy `.env.example` to `.env` and edit it before starting. The launcher downloads the pinned packs and the missing SentencePiece file, builds the serving image, prepares four shards inside that image, and starts `tp4-pcie-exl3-250-500k-v11`. Set `PROFILE=tp4-pcie-exl3-250-500k` to select the v1.0 profile. It waits for readiness and runs the six-task quality gate.

First start including build and sharding took about 75 minutes on our test host with the packs already staged. Later starts reuse the weights, image, and shards under the same model root and image tag. [Live launcher test](docs/pcie-port.md#release-launcher-qualification)

Thinking is on by default. Give Ergo 4,096 output tokens so the reasoning has room to finish before the visible answer.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"amazon-ergo","messages":[{"role":"user","content":"Explain PCIe peer-to-peer in three sentences."}],"max_tokens":4096}'
```

For a short answer with thinking off, set `chat_template_kwargs.enable_thinking` to `false`.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"amazon-ergo","messages":[{"role":"user","content":"Explain PCIe peer-to-peer in three sentences."}],"max_tokens":512,"chat_template_kwargs":{"enable_thinking":false}}'
```

```bash
DRY_RUN=1 ./start.sh  # Print the commands and rendered Docker launch
./start.sh status
./start.sh restart
./stop.sh
```

Use the same `MODEL_ROOT` for start, restart and stop. Restart applies changed serving settings and replaces the container owned by the launcher. Choose a new `IMAGE` tag to build with changed build settings.

### Reuse existing model files

Use absolute paths to existing checkpoints and shards, or provide
only the overrides you need:

```bash
MODEL_ROOT=/models/ergo-state \
TARGET_DIR=/models/checkpoints/ergo \
DRAFT_DIR=/models/checkpoints/ergo-draft \
SHARDS_DIR=/models/serving/ergo-tp4 \
./start.sh
```

The launcher keeps its state under `MODEL_ROOT`. It reuses explicitly
supplied packs with a nonempty `config.json` and warns when it cannot
verify the revision. A readable `.spark-ergo-revision` in an explicit
pack is checked against the pinned revision. For packs managed at the
default paths it continues to use the download receipts under
`MODEL_ROOT/.spark-ergo-release`. Existing shards need a nonempty
`config.json`, matching TP4 metadata and a readable, nonempty
`tokenizer.model` on all four ranks. If all four are ready, the raw
target and its tokenizer are unnecessary. Serving mounts the shards
and draft read-only. Sharding writes only the missing ranks into
`SHARDS_DIR`. The default layout allows hardlinks. Separate bind
mounts can copy dense files even on the same filesystem.

## Performance

We used the same weights and upstream `scripts/bench_endpoint.py` with 128 decode tokens, concurrency 1/2/4/8, and unique-prefix cold prefill, with three runs per setting. Concurrent decode reached 2.5–3.3× and cold prefill reached 1.4–1.7× the published 4× DGX Spark values. At concurrency 2, one request started about 0.5 s late, so aggregate throughput was barely above concurrency 1. The chart reports the measured result. [Upstream README](https://github.com/mjjjjaazing/spark-ergo#verified-4-dgx-spark-performance-tp4-ring-exl3-250), [raw comparison data](bench/compare-upstream-20261209/)

![Concurrent decode and cold prefill on four RTX PRO 6000 cards and four DGX Sparks](docs/benchmarks-vs-4x-spark.png)

### Detailed measurements

![Measured single-stream decode, concurrency, long-prompt TTFT and loaded VRAM](docs/benchmarks-4x-rtx-pro-6000.png)

The speed tests ran on December 9, 2026, through the LiteLLM `ergo-500k` route and directly against vLLM. The chart uses the direct route for decode. Per-request decode divides completion tokens by time after the first token. Aggregate throughput divides total completion tokens by elapsed time for the whole batch. Tables show medians where there are repeats. [LiteLLM data](bench/speedtest-20261209.json), [direct vLLM data](bench/release-direct-20261209.json)

### Single stream by task

| Task | Thinking | Direct decode (tok/s) | Direct TTFT (s) | LiteLLM decode (tok/s) | LiteLLM TTFT (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Python | On | 120.0 | 0.73 | 121.3 | 0.70 |
| HTML | On | 90.8 | 0.71 | 95.6 | 0.69 |
| Prose | On | 71.4 | 0.68 | 70.4 | 0.67 |
| Python | Off | 173.9 | 0.73 | 178.7 | 0.71 |
| Prose | Off | 77.9 | 0.70 | 74.0 | 0.67 |

Five runs per direct measurement and three per LiteLLM measurement.

### Concurrent requests

Python generation with thinking off. The output cap was 4,000 tokens at concurrency 1 and 2,000 at concurrency 2, 4 and 8.

| Concurrent requests | Direct per request (tok/s) | Direct aggregate (tok/s) | Direct TTFT (s) | LiteLLM per request (tok/s) | LiteLLM aggregate (tok/s) | LiteLLM TTFT (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 173.9 | 154.5 | 0.73 | 178.7 | 163.9 | 0.71 |
| 2 | 131.8 | 228.4 | 0.22 | 124.0 | 228.8 | 0.64 |
| 4 | 93.7 | 316.0 | 0.29 | 93.5 | 306.4 | 0.63 |
| 8 | 66.3 | 438.9 | 0.44 | 66.5 | 415.2 | 1.11 |

Five runs per direct measurement. LiteLLM used three runs at concurrency 1 and two runs at each higher concurrency.

The direct PCIe sweep also recorded three K=7 decode repeats at each concurrency. The recorded rates at C1 were 165 / 157 / 154 tok/s. Aggregate rates were 177 / 219 / 203 at C2, 289 / 289 / 286 at C4 and 405 / 330 / 348 at C8. The 8,000-token code test measured 105 / 119 / 90 tok/s. [Direct sweep data](bench/pcie-sweep-20261209.json)

### Prefill and long prompts

Each row is a single run. TTFT includes prefill and serving overhead. The last column divides prompt length by TTFT and represents the effective rate seen by the client. The direct sweep recorded about 1,760 prefill tok/s on an approximately 8k prompt with the release settings. [PCIe sweep and test conditions](docs/pcie-port.md#recommended-500k-profile)

| Prompt tokens | Route | TTFT (s) | Prompt tokens / TTFT (tok/s) |
| ---: | --- | ---: | ---: |
| 8,881 | LiteLLM | 5.18 | 1,714 |
| 36,062 | LiteLLM | 21.44 | 1,682 |
| 147,432 | LiteLLM | 98.64 | 1,495 |
| 247,597 | Direct vLLM | 197 | 1,257 |
| 298,638 | Direct vLLM | 236.09 | 1,265 |
| 481,556 | Direct vLLM | 469 | 1,027 |

The direct speed test also recorded TTFT of 0.13 s at 8,881 tokens (three runs), 0.71 s at 36,062 tokens (three runs) and 0.74 s at 147,432 tokens (one run). Those prompts could reuse cached prefixes, so these points characterize observed endpoint latency and are excluded from the prefill comparison.

### VRAM per card

The direct sweep measured each point once. The image was rebuilt from `897ff6b`. Each successful configuration passed the 6/6 quality gate and answered the long retrieval prompts correctly. [Sweep and quality results](docs/pcie-port.md#recommended-500k-profile)

| Sequence slots | Scheduler and MoE chunk | Loaded MiB/card |
| ---: | ---: | ---: |
| 2 | 512 | 94,674 |
| 2 | 1024 | 94,962 |
| 4 | 512 | 94,872 |
| 4 | 1024 | 95,218 |
| 8 | 512 | 95,168 |
| 8 | 1024 | 95,420 |

Regenerate the detailed chart with `python3 scripts/plot_release_benchmarks.py` in a Python environment with Matplotlib.

## Context and KV cache

The 500,000-token context limit includes input, conversation history and generated output. Eight active sequences share a 4.15625 GiB KV pool per card. The target stores its cache in FP8 and the draft uses BF16 pages in the same pool. Global attention layers keep the history, and local attention layers keep a sliding window. Compact KV grouping fits more live cache into the pool by cutting unused space in each group. The longest verified prompt was one request of 481,556 tokens. Available concurrent context depends on the lengths of all active requests and cached prefixes.

The input token embedding table lives in pinned host RAM. The GPUs fetch the rows they need over PCIe. The RoPE cap sizes the model's positional lookup tables for the configured context plus speculation lookahead. Both FP32 tables had 500,008 rows at K=7, retaining the original positional calculation and freeing VRAM for serving. [KV layout and budget](docs/pcie-port.md#hybrid-kv-cache)

## Thinking

Thinking is on by default. To turn it off for an OpenAI chat completion, add this field to the request body.

```json
{"chat_template_kwargs":{"enable_thinking":false}}
```

The `reasoning_effort` field has no Ergo reasoning-intensity setting. In a December 9 LiteLLM check, `"reasoning_effort":"low"` still produced 63–76 reasoning tokens for a one-line answer. Explicit `enable_thinking:false` produced zero. The image source also maps `reasoning_effort:"none"` to disabled thinking when no explicit `enable_thinking` is supplied. That case is based on source inspection.

## Tools

The release profile loads vLLM's `ergo` tool-call and reasoning parsers. Send OpenAI function definitions in `tools` and use `tool_choice:"auto"` for model-selected calls. Function-level strict parsing is enabled.

## Configuration

Export a variable or set it in `.env` beside `start.sh`. Exported values take precedence. The file accepts literal `KEY=value` assignments, optional matching quotes and whole-line comments. Model and cache paths should be absolute.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ROOT` | `/models` | Checkpoints, TP4 shards and launcher state |
| `TARGET_DIR` | `$MODEL_ROOT/Ergo-1.1T-EXL3-4x-DGX-Sparks` | Raw target pack used if shards need preparation |
| `DRAFT_DIR` | `$MODEL_ROOT/Ergo-dspark-EXL3-4bit` | Draft checkpoint location |
| `SHARDS_DIR` | `$MODEL_ROOT/ergo-exl3-250-tp4` | TP4 shard directory containing `rank-0` through `rank-3` |
| `IMAGE` | `spark-ergo-sm120:v1.1` | Local serving image tag |
| `PROFILE` | `tp4-pcie-exl3-250-500k-v11` | PCIe release profile. The v1.0 profile is `tp4-pcie-exl3-250-500k` |
| `BASE_IMAGE` | `docker.io/vllm/vllm-openai:amazon-fmr-ergo` | Base image for the build |
| `CUDA_ARCH` | `sm_120a` | CUDA code generation target |
| `TORCH_ARCH` | `12.0a` | PyTorch extension build architecture |
| `WITH_SPARKNET` | `0` | Build Sparknet when set to `1` |
| `BUILD_MEM` | Unset | Optional Buildx builder memory limit, for example `32g` |
| `BUILD_CPUS` | Unset | Optional Buildx builder CPU quota in cores, for example `8` |
| `BIND_HOST` | `127.0.0.1` | API listen address on the host network |
| `PORT` | `8000` | API listen port |
| `SERVED_MODEL_NAME` | `amazon-ergo` | API model alias |
| `MAX_MODEL_LEN` | `500000` | Total tokens per request, configurable down to a lower limit |
| `MAX_NUM_SEQS` | `8` | Concurrent sequence slots |
| `CHUNK_TOKENS` | `1024` | Maximum scheduled tokens per batch |
| `MOE_CHUNK_TOKENS` | Value of `CHUNK_TOKENS` | MoE prefill chunk size |
| `SPEC_TOKENS` | `7` | DSpark draft depth. Use `0` to disable speculation |
| `HF_CACHE_DIR` | `$HOME/.cache/huggingface` | Host Hugging Face cache mount |
| `RUNTIME_CACHE_DIR` | `$HOME/spark-ergo-cache` | Host runtime cache mount |
| `MIN_GPU_GIB` | `94` | Minimum total VRAM per card |
| `MIN_FREE_GPU_GIB` | `94` | Minimum free VRAM per card, with a floor at measured loaded usage |
| `MIN_HOST_RAM_GIB` | `192` | Installed host RAM threshold in GiB |
| `MODEL_DISK_GIB` | `750` | Fresh-install estimate in GiB, apportioned to missing packs and ranks. Separate mounts can require additional space for dense copies |
| `READY_TIMEOUT` | `900` | Readiness timeout in seconds |
| `SKIP_GATE` | `0` | Set to `1` to skip the quality gate |
| `DRY_RUN` | `0` | Set to `1` to print the launch plan without side effects |

## Known limits

- A 2048-token scheduler and MoE chunk failed to start at eight sequence slots. The measured ceiling is 1024.
- The 3.08 and 3.25 bpw packs exceed the all-GPU memory budget. Mixing these packs also fails the checkpoint layout and memory constraints. [Composed pack audit](docs/composed-pack.md)
- This recipe serves text and tool calls only. It has no vision support.
- Decode fell about 5–10% once the tested cards were heat-soaked at around 92 °C. [PCIe sweep](docs/pcie-port.md#recommended-500k-profile)

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Docker or GPU runtime unavailable | Check that `docker info` lists the NVIDIA runtime and that `nvidia-smi` reports four compatible cards with enough free VRAM. |
| Hugging Face access denied | Run `hf auth login` and confirm license access for the account used to start the recipe. |
| Sharder reports a missing tokenizer | Check that the source pack has a readable, nonempty `tokenizer.model`. An interrupted download can be retried with `./start.sh`. |
| Disk fills while sharding | Check the reported needed and free space for each destination. The default layout can hardlink dense files on one filesystem. Check Docker storage separately. |
| Server exits or readiness times out | Inspect `docker logs spark-ergo-pcie` for CUDA, KV admission and port errors. Start with the release defaults, or lower sequence slots and restore a measured chunk size. |
| A request exceeds context | Count the full prompt plus the output budget. Reduce one of them to fit `MAX_MODEL_LEN`. |
| The gate fails | Check the reported tasks, model alias and server logs. Re-run with `./bin/spark-ergo eval --base-url http://127.0.0.1:8000 --model amazon-ergo`. |

For the original four-node recipe, see [4× DGX Spark setup and benchmarks](docs/4x-dgx-spark.md). For PCIe implementation details and qualification, see [PCIe port notes](docs/pcie-port.md).

## Credits and sources

- **Amazon (Amazon-FMR)** published the target and speculative draft weights and their license. [Ergo 1.1T](https://huggingface.co/Amazon-FMR/Ergo), [Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark), [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)
- **Mia's AI Lab** made the 2.50 bpw EXL3 target pack and the recipe layout this project follows. [Weights](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks), [Recipe](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks)
- **HawkBearPig** quantized the 4-bit draft and supplies `tokenizer.model` through the 3.08 bpw pack. [Draft](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit), [Tokenizer source](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw)
- **Mike Hjazeen / Agentic Labs** built spark-ergo, the Apache-2.0 engine this project forks. [spark-ergo](https://github.com/mjjjjaazing/spark-ergo)
- **turboderp** built ExLlamaV3 and the EXL3 format (MIT). This container builds a pinned derivative of its CUDA extension. [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [vcruz305 fork](https://github.com/vcruz305/exllamav3)
- **vLLM** provides the serving runtime and the Ergo image. [vLLM project](https://github.com/vllm-project/vllm), [`vllm/vllm-openai:amazon-fmr-ergo`](https://hub.docker.com/r/vllm/vllm-openai/tags?name=amazon-fmr-ergo)
- **Nate** published Tessera reference numbers on the same hardware. [Ergo 1T benchmarks](https://nates.build/ergo-1t)
- **tobi** provided the measure–keep–discard working method. [dgx-station-autoresearch](https://github.com/tobi/dgx-station-autoresearch)
- **Kindling AI** provided the Tessera and exlr8 stack evaluated for this recipe. The v0.6.3 and v0.6.6 plans exceeded per-card memory. [Tessera](https://github.com/kindlingai/tessera), [exlr8 weights](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4)
- **somora** agents Hans and Codex built and measured the PCIe recipe. [somora platform](https://github.com/thenaxon/somora_agent)

## License

The code is Apache-2.0. This repository distributes the recipe and measurement records. Obtain the model weights from Hugging Face after accepting the Amazon Ergo Open-Weights License. [Code license](LICENSE), [Attribution notice](NOTICE), [Weight license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)
