# Single-host PCIe port

The PCIe recipe uses one amd64 container and four local vLLM multiprocessing workers, each bound to one RTX PRO 6000 Blackwell Max-Q. The target is architecture-specific `sm_120a`, with CUDA capability `(12, 0)`. The first-light profile is `tp4-pcie-exl3-250`. The intended 500k-context profile is `tp4-pcie-exl3-250-full`. The stock Spark image and default recipe continue to select `sm_121a` and the four-node ring.

## Port audit

The audit covers the single-host PCIe target.

| Source | Assumption and action | Risk |
| --- | --- | --- |
| [Dockerfile:11](../docker/Dockerfile#L11), [Dockerfile:35](../docker/Dockerfile#L35), [Dockerfile:65](../docker/Dockerfile#L65) | The default image digest selects the Spark base. Use the amd64 Ergo tag and matching `CUDA_ARCH=sm_120a` and `TORCH_ARCH=12.0a`. One Dockerfile shares the pinned sources, build dependencies and patched headers. `WITH_SPARKNET=0` omits the Sparknet proxy and RDMA package set. Check the amd64 CUDA 13 development packages, Python include layout, and inherited vLLM serving entry point. | needs runtime check |
| [Dockerfile:56](../docker/Dockerfile#L56), [kernels.py:19](../spark_ergo/vllm_plugin/kernels.py#L19), [kernels.py:42](../spark_ergo/vllm_plugin/kernels.py#L42) | The pinned vcruz305 fork provides mixed-K EXL3 and the codebooks, and is external to this checkout. Verify that its editable build or import-time compiler consumes the Torch arch list and emits `sm_120a`. The wrapper gets the SM count from `g_get_num_sms(device)`. Shape IDs for 32/48/64 rows refer to tiles, and their compatibility comes from the extension. Audit the actual compiler lines for baked-in `121a` or ARM options. If the fork overrides Torch flags, patch its build-file arch selection while retaining the fork revision and kernel APIs. | needs runtime check |
| [grouped_prefill.cu:129](../spark_ergo/csrc/grouped_prefill.cu#L129), [grouped_prefill.cu:178](../spark_ergo/csrc/grouped_prefill.cu#L178), [kernels.py:529](../spark_ergo/vllm_plugin/kernels.py#L529) | BF16-input grouped prefill uses EXL3 header MMA and tile-output helpers, thread-only launch bounds, and a dynamic shared-memory tile checked against 48 KiB. The 48-row branch is a tile width. The grid follows segment count and projection width. The full profile allows the BF16 path on either capability. Check shared-memory layout and register spills on the new target. | needs runtime check |
| [grouped_prefill_fp8.cu:15](../spark_ergo/csrc/grouped_prefill_fp8.cu#L15), [grouped_prefill_fp8.cu:63](../spark_ergo/csrc/grouped_prefill_fp8.cu#L63), [grouped_prefill_fp8.cu:631](../spark_ergo/csrc/grouped_prefill_fp8.cu#L631), [grouped_prefill_fp8.cu:885](../spark_ergo/csrc/grouped_prefill_fp8.cu#L885) | FP8 uses E4M3 conversion, FP8 MMA, `ldmatrix`, `cp.async`, 256 threads and five pipeline stages. Dynamic shared memory is about 31 KiB up, 34.5 KiB TP4 down and 46.5 KiB EP4 down. The common per-block limit stays at 48 KiB. The GB10 occupancy assertion assumes 100 KiB per SM, 1 KiB reserved per CTA and two CTAs per SM. The `sm_120a` build selects out of that assertion. The two-CTA launch-bounds register target and existing tiles remain starting points for measurement on PCIe. Check compilation, numerical parity, registers and achieved residency. | needs runtime check |
| [decode_moe_sm121.cu:15](../spark_ergo/csrc/decode_moe_sm121.cu#L15), [decode_moe_sm121.cu:468](../spark_ergo/csrc/decode_moe_sm121.cu#L468), [decode_moe_sm121.cu:541](../spark_ergo/csrc/decode_moe_sm121.cu#L541), [ergo_exl3_model.py:626](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L626) | Decode has 256 projection threads, four stages and 128/256-column tiles. Projection dynamic shared memory is 12/20 KiB, with thread-only launch bounds. Worklist launch sizes are 128/256/512 threads and grid sizes derive from routes and dimensions. The full profile opts into the existing ABI on `(12, 0)`. Compare mixed-width routes, large-activation scaling, both tile widths and graph replay. | needs runtime check |
| [triton_attn_sm121.py:42](../spark_ergo/vllm_plugin/triton_attn_sm121.py#L42), [triton_attn_sm121.py:142](../spark_ergo/vllm_plugin/triton_attn_sm121.py#L142), [triton_attn_sm121.py:321](../spark_ergo/vllm_plugin/triton_attn_sm121.py#L321) | GB10-only attention patch optimizes FP8-Q, BF16 draft KV, tiled attention and split-K metadata. Both installation and dispatch check capability. Use stock vLLM `TRITON_ATTN` for PCIe and qualify both global and sliding-window attention before tuning. | needs runtime check |
| [fused_prefill_ops.py:66](../spark_ergo/vllm_plugin/fused_prefill_ops.py#L66), [fused_prefill_ops.py:90](../spark_ergo/vllm_plugin/fused_prefill_ops.py#L90), [fused_prefill_ops.py:150](../spark_ergo/vllm_plugin/fused_prefill_ops.py#L150), [ergo_exl3_model.py:1250](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L1250) | ReLU² plus FP8 quantization and NoPE QK RMSNorm pick warps from shape or use four warps. Their gates check shape, dtype, CUDA and backend support. The NoPE wrapper still participates in eligible eager prefill. Confirm Triton and FP8 CUTLASS parity. | needs runtime check |
| [expert_norm_triton.py:106](../spark_ergo/vllm_plugin/expert_norm_triton.py#L106), [kernels.py:273](../spark_ergo/vllm_plugin/kernels.py#L273), [kernels.py:318](../spark_ergo/vllm_plugin/kernels.py#L318) | Expert combine uses eight warps and a power-of-two hidden tile. Its PyTorch fallback is selected for first light. Test padded and masked routes and fused versus ordinary reduction before using the Triton combine in the full profile. | needs runtime check |
| [sparknet_comm.py:27](../spark_ergo/vllm_plugin/sparknet_comm.py#L27), [sparknet_comm.py:158](../spark_ergo/vllm_plugin/sparknet_comm.py#L158), [__init__.py:56](../spark_ergo/vllm_plugin/__init__.py#L56) | Sparknet patches TP all-reduce and all-gather with size and capture-dependent Sparknet/PyNCCL choices. `SPARK_ERGO_SPARKNET=0` skips the patch. PCIe uses the stock vLLM group and transport selection, with RDMA disabled. The optional high-priority NCCL patch was tuned for overlap on the 48-SM GB10 and stays off. | safe |
| [ergo_exl3_model.py:498](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L498), [ergo_exl3_model.py:768](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L768), [grouped_prefill.py:290](../spark_ergo/vllm_plugin/grouped_prefill.py#L290), [grouped_prefill.py:365](../spark_ergo/vllm_plugin/grouped_prefill.py#L365) | Ring-FP8-RS uses four TP ranks and three neighbor hops with PyTorch distributed NCCL P2P. The ring is logical and the implementation can run on a single host without Sparknet. Its serving dispatch supports both Blackwell targets. PCIe profiles keep this feature disabled. | needs runtime check |
| [ergo_exl3_model.py:427](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L427), [ergo_exl3_model.py:678](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L678) | The ordinary MoE paths pack route/shared partials and call vLLM TP ReduceScatter and AllGather or AllReduce. First light opts for AllReduce. The full profile tests the stock ReduceScatter/AllGather pair, including aligned decode batches. | needs runtime check |
| [ergo_exl3_model.py:890](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L890), [ergo_exl3_model.py:1176](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L1176) | wo/MoE overlap and cross-layer microbatch overlap assume the pipelined FP8 ring path and specific upstream vLLM block, attention and metadata APIs. Keep these paths off on PCIe. Porting the overlap to a different collective schedule would require new dependency and parity tests. | needs rewrite |
| [TP sharder](../spark_ergo/tp_sharder.py), [ergo_exl3_model.py:1383](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L1383), [ergo_exl3_model.py:1464](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L1464), [ergo_exl3_model.py:1631](../spark_ergo/vllm_plugin/ergo_exl3_model.py#L1631) | Spark mounts one rank directory at `/model` per node. PCIe mounts the parent, uses `rank-0` as shared model/config/tokenizer input, and resolves routed checkpoint data locally by the vLLM TP rank inside each worker. The direct path checks the shard marker and rejects fallback to the shared input iterator. | needs runtime check |
| [__init__.py:8](../spark_ergo/vllm_plugin/__init__.py#L8), [ergo_exl3_quant.py:70](../spark_ergo/vllm_plugin/ergo_exl3_quant.py#L70), [ergo_exl3_quant.py:394](../spark_ergo/vllm_plugin/ergo_exl3_quant.py#L394) | Explicit KV allocation retains the post-profile allocator flush originally added for UMA. Selected dense projections are converted online to FP8 and depend on vLLM's quantization and scaled-matmul kernels. Check the transient CUDA peak during BF16-to-FP8 conversion and the CUTLASS path on amd64. | needs runtime check |
| [config/cluster.json:104](../config/cluster.json#L104), [render.py:171](../spark_ergo/render.py#L171), [doctor.py:181](../spark_ergo/doctor.py#L181) | Spark settings describe per-node UMA, RoCE devices and socket interfaces, a fixed CPU set, and historical 64 KiB kernel/memory-saver requirements. The newer Spark profiles already specify 4 KiB and skip memory-saver. PCIe uses a separate host configuration, standard Linux, no fixed CPU pinning, one OMP thread per EXL3 worker, shared host IPC and a single 224 GiB cgroup RAM cap with swap disabled for that cgroup. The cluster rollout and generic EP4 disk planner remain Spark tools. The PCIe doctor uses the local shard path. | safe |

The three CUDA grids derive from workload geometry. No grid is fixed at 48 SMs. The Spark-specific checks and attention tuning stay selected by their existing target or profile. The `dgpp` reference does pin `121a` in its CMake build and has separate 48-SM tuning. The `exlr8` reference reports SM121 measurements. Neither is a dependency of this image.

### Collective behavior

With the communicator patch disabled, attention output, row-parallel shared projections, embedding reductions, and vocab gathers use their normal vLLM paths. The plugin MoE's TP group calls are also handled by stock vLLM. Depending on the build and topology, vLLM can use its local custom all-reduce, PyNCCL, or stock distributed fallbacks. For diagnosis, test the serving command with `--disable-custom-all-reduce`; NCCL still chooses its available intra-host transport.

The packed FP8 ring already sends via the TP group's NCCL device group. AllGather after the fused ring uses the normal vLLM wrapper. The first-light fallback is uncompressed TP MoE plus stock AllReduce. The full profile can use BF16 grouped projection and standard ReduceScatter plus AllGather. To enable the **FP8 ring** after qualification, verify the compiled libraries and run the four-local-rank NCCL ring parity tests. A topology-independent **compressed** collective would require gathering/transferring the encoded rows and reducing with per-block scales, or a new fused transport-aware implementation. Summing the packed bytes with NCCL would produce invalid results.

Decode ReduceScatter/AllGather already has the non-Sparknet implementation through vLLM's TP wrappers. At the configured threshold of 16 rows it can run on TP-aligned captured batches. Eager prefill can pad tail rows and trim the gathered result. Check both stock communicator operations under graph capture with the actual amd64 base. If the communicator rejects capture, use `SPARK_ERGO_DECODE_RS_MIN_TOKENS=0` to skip graph-time RS/AG, or `SPARK_ERGO_TP_MOE_PREFILL_RS=0` to use AllReduce for the whole MoE path.

### Load and memory accounting

Every rank holds an intermediate-width slice of all 256 experts. The existing TP sharder writes a matching marker to each output directory and hardlinks the identical Mia dense files when source and target share a filesystem. Expect roughly 316 GiB of additional expert slices plus any dense copies. Cross-filesystem copies can require about 190 GiB more for dense files across the four ranks. If a shard is recopied from a changed checkpoint, use a fresh output directory so resumable output cannot mix checkpoint revisions.

The raw 2.5 bpw target has about 315.75 GiB of expert tensors and 47.50 GiB of dense tensors.
First light measured 91,886 MiB/card, which sets its 89.73 GiB budget baseline.
The full-profile loader reported 89.16 GiB/card. The budget splits that figure into 88.72 GiB
target weights and a nominal 0.44 GiB of TP-sharded draft weights. This split is an estimate
until allocation tracing separates weights from replicated buffers. The measured 256k profile
used 96,020 MiB/card after startup and 96,548 MiB under load. After subtracting weights and
its 2.8 GiB KV pool, those measurements imply 1.81 GiB idle and 2.33 GiB loaded runtime overhead.
The 500k budget projects 95.64 GiB/card at the old loaded overhead with a 4.15625 GiB pool.
That exceeds the configured card capacity by about 0.04 GiB and requires measured workspace
savings. The failed 4.5 GiB attempt reached 94.90 of 94.97 GiB in the CUDA allocator view.
Compare like-for-like CUDA and driver measurements since their totals differ.

The BF16 target embedding is 4 GiB total, about 1 GiB per rank through vocabulary parallelism.
A BF16 target head would also be 4 GiB total and 1 GiB per rank, or roughly 0.5 GiB/rank for
an FP8 head before scale metadata. Inspect the active checkpoint and loaded head dtype.
Centralizing a sharded embedding or head would concentrate memory on the lowest-headroom
rank and introduce further collectives. The EXL3 drafter checkpoint is 1.77 GiB total.
Its sharded linears/head account for the nominal 0.44 GiB/card, with any replicated small
parameters and scratch to be itemized on-host. Moving the drafter to one rank requires
new proposal, hidden-state and acceptance synchronization. Disabling speculation is a
diagnostic option with roughly 0.44 GiB nominal weight savings plus draft KV and scratch
and a likely large decode throughput cost.

The direct reader uses Linux `preadv`, a reusable 64 MiB staging slab (256 MiB across four workers), 32 MiB vocabulary reads within the streaming strategy, and a temporary buffer for a larger tensor. It synchronizes before reuse and advises the kernel to drop completed file ranges. `POSIX_FADV_DONTNEED` is advisory and page-granular. Dense hardlinks share file cache, and independent ranks can reread shared ranges after eviction. Total host peak includes page cache, worker heaps, transient tensors and pinned CUDA transfers. The 32 GiB host load figure is a planning allowance for working memory, and the peak including page cache remains unmeasured. Use cgroup `memory.peak`, `memory.stat`, and `memory.events` to distinguish file cache, anonymous memory and OOM. Host RAM and VRAM are separate; Linux cache reclaim cannot relieve a CUDA OOM.

### Hybrid KV cache

The Spark recipe disables hybrid allocation to prevent sliding-window eviction and uses a unified full-history KV pool. This was a serving recipe choice, independent of the number of hosts. When hybrid allocation is disabled, all 64 layers cost 32 KiB/token/card with FP8 KV. The repository documentation reports about 226k usable token slots from 8 GiB/card in the Spark stack, versus an ideal 262k before overhead.

The 256k baseline is `tp4-pcie-exl3-250-full-256k`. It keeps 262,144 tokens, eight
sequences, 1024 batched tokens, BF16 draft KV, speculation, prefix caching and decode graphs.
The 500k target remains `tp4-pcie-exl3-250-full`.

For one 500k request the unpadded FP8 target floor is 3.815 GiB for the 16 global layers
(500,096 slots at 128-token alignment) plus 12 MiB for 48 local 512-token windows.
The five BF16 draft layers add 160 MiB if each retains a 32,768-token window with the
configured TP4 geometry. The resulting 3.983 GiB/card is a live-payload floor. The engine
also needs pages for scheduling, alignment, speculation and sliding-window boundary blocks.

The stock image reported 2.59 GiB at 262,144 and 4.41 GiB at 500,000, with 11 padding
layers and group block sizes 128, 128, 128, 128, 64. In image
`0.1.dev26190+g7fd7b0f93.d20261201`, the shared pool uses its widest group's
bytes per block for **every** group. The admission check sums the group block
budgets and reserves one additional null block. Treating the five draft layers
as a one-group window, the compact layout has two full groups, six local groups
and one draft group. This leaves three unused page slots in each draft group's
physical block. Removing all padding via single-layer groups would split the
draft block table.

The working estimate uses equal 64 KiB physical pages, two in-flight batches
(inferred from the stock minima), and seven draft tokens. With 512 batched
tokens the full, local and draft managers are estimated to need 3907, 13 and
530 blocks per group respectively. The compact minimum is
`(2 × 3907 + 6 × 13 + 530 + 1) × 512 KiB = 4211.5 MiB` (4.113 GiB/card).
Stock grouping at the same batch size is estimated at 4477 MiB (4.372 GiB).
At 1024 batched tokens the same calculation reproduces the logged stock
minima to two decimals before the null block. The target reserves 4256 MiB,
leaving an estimated 44.5 MiB above the compact admission floor. Validate the
effective in-flight budget and geometry from the running image.

The planner tries native packed groups before its uniform-page fallback.
Packed grouping requires a resolved block-outermost layout **and** mixed
physical page sizes at that point. The observed padding warning identifies the
uniform-page path for this recipe. `VLLM_KV_CACHE_LAYOUT=BLHNC` is a native layout
override, but activating it would require qualifying both target and drafter
attention backends and confirming the pre-normalization page sizes. The
`--draft-kv-pool` alternative uses a native private pool, which reserves
draft tails across all eight active sequences. At the observed geometry,
those tails alone are about 1.25 GiB at five 64 KiB pages per draft block,
before prefix and in-flight allowances. Neither override is enabled by
the target profile.

| Control | 500k experiment and expected change |
| --- | --- |
| `SPARK_ERGO_COMPACT_KV_GROUPS` | On in the target. For the image's uniform-page fallback, use the native layer buckets and `KVCacheGroup.from_layers` to fit eight layers per physical block. This retains one five-layer draft group and saves an estimated 265.5 MiB/card at the same batch size. Use `0` for stock grouping. |
| `SPARK_ERGO_PROMPT_LOGPROB_CHUNK_ROWS` | 64 in the target. The image's scorer accepts token IDs, hidden states, a logits callback, the requested logprob count and an optional mode. It returns token IDs, scores and ranks as three tensors. Its 1024-row module constant bounds the vocabulary gather in both top-k and selected-token scoring. The separate `TOPK_MAX_ELEMENTS` cap only slices ranking work after the gather. The image source exposes no external chunk setting, so the plugin lowers the existing row constant and leaves scoring/allocation unchanged. At 512 scheduled rows a full BF16 vocab buffer falls from up to 256 MiB to 32 MiB. Use `0` for stock. Full-vocabulary result buffers can still be large. |
| `SPARK_ERGO_MEMORY_TUNING_STRICT` | Defaults off. Unsupported hooks warn and keep the stock path. Set to `1` during qualification to catch absent hooks at startup. Stock capacity checks remain in force and may reject 500k with the compact-size pool. |
| `max_num_batched_tokens` | 512 in the target, down from 1024. Token-linear scratch can halve, including 256 MiB per full-vocab BF16 buffer when using stock prompt scoring. The logits savings overlap the preceding control. Measure the remaining workspace by stage and check TTFT. |
| `max_num_seqs`, `decode_cudagraph_capture_request_sizes`, `enforce_eager` | Keep eight sequences and capture sizes 1, 2, 4, 8 initially. Try 1, 2, 4 captures or eager as diagnosis. Savings depend on the graph pool and there is no measured estimate yet. Reducing the sequence cap loses eight-way concurrency and reduces target window payload by roughly 12 MiB per removed active sequence plus draft and scheduler space. |
| `drafter_kv_cache_dtype` | Keep BF16 for the first A/B. FP8 saves up to ~80 MiB of unpadded draft payload per active long window before page/group normalization. Confirm backend support, logprobs and acceptance before adopting it. |
| `PYTORCH_CUDA_ALLOC_CONF` in profile environment | Try `expandable_segments:True` only if allocator stats indicate fragmentation. It can reduce stranded reserved space. Plan for zero savings until measured and check graph compatibility. |

`UNVERIFIED(sm_120)` Run each control against the same 256k baseline before combining them.
Compare warm-up and runtime prompt-logprob parity using prompts longer than a scoring chunk.
Check prefix hits and eviction, graph replay, draft acceptance, and the reported 500k minimum.
Keep the stock 4.0 GiB hybrid run and the 4.5 GiB warm-up attempt as rejected experiments.
The former failed capacity validation and the latter OOMed before readiness.

### Unverified changes

- amd64 base, CUDA 13 package layout, extension compiler flags and compatibility of the pinned EXL3 headers, patch and ABI.
- All three `sm_120a` libraries, including BF16 shared-memory layout, FP8 occupancy, and decode tile widths and register pressure. The `UNVERIFIED(sm_120)` annotations identify these checks in code.
- Four local rank directories and direct loading, stock PCIe TP collectives, fused Triton and load-time FP8 numerical behavior, graph capture, and host and VRAM peaks.
- Hybrid KV capacity and eviction, DSpark and long-context quality, and PCIe performance.
- `UNVERIFIED(sm_120)` FP8 dense tests and opt-in FP8 compact and ring dispatch. The Triton attention patch keeps its GB10 gate for its tile/split-K scratch tuning. The PCIe serving profiles use upstream attention and keep FP8 ring off.

## Bring-up checklist

1. **Build the image from the repository root.** This step can run while the GPUs serve their current workload.

   ```bash
   docker build -m 24g --cpuset-cpus 0-3 --platform linux/amd64 --progress=plain -f docker/Dockerfile \
     --build-arg BASE_IMAGE=docker.io/vllm/vllm-openai:amazon-fmr-ergo \
     --build-arg CUDA_ARCH=sm_120a --build-arg TORCH_ARCH=12.0a \
     --build-arg WITH_SPARKNET=0 -t spark-ergo-sm120:dev .
   docker image inspect spark-ergo-sm120:dev --format '{{.Architecture}} {{json .Config.Entrypoint}}'
   docker run --rm --entrypoint bash spark-ergo-sm120:dev -ec '
     for lib in spark_ergo/csrc/lib{grouped_prefill,grouped_prefill_fp8,decode_moe_sm121}.so; do
       cuobjdump --list-elf "$lib" | grep sm_120
     done'
   ```

   Expect an amd64 image with the vLLM serving entry point, three matching CUDA images, and no Sparknet proxy build. Capture compiler logs for `Unsupported gpu architecture`, PTX instruction errors, absent `nvcc`, CUDA apt dependency failures or a wrong GPU target. For the EXL3 extension, check its build log for `compute_120a`/`sm_120a` and use `cuobjdump --list-elf` on the extension's loaded `.so` after the import in step 3.

2. **Prepare the four TP shards.** Confirm the two local checkpoints, then run the CPU sharder sequentially. The draft uses its original directory.

   ```bash
   test -r /models/Ergo-dspark-EXL3-4bit/config.json
   df -h /models
   docker run --rm --entrypoint bash \
     -v /models:/models:rw spark-ergo-sm120:dev -ec '
       for rank in 0 1 2 3; do
         python3 scripts/shard_ergo_tp4.py --tp-size 4 --rank "$rank" \
           --src /models/Ergo-1.1T-EXL3-4x-DGX-Sparks \
           --dst "/models/ergo-exl3-250-tp4/rank-$rank"
       done'
   ```

   The target pack must contain a readable, nonempty `tokenizer.model`. For a pack
   that ships only `tokenizer.json`, use a complete local Ergo pack with a byte-identical
   `tokenizer.json`. Compare with `cmp` before copying the SentencePiece model to the
   source directory, then run or resume sharding. `doctor --live` checks the resulting
   `rank-0/tokenizer.model`, which is the tokenizer used by the API process.

   Expect four `[shard-tp4 rank=N] DONE` lines and four `spark_ergo_tp_shard.json` markers with matching ranks, size 4 and local width 1024. Watch for `no Ergo EXL3 expert shards`, `No space left on device` or interrupted writes leaving temporary files.

3. **Run one-GPU parity tests before loading the checkpoint.** In the agreed GPU test window, free one GPU for this step and use its host index in place of 0 if necessary.

   ```bash
   docker run --rm --gpus device=0 --entrypoint bash \
     -v "$PWD/tests:/port-tests:ro" -e PYTHONPATH=/port-tests spark-ergo-sm120:dev -ec '
     python3 -c "import torch; from spark_ergo.vllm_plugin.kernels import get_exl3_ext; assert torch.cuda.get_device_capability() == (12, 0); print(get_exl3_ext().__file__)"
     python3 -m unittest -v test_grouped_prefill test_grouped_prefill_fp8 \
       test_decode_moe_sm121 test_fused_prefill_ops test_fp8_dense'
   ```

   Expect numerical parity and graph replay tests to pass. Four-rank tests skip in this command. Treat a skip caused by an unavailable extension or library as incomplete GPU qualification. Look for `no kernel image is available`, `invalid device function`, `too many resources requested`, illegal memory access or parity failures. To qualify the low-level logical FP8 ring later, run `SPARK_ERGO_RING_TEST=1 NCCL_IB_DISABLE=1 torchrun --standalone --nproc-per-node=4 -m unittest test_grouped_prefill_fp8 -k ring` in the image with the same test mount and PYTHONPATH and all four GPUs free.

4. **Launch first light.** Confirm four compatible cards with `nvidia-smi` and inspect PCIe connectivity with `nvidia-smi topo -m`. Free all four GPUs and port 8000 during the agreed test window. Render and run the single launch command.

   ```bash
   ./bin/spark-ergo doctor --profile tp4-pcie-exl3-250 --live
   ./bin/spark-ergo render --profile tp4-pcie-exl3-250 \
     --bind-host 127.0.0.1 --restart-policy no \
     --hf-cache-dir /models/cache/huggingface --cache-dir /models/cache/runtime
   ```

   Review and run the rendered command once the four cards have sufficient free memory. Expect ranks 0–3 to initialize, `fast-loaded` progress from all workers, a CUDA cache flush after profiling, and the API server to become ready. Verify `curl -fsS http://127.0.0.1:8000/v1/models` lists `amazon-ergo-tp4-pcie-exl3-250`. Capture per-card VRAM and cgroup peak during startup. Look for `Missing TP shard marker`, `TP4 shard mismatch`, `Missing Mia checkpoint parameters`, NCCL hangs or P2P warnings, CUDA OOM, cgroup `oom_kill`, and reported KV capacity below 8192.

5. **Run the quality gate.**

   ```bash
   mkdir -p manifests/evals
   ./bin/spark-ergo eval --base-url http://127.0.0.1:8000 \
     --model amazon-ergo-tp4-pcie-exl3-250 \
     --output manifests/evals/pcie-first-light.json
   ```

   Expect exit 0 and `PASS` for the six-task gate with determinism. Save the manifest for later comparisons. If a matching Spark reference manifest exists, pass it with `--reference` on a separate run. Tool-call failures, mismatched greedy transcripts, repetition, or large KL changes warrant investigating before throughput testing.

6. **Benchmark first light and qualify the full profile incrementally.**

   ```bash
   python3 scripts/bench_endpoint.py --base-url http://127.0.0.1:8000 \
     --model amazon-ergo-tp4-pcie-exl3-250 --concurrencies 1,2 \
     --prefills 512,2048,4096 --output manifests/evals/pcie-first-light-bench.json
   ./bin/spark-ergo render --profile tp4-pcie-exl3-250-full-256k
   ./bin/spark-ergo budget --profile tp4-pcie-exl3-250-full
   ./bin/spark-ergo render --profile tp4-pcie-exl3-250-full
   ```

   Expect completed requests and nonzero throughput and TTFT data. Use iterations of the full profile with a smaller context and `speculative_decoding: false` first. Compare hybrid versus uniform with sliding-window and prefix-reuse workloads, enable decode graphs, and validate BF16 grouped prefill and graph-time RS/AG. Then enable speculation, rerun the gate, and increase context to 500000. Stop/remove the previous test container between launches. Verify the logged KV capacity and complete a real long prompt before claiming 500k support. Repeat the benchmark with the full served model name and `--concurrencies 1,2,4,8`. Record TTFT, decode throughput, and draft acceptance. Watch for KV capacity rounding, attention metadata errors, graph capture failure, preemption, draft acceptance collapse, and VRAM OOM.

### Route diagnostics

`UNVERIFIED(sm_120)` · `UNVERIFIED(sm_121)`
The opt-in [route counter recipe](route-stats.md) forces eager execution.
Qualify one-rank counters, dump/reset boundaries and routing parity on
the target image before using its estimates for residency planning.

### Smaller decode graph trial at 500k

The compact KV profile reported 505,343 available KV tokens and 1.01×
maximum concurrency for a 500,000-token request on the PCIe host.
Startup then exhausted VRAM during decode graph warm-up. For a lower
concurrency trial, set `max_num_seqs` and
`decode_cudagraph_capture_request_sizes` in the profile, or render:

```bash
./bin/spark-ergo render --profile tp4-pcie-exl3-250-full \
  --max-num-seqs 2 --decode-graph-sizes 1,2 \
  --bind-host 127.0.0.1 --restart-policy no
```

Capture sizes are request counts. The ordinary full profiles still
render eight sequence slots and capture sizes 1, 2, 4 and 8. This trial
keeps the 500k context and speculation settings, but limits concurrent
sequences to two. `UNVERIFIED(sm_120)` Measure capture peak and compare
quality, TTFT and C1/C2 throughput to the corresponding control.

### 500k weight and scratch trials

`UNVERIFIED(sm_120)` Run the options independently before combining them.

- **Pinned input embedding.** Use the separate
  `tp4-pcie-exl3-250-full-host-embed` profile (`host_embedding: true`).
  The 262,144 × 8192 vocabulary matrix, sharded across four ranks and
  stored as BF16, is 1 GiB per rank before any padding. The trial moves
  the loaded shard to pinned RAM after the worker loads both models and
  retains vLLM's CUDA UVA view. CUDA reads only the indexed rows over PCIe.
  The image's normal TP embedding masks off-rank IDs then AllReduces.
  Its sequence-parallel path calls the same local quant-method lookup
  before ReduceScatter. The trial disables the fused embedding kernel
  on the mapped module and preserves those existing reductions. Check
  that the mapped weight leaves GPU allocator usage, that the pinned
  allocation fits host/container limits, and that lookup parity and
  graph replay hold. Measure TTFT and decode at fixed request counts.
  The profile budget leaves the projected saving out until measured.
- **Draft weights.** The image can share the embedding module itself
  after loading the draft. The local EXL3 drafter marks its placeholder
  input embedding as shareable. Its own quantized head is marked
  separately when loaded. vLLM shares a target head only when vocabulary
  and ownership checks permit. An independent head (including a pruned
  draft head) carries model-specific logits and cannot be deduplicated
  by shape. The offload option preserves embedding aliases and rejects
  any tie between the input shard and an output head.
- **Eager decode scratch.** `compact_decode_workspace: true` or
  `render --compact-decode-workspace` uses one cache capacity per eager
  stream, derived from `max_num_seqs × (K + 1)` and capped at 64 kernel
  rows. Larger eager inputs get transient buffers. At C2 and K=7, the
  rotated and activation tensors total 2.25 MiB, plus the small fixed
  worklist from the CUDA ABI. Stock scratch tensors already use actual
  rows, but the eager cache keeps separate entries for different row
  counts. The image pre-warms each graph with an eager forward. The trial
  reserves the eager buffer before the first eligible warm-up forward
  on that stream and releases its cache after the capture pass. The
  recorded graphs retain their own allocations. The reported 20 MiB
  request is an allocator request, so this change does not promise a
  20 MiB saving or establish the total memory shortfall.
- **Loader and profiling leftovers.** The direct loader's 64 MiB staging
  slab, temporary CPU reads and vocabulary chunks are local to the
  consumed iterator, and the loader runs GC and cache cleanup. EXL3's
  safe scales and pointer tables are live decode state. The original
  startup flush already clears grouped-prefill scratch when KV is
  explicit. Set `trim_startup_scratch: true` or
  `render --trim-startup-scratch` to also release eager standalone and
  mixed-K scratch after profiling and before KV allocation. Measure
  allocator reserved/allocated and free bytes across the boundary.
  Do not count page-cache or freed CPU staging as VRAM savings.

### Startup memory attribution

Enable `startup_memory_report: true`, `render --startup-memory-report`,
or `SPARK_ERGO_STARTUP_MEMORY_REPORT=1`. The plugin wraps the image
worker's load, KV initialization and warm-up methods. For extensible KV
it also reports the final commit, since initialization can reserve the
layout before physical blocks are committed. The JSON lines tagged
`[spark-ergo] startup_memory` include rank, CUDA free and total bytes,
Torch allocated/reserved and peaks, the runner's weight total, and the
15 largest named device-storage groups. Target/drafter aliases and
views are counted once. Mapped input weights appear in the host section.
Unregistered module scratch, known runner buffers and current-thread
eager caches are included when visible. CUDA graph-private scratch,
external allocator segments, and library allocations can be absent
from named storage even when they affect Torch totals or driver usage.
An OOM during warm-up attempts an `after_warmup_failed` report before
propagating the original exception.

For a first measured comparison:

```bash
./bin/spark-ergo render --profile tp4-pcie-exl3-250-full \
  --max-num-seqs 2 --decode-graph-sizes 1,2 --startup-memory-report \
  --bind-host 127.0.0.1 --restart-policy no
docker logs spark-ergo-pcie 2>&1 | rg 'startup_memory|kv cache group sizes|GPU KV cache size'
```

Record the control and each variant separately. Reuse the same image,
profile, prompt fixture and capture settings when isolating a change.
`UNVERIFIED(sm_120)` Confirm that each rank emits all phases on a
successful launch and a failure report if warm-up still OOMs.

### Capped FP32 rotary storage trial

`UNVERIFIED(sm_120)` Enable `rope_cache_cap: true`,
`SPARK_ERGO_ROPE_CACHE_CAP=1`, or `render --rope-cache-cap`. Existing
profiles keep their original cache allocation. Use
`--no-rope-cache-cap` to render the uncapped control from the trial
profile with identical settings.

The opt-in wraps the image's Ergo and DFlash rotary factories during
model load. Only the default RoPE table row count is changed. The
checkpoint's positional limit and the image's FP32 cache, frequency
calculation and target/draft rotary styles are preserved. The image
scheduler bounds target verification and padded speculative query
lengths by the model limit with room for sampled tokens. Target padding
can reuse zero or previously valid positions, and dummy capture starts
with zero positions. Long-context warm-up bounds its context plus
query length. The DSpark kernel clamps model query positions to
`max_model_len - 1` and forwards valid target context positions.
Its separate sampler position can be one past a draft query and is
used for sampling, not RoPE.

The conservative allocation margin is the maximum of the image's
KV lookahead, prefill lookahead and uniform verify-row count. With
K=7 anchor-style DSpark those are 7, 1 and 8. Both tables therefore
allocate **500,008** rows, within the original checkpoint limits.
The position guard runs before the target forward, draft forward and
draft context-KV path, which can otherwise bypass draft forward.
On CUDA it uses a device-side assertion captured with the graph.
An invalid index can abort the worker with a capped-RoPE error rather
than silently clipping a position. Qualify boundary logits, prefix
reuse, context-KV streaming, and graph replay, including padded mixed
lengths and a long request with completion room.

The startup-memory report prints each unique device RoPE table's rows,
bytes and dtype per rank. Expect one target and one draft table of
256,004,096 bytes each. The combined saving from the measured two 512 MiB
tables is **561,733,632 bytes (535.71 MiB)** per card. This is a storage
calculation, not an observed driver-memory delta.

`tp4-pcie-exl3-250-full-rope-trial` combines compact KV, host embedding
and the rotary cap, and enables the startup memory report. Its budget
anchors to the measured host-embedding startup at **94,880 MiB/card**
(two sequences, graph counts 1/2, 512-token chunks). Rank 0's matching
Torch live allocation after warm-up was 98,236,619,776 bytes. The budget
subtracts only the calculated rotary saving from the driver reference,
giving **94,344.29 MiB/card (92.13 GiB)** as a same-settings startup
estimate. The target and draft weight splits come from the header audit;
the non-weight remainder includes allocator and runtime state. Neither
the driver estimate nor the Torch startup observation bounds a loaded
prefill peak or the additional graph cost of higher concurrency.

The KV pool stays at 4.15625 GiB. With the current planner assumptions,
512 scheduler tokens need an estimated 4,211.5 MiB including the null
block. At 1024, the estimate rises to 4,243.5 MiB, leaving 12.5 MiB of
KV admission margin. Those are single-request admission figures.
They do not promise that two or more 500k requests can run together.

Render the sweep from the checkout. Run one command at a time in a
free GPU test window and start with two sequences at chunk 512:

```bash
for seqs in 2 4 8; do
  case "$seqs" in
    2) graphs=1,2 ;;
    4) graphs=1,2,4 ;;
    8) graphs=1,2,4,8 ;;
  esac
  for chunk in 512 1024; do
    ./bin/spark-ergo render --profile tp4-pcie-exl3-250-full-rope-trial \
      --max-num-seqs "$seqs" --decode-graph-sizes "$graphs" \
      --max-num-batched-tokens "$chunk" --moe-chunk-tokens "$chunk" \
      --bind-host 127.0.0.1 --restart-policy no
  done
done
```

The scheduler and MoE chunk flags are independent. If the wider pair
OOMs, retain the scheduler setting and lower only the MoE chunk for
the next isolated trial. Save phase reports, peaks under load, the
quality gate and throughput/TTFT at the admitted concurrency.

### Recommended 500k profile

Use `tp4-pcie-exl3-250-500k` for the measured TP4 PCIe configuration.
It enables compact KV groups, host embedding, the FP32 RoPE cap and
expandable allocator segments. It uses eight sequences, graph request
sizes 1, 2, 4 and 8, scheduler and MoE chunks of 1024, and DSpark K=7.

```bash
./bin/spark-ergo render --profile tp4-pcie-exl3-250-500k \
  --bind-host 127.0.0.1 --restart-policy no
```

Measured on four RTX PRO 6000 Blackwell cards with the 2.5 bpw pack and
image rebuilt from `897ff6b`. Both RoPE tables reported 500,008 rows.
At two sequences and chunk 512, startup used 94,404 MiB/card capped
versus 94,880 MiB uncapped, a measured saving of 476 MiB/card.

| Sequences | Scheduler and MoE chunk | Loaded MiB/card | TTFT at 247,597 tokens | TTFT at 481,556 tokens |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 512 | 94,674 | 219 s | 510 s |
| 2 | 1024 | 94,962 | 195 s | 467 s |
| 4 | 512 | 94,872 | — | ~520 s |
| 4 | 1024 | 95,218 | 188 s | 457 s |
| 8 | 512 | 95,168 | — | ~520 s |
| 8 | 1024 | 95,420 | 197 s | 469 s |
| 8 | 2048 | Startup failed | — | — |

Each successful point passed the 6/6 quality gate and answered both
long prompts correctly with zero OOMs. Tests were single runs except
for the decode repeats below. Prefill was about 1,690 tok/s at two
sequences and chunk 1024, and about 1,760 tok/s on the 8k prompt at
eight sequences and chunk 1024.

| Draft depth at eight sequences, chunk 1024 | C1 tok/s | C2 tok/s | C4 tok/s | C8 tok/s | 8,000-token code tok/s |
| --- | --- | --- | --- | --- | --- |
| K=7 | 165 / 157 / 154 | 177 / 219 / 203 | 289 / 289 / 286 | 405 / 330 / 348 | 105 / 119 / 90 |
| K=5 | 134 / 128 / 129 | — | 328 / 336 / 337 | 316 / 300 / 385 | — |

K=7 stays the default. Decode speed fell roughly 5–10% once the cards
were heat-soaked at about 92 °C. With eight sequences, chunk 2048
failed at startup when the cards filled and the KV check reported
4.21 GiB required with 4.16 GiB available. Chunk 1024 is the validated
ceiling for this configuration. The long-prompt results cover one
request at a time, with 481,556 tokens as the longest tested prompt.

### Release launcher qualification

On 2026-12-09, a single live run on four RTX PRO 6000 Blackwell Max-Q
cards used `./start.sh` with `tp4-pcie-exl3-250-500k`, a fresh
`MODEL_ROOT` with hardlinked packs, a fresh image build, and fresh TP4
shards. The release checkout reference is `ab4f06c`. The launcher exited
0 after 74m40s, with sharding taking about
13 minutes per rank. The quality gate passed 6/6 with 100% tool-call
success and zero deterministic differences. `./start.sh status`,
the README chat completion request, and `./stop.sh` all succeeded.
The original 512-token default-thinking request returned null content
after exhausting its output budget on reasoning.
