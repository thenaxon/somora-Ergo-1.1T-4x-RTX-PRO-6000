# Host RAM offload for routed EXL3 experts

`UNVERIFIED(sm_120)` · Design only

Use pinned host RAM for the cold routed experts of uniform Ergo EXL3 packs.
Keep every routed weight bit-exact and preserve the router, route order, shared
expert, FP32 output normalization and TP collectives. Qualify against the same
higher-bpw pack with all weights resident on hardware with sufficient memory, or
against a layer-at-a-time reference when the full pack cannot fit. Use the 2.5
bpw profile to collect routes and compare serving performance. It cannot provide
numerical parity for a different quantization.

## Memory plan

| Pack | Approximate checkpoint | Estimated host-resident weight at 256k | Per rank |
| --- | ---: | ---: | ---: |
| 3.08 bpw | 406 GiB | 68 GiB | 17 GiB |
| 3.25 bpw | 428 GiB | 90 GiB | 22.5 GiB |

Treat these as planning inputs. Account first for KV, prefix reuse, the draft
model, communication and graph buffers, activation and loader peaks, two copy
slabs and safety headroom. Reserve non-routed weights before sizing the routed
resident set. With a 4.15625 GiB pool instead of 2.8 GiB, add about 5.4 GiB across
four ranks for 500k, before any change in workspace and safety allowance.
Measure the actual rank layout and free usable VRAM. A single rank that falls
short prevents startup.

The 246 GiB host can hold the initial cold set in principle. A 224 GiB
container cap leaves 134 GiB after pinning a 90 GiB cold set, or 102 GiB after
also reserving the existing 32 GiB loader allowance. Budget additional
anonymous memory, staging and reclaimable page cache separately. Avoid loading
the whole pack into pageable memory before pinning it. Stream rank-local slices
into final pinned slabs and drop consumed file ranges where supported. Pin on the
NUMA node serving each GPU, with first-touch placement and explicit worker CPU
affinity in the host profile. Check effective `RLIMIT_MEMLOCK`, cgroup memory
limits and CUDA host allocation limits. Probe pinning on all ranks and fail
before model load if the required allocation cannot be reserved. Track
`memory.peak`, locked bytes and NUMA placement throughout startup and serving.

## Where the indirection fits

- In [ergo_exl3_model.py](../spark_ergo/vllm_plugin/ergo_exl3_model.py),
  `ErgoExl3TPMoEFeedForward.process_weights_after_loading` builds up/down
  trellis and Hadamard-scale pointer tables plus mixed-width bit tables.
  `_forward_chunk` has the selected expert IDs after `ergo_route`. Insert the
  residency check there, before the routed projection dispatch. Keep separate
  namespaces for logical expert ID, TP rank, physical storage slot and
  token/top-k route position. Each TP rank supplies its slice of every selected
  expert.
- Keep fixed-address resident and staging buffers. Maintain a per-layer,
  per-rank logical expert descriptor containing the slot or pointers for both
  projections and their scale tensors, codebook and bit widths, plus a
  generation marker. The loader currently derives safe up-projection scales
  and output normalization factors. Compute the identical values during
  packing or staging. Keep small per-expert metadata resident where useful.
- The [decode kernel](../spark_ergo/csrc/decode_moe_sm121.cu) builds a worklist
  with logical expert IDs and dereferences the projection tables by expert.
  The [BF16 grouped kernel](../spark_ergo/csrc/grouped_prefill.cu) and
  [FP8 grouped kernel](../spark_ergo/csrc/grouped_prefill_fp8.cu) similarly
  index pointers and bit tables by expert. The first design can populate
  existing logical pointer tables before launch, with a GPU-side descriptor
  publish step ordered after the transfer. Keep grouping, combine and
  scatter on logical IDs. If packet layouts require an explicit slot lookup,
  resolve it once per worklist item or segment before projection. Hold a slot
  until both projections and all dependent kernels complete. Use per-launch
  table snapshots or events to prevent another microbatch overwriting entries
  still in use.
- In [kernels.py](../spark_ergo/vllm_plugin/kernels.py),
  `SPARK_ERGO_EXL3_MGEMM_MAX_SLOTS` caps eager MGEMM eligibility by
  `num_tokens × top_k` when pointer tables exist (default 1024, or 128 rows
  at top-8). Capture can select MGEMM with pointer tables regardless of the
  eager threshold. This mechanism provides pointer-based dispatch and a
  route-work crossover. A route slot holds work for a token and expert.
  Physical weight staging needs its own allocator, residency map, DMA
  scheduling and lifetime tracking. Grouped fallbacks that still index source
  tensors must use the same staged descriptor or explicitly process a
  resident/cold partition.

Start with static residency and eager execution. Deduplicate misses using a GPU
bitmap or compact list after routing. A host controller can initially read the
small miss list with the associated event, issue rank-local copies in batches
on a dedicated H2D stream and release the compute stream with one readiness
event per wave. Keep one contiguous device slot layout per shape and codebook
class. Coalesce adjacent cold entries or build a bounded pinned gather slab
when the extra CPU copy is cheaper than scattered DMA. Avoid a copy per tensor
or per route on the compute stream. When a prefill chunk touches more cold
experts than staging can hold, process deterministic expert waves with bounded
double buffers, scatter into the original route positions and run the existing
combine and TP collectives once the complete local result is ready. Carry
batch/slot generations across errors and preemption. A transfer failure aborts
the batch before any stale expert can be used.

## Static residency and route measurements

Count routed experts on the all-GPU 2.5 bpw profile at the routing outputs in
`_forward_chunk`, with equivalent taps in any fast path that bypasses it.
Use opt-in device counters per layer and expert. Count route hits and
**distinct expert touches per layer invocation**, and record sampled request
or batch sequences of bitsets to replay locality. Keep decode, prefill and
draft-verification distributions separate. Exclude padding and warm-up.
For speculation, include rejected proposals in the target route trace and
record verified and accepted tokens separately. Drain counters outside the
hot path and store workload, phase, chunk size, concurrency, pack revision
and counts. TP ranks use the same logical routes, so validate that agreement
and count once per group. Collect representative long prompts and generation
at concurrency 1, 4 and 8.

Allocate per-layer and per-rank resident bytes by saved transfer bytes and
measured critical-path misses. Pick hot experts on a training trace and
report byte- and step-weighted miss rates on held-out traces. Start with the
same logical resident set on all four ranks for balanced TP latency. Refine
per layer within the global per-card cap. Skew towards the slowest rank
determines step latency. With uniform routing and nearly uniform expert size,
the cold fraction implies roughly 18% and 23% route misses, using about 388
and 409 GiB of routed payload respectively. The actual distributions may be
substantially more skewed. Use 5%, 10% and 20% for sensitivity analysis.
Recollect on each higher-bpw pack after bring-up because routing can shift.

After the static case works, test decayed LFU with per-layer counters,
admission and eviction margins, minimum residency time and a capped promotion
quota per interval. Admit only when reuse repays the transfer and the
candidate exceeds the victim's score by the configured margin. Update at
batch boundaries, after prior consumers complete. Prefer keeping prefill-only
bursts in staging unless sustained frequency warrants promotion. Cold weights
are immutable, so evict by dropping the mapping after consumers finish.
Reject adaptive LFU if held-out TTFT, decode tail latency or host traffic
regresses beyond run-to-run noise.

## PCIe cost and speed envelope

A routed expert uses two 8192 × 4096 matrices, or 67,108,864 weights. TP4
slices each on its intermediate dimension. The estimates below use effective
bits per weight. Use measured tensor bytes for final budgeting. If a pack's
bpw already includes scale bytes, count them once.

| Pack | Whole expert | TP4 slice | H2D per slice at 50 GB/s |
| --- | ---: | ---: | ---: |
| 3.08 bpw | 25.84 MB (24.64 MiB) | 6.46 MB (6.16 MiB) | 129 µs |
| 3.25 bpw | 27.26 MB (26.00 MiB) | 6.82 MB (6.50 MiB) | 136 µs |

PCIe 5.0 x16 supports about 63 GB/s per direction before transaction overhead.
Plan on 45–55 GB/s per card as a sensitivity range for large pinned copies
and benchmark all four links together. Shared root ports, CPU memory
bandwidth, remote NUMA access and concurrent GPU collectives may lower that
range. For one unbatched token activating eight experts in each of 63 routed
layers, the no-overlap copy time at 50 GB/s is roughly 3–3.5 ms at 5% misses,
6.5–7 ms at 10%, and 13–14 ms at 20%. Add event and launch latency per layer.
With a hypothetical 10 ms compute step, 5–10% misses cut step throughput by
roughly 25–40%, and 20% can cost over half. The 10 ms step is illustrative.
With speculation, measure the union of experts per verification step and
divide total time by accepted outputs.

Large prefill chunks can touch nearly all 256 experts per layer even when most
individual routes hit. Streaming the entire cold set once per chunk costs
17–22.5 GiB per rank at 256k, or about 0.37–0.48 s at 50 GB/s. At the measured
2.5 bpw prefill range, 1024 tokens take about 0.60–0.85 s before offload.
Adding that transfer in series would cost roughly 30–45% throughput and
increase prompt latency. At a 512-token chunk the copy cost can stay similar
and throughput loss can exceed 50%. Reuse expert waves within a layer and
overlap copies with resident compute where the route dependencies allow it.
The next layer's exact routes are available after the preceding layer.
Speculative prefetch from predicted routes needs its own accounting for
wasted DMA and cannot replace the actual miss check. Expect worse tails with
concurrency and cross-rank imbalance.

## CUDA graphs and speculative decoding

Run eager with speculation disabled first, then qualify speculation in eager.
Verification may request up to the union across proposals and concurrent
requests, including routes for subsequently rejected tokens. Keep KV rollback
and prefix-cache behavior in vLLM and leave shared/draft weights on GPU.
Define staging capacity for the maximum verification batch or split into
waves. Measure acceptance, misses per verified token and useful throughput
per accepted token. Do not select smaller verification batches solely from a
warm-up result.

A full decode graph captures fixed addresses and a fixed dependency topology.
The host-driven DMA planner requires a dynamic miss list after routing.
Retain eager execution for offloaded MoE or use piecewise graphs around it.
A graph-safe follow-up needs stable descriptor/buffer addresses, verified
publication and retirement of slots, and a launch scheme with explicit
ordering between route discovery, copies and replay. A resident-only graph
cannot assume that all future tokens route to the resident set. Prove a miss
fallback before enabling capture. Test capture and replay with alternating
disjoint experts, simultaneous batches and speculation so stale pointers or
graph-private memory growth are visible.

## Uniform pack staging and configuration

Extend the [TP sharder](../spark_ergo/tp_sharder.py) to inventory uniform
checkpoint shards or their index by tensor key, identify complete up/down
expert bundles, and classify dense and tokenizer assets independently of
source filenames. Reuse 128-element Hadamard-aligned TP slicing of both
projections and associated scale vectors. Preserve scalar flags, bit widths
and codebooks. Write an indexed packed file or manifest per rank, with aligned
offsets and byte counts per expert bundle, source revision and hashes,
TP geometry and tokenizer compatibility. Use streamed writes and finalize
the manifest only after validating output. Test interrupted and resumed
sharding against mismatched revisions. The loader streams the dense and
resident sets to GPU and cold bundles directly into NUMA-local pinned slabs.
Keep on-disk rank shards reusable across residency policies.

Proposed profile fields include `pack_path`, `resident_expert_gib_per_rank`
(with optional layer allocations), `pinned_host_gib_limit`,
`staging_gib_per_rank`, `policy` (`static` or `lfu`),
`routing_stats_path`, `lfu_decay`, `lfu_admission_margin`,
`lfu_min_residency_steps`, and `lfu_max_promotions_per_interval`.
GPU/NUMA affinity, KV, speculative tokens, batching and graph mode belong in
the same launch profile or host map. Default to the existing all-resident
behavior unless configured. Reject incomplete manifests, unsupported formats
and infeasible memory plans before loading.

## Staged validation

| Stage | Measurement and exit check |
| --- | --- |
| 1. Establish baseline | Repeat the 256k quality gate and C1/C4/C8 TTFT and decode runs. Capture held-out route traces and measured variance. Replay candidate masks and report unique misses per layer/call and byte-weighted misses. |
| 2. Verify uniform pack slicing | Reassemble synthetic TP slices byte-for-byte, verify a sample of real experts including metadata and run tensor-level parity against the uniform source. Compare peak host allocations to the manifest plan. |
| 3. Qualify transfer and lifetime | Measure 6–7 MB and layer-sized pinned copies per link and all four concurrent, with collective traffic. Test bounded staging, overflow waves, alternating misses, cancellation, and transfer failure. Require zero stale reads and zero memory growth across repeated batches. |
| 4. Static eager offload | Introduce one offloaded layer, compare outputs to the same pack with all experts resident for that layer, then expand to all layers/ranks. Require parity for greedy tokens and logprobs within the established kernel tolerance, the full quality gate and a real long prompt. Record peak VRAM, pinned RAM, cold C1/C4/C8 TTFT and decode. |
| 5. Speculation and long context | Add eager speculation and compare acceptance and accepted tok/s, then run exactly 500,000 total tokens including the reserved completion. Include prefix-reuse and preemption tests. Keep the 256k profile if context or quality fails. |
| 6. Optional LFU and graph work | A/B separately against static eager with the same pack, memory cap and traces. Require parity, repeated graph replay with changing routes, and improvement above noise in transfer volume or useful throughput without a TTFT or tail-latency regression. |

Record command, profile, pack revision, hardware, commit and date per stage.
Open inputs are the real uniform-pack byte inventory, the held-out route
distribution, pinned host allocation limits, concurrent PCIe bandwidth, and
whether the quality gain of 3.08 or 3.25 bpw justifies the measured latency.
