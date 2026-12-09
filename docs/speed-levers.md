# Speed levers for four PCIe Blackwell GPUs

## Baseline and comparison rules

The measured reference is `tp4-pcie-exl3-250-full-256k` on four RTX PRO
6000 Blackwell cards, 97,887 MiB each. At a 262,144-token limit with 2.8 GiB
KV/card, K=7 DSpark, prefix caching, decode graphs, eight sequence slots
and 1024 batched tokens, it delivered 94–120 output tok/s at C1, 139
aggregate output tok/s at C2, and 1200–1700 prefill tok/s. The quality gate
passed 6/6. A 247,597-token retrieval prompt completed in 193 s. Peak
reported VRAM under load was 96,548 MiB/card, leaving 1,339 MiB in that
driver view. First light's 20 tok/s comes from a different configuration
and cannot isolate any one optimization. The 500k profile is an
unverified memory experiment. Establish a separate qualified baseline
before quoting any speed at 500k. [Measurement record](dev/pcie-qualification-history.md)
· [Profiles](../config/cluster.json)

The 3.08 and 3.25 bpw cases are designs for uniform EXL3 packs, with TP4
slices of the cold experts in host RAM. This checkout has no working
serving backend for either offload case. Use static residency, eager
offloaded MoE, the same pack and measured miss rates as their eventual
comparison points. Compare output to a same-pack reference and report
quality differences against 2.5 bpw separately. The source layout and
codebooks determine eligibility for each kernel. A bpw label alone
provides no dispatch guarantee. [Offload design](ram-offload-design.md)

| Pack | First constraint | Speed levers to prioritize |
| --- | --- | --- |
| 2.5 all GPU | Decode HBM reads, launch/collective gaps and draft verification. Prefill competes for the same VRAM with graphs and KV. | Fixed K and accepted tokens first, then small-row MoE and collectives for decode. Sweep scheduler and MoE chunk sizes, then BF16 vs FP8 grouped prefill. |
| 3.08 offloaded | About 68 GiB cold at 256k, or 17 GiB/card before staging overhead. About 6.46 MB per TP4 expert slice and 129 µs of pure copy at 50 GB/s. | Static reuse and transfer overlap first. Sweep K and scheduling with distinct cold touches and accepted outputs. Tune local kernels on the resident fraction after measuring the transfer bottleneck. |
| 3.25 offloaded | About 90 GiB cold, or 22.5 GiB/card. About 6.82 MB and 136 µs per slice at the same bandwidth. A chunk touching the entire cold set adds about 0.48 s/card in serial copy time, vs 0.37 s at 3.08. | Use the same order as 3.08, but require a new trace and link measurement. Prioritize cold-touch reduction and overlap over kernel tuning. Test a separately calibrated mixed pack only if the quality case survives. |

All gain ranges below are **unverified planning estimates for sm_120**, relative to
the appropriate pack and workload. Negative ranges are possible regressions.
Percentages denote end-to-end throughput unless TTFT, kernel time, or bytes
are specified. The estimates are hypotheses, have low confidence unless
described as arithmetic, and must not be added together. The same knobs
apply to all three packs unless a row specifies a narrower scope. For
offload, gains from GPU-only changes apply to the portion of the critical
path left after copies and waits. For example, cutting a stage that accounts
for 30% of total step time by 20% can improve throughput by only about 6% if
the rest stays fixed. Effort is **S** for a profile or harness change,
**M** for a targeted dispatch, kernel or integration change, and **L** for a
new execution, layout or quantization path.

### How to run each bounded A/B

Use an isolated GPU test window with adequate free memory. Record the
checkout, serving image digest, GPU and PCIe topology, full profile, pack
and tokenizer revisions, command and date. Save traces and manifests.
Start with A/A repeats to measure variance, then alternate A/B/A where a
lever permits it. Use fixed token IDs where possible and fixed request
sampling, output budget and prompt distribution. Start with three short
repeats per setting using cold 2k and 8k prefills, one 32k case, and
128-token generations at C1, C4 and C8. Use the same warm-up and keep cold
and prefix-hit cases separate. Record p50/p95 TTFT and inter-token latency,
per-request and aggregate **accepted output** tok/s, prompt tok/s, preemptions,
queue time, graph replay rate, KV headroom and per-card peak VRAM. A long
prompt arriving during decode should also run in the short suite. For
changes that pass it, repeat the quality gate, test kernel or logprob
parity as appropriate, and rerun the long-context retrieval case with
room for completion. At 500k require the full admitted token budget.
Discard any speed result that silently clips prompts or sacrifices the
quality or context baseline.

The checkout has a starting endpoint benchmark, a prefill profiler and a
trace parser. For exact counts use server-reported usage or token-ID
inputs. The benchmark can fall back to counting streamed chunks as
completion tokens. Record that fallback as unavailable token throughput
instead of treating chunks as tokens. The supplied C4/C8 results are
missing. Run them before optimizing concurrency. [Endpoint benchmark](../scripts/bench_endpoint.py)
· [Prefill profiler](../spark_ergo/vllm_plugin/prefill_profiler.py)
· [Quality gate](../spark_ergo/eval_gate.py)

## Speculation and scheduling

The renderer selects probabilistic draft sampling and block rejection, with
BF16 draft KV and Triton draft attention. With B uniform decode requests,
K draft tokens can generate roughly B×(K+1) target rows. The useful
denominator is committed tokens per step, including the target token. The
local `dspark_adaptive.py` is analytical and calibrated for GB10. It warns
that runtime truncation may still run the full draft and miss the captured
verification shape. Confirm capture keys on the pinned image.
[Render](../spark_ergo/render.py) · [DSpark model](../spark_ergo/vllm_plugin/dspark_exl3_model.py)
· [Adaptive model and limitations](../spark_ergo/vllm_plugin/dspark_adaptive.py)

| Lever | Gain hypothesis and applicability | Cost, effort and risk | One bounded experiment |
| --- | --- | --- | --- |
| Fixed draft depth and acceptance | K=4/5/7/8 can move decode by −15% to +20% at 2.5. At either higher bpw, fewer distinct cold touches can matter more than a faster draft, so a −20% to +25% sweep is plausible. Prefill effect should be small except for mixed batches. | **S.** Different verify, graph and draft workspace sizes. At C8, K=7 can fill 64 rows, the standalone decode cap. Exact mode should preserve the target distribution, subject to numerics. | Render one fixed K per launch. Include K=0 as diagnosis. Hold prompt and sampler fixed and compare per-position acceptance, emitted tokens per step, p95 step time, actual rows, graph hits and, for offload, cold bytes per emitted token. |
| Adaptive K by context, batch or cold-byte pressure | Guess 0–10% for 2.5 and 0–20% for offload if lower K avoids poor acceptance or expensive verification. | **L** for multiple graph/query sizes and real draft-depth savings. More graph memory and policy instability. Merely truncating a K-max draft may make things slower. | Replay measured verify/acceptance traces offline over K at C1 and C8. Only prototype if estimated saved step time exceeds replay and policy overhead. |
| Draft sampler and verification mode | −10% to +10% decode, workload-dependent across packs. Sharper proposals can aid structured requests and hurt prose. Little direct prefill effect. | **M** if renderer or runner changes are needed. Keep target temperature and filters fixed. Require exact proposal/rejection pairing, including residual sampling. Avoid treating mismatched distributions as a speed option. | Compare existing probabilistic/block with one supported exact alternative on prose, code and JSON. Check greedy parity, sampled distribution on fixed logits and acceptance by position. |
| English-code drafter | Guess −10% to +15% decode from acceptance, near-zero direct prefill change. Checkpoint is 1.65 vs 1.77 GiB, only ~31 MiB/card nominal TP4 savings. The quality of the target distribution still depends on exact verification. | **S** using a locally staged compatible drafter. Support and revision need checking. Draft vocab, tokenizer and feature taps must agree. Offload and quantization may change the ranking. | Change only the drafter on fixed English/code and contrasting workloads. Compare time per draft, accepted tokens, logprobs and cold bytes per emitted token. |
| Drafter precision, fusion and placement | Profile built-in FP8 FC/fused KV and optional FP8 draft KV first. Guess 0–8% decode if draft work is material. Single-rank draft may move −15% to +10% depending on saved collectives vs extra transfers. | **S/M** for eligible dtype/fusion, **L** for placement. FP8 draft KV can save ~80 MiB of payload per active long window before allocator rounding. Moving ~1.77 GiB of weights onto one card adds ~1.33 GiB there vs ideal TP4 and can consume the whole measured per-card margin. Hidden taps, proposal broadcast and KV ownership require a new schedule. | Measure draft-only layer, KV and collective share. A/B one fused/dtype control if supported and run acceptance/parity. Model single-rank communication from measured hidden-state transfers before implementing. |
| Scheduler batch size and MoE chunk size | Guess −15% to +20% cold prefill at 2.5. For offload, larger chunks can amortize cold refetches per prompt token, up to 10–30% if copy-bound with remaining workspace. Smaller chunks may improve decode tails even when prompt throughput falls. | **S.** `max_num_batched_tokens` sets the scheduler budget. `SPARK_ERGO_TP_MOE_CHUNK_TOKENS` separately slices the ordinary MoE path; the renderer seeds it from the scheduler budget unless overridden. Pipelined FP8 has a separate microchunk. Larger chunks raise activations, route packs and logits transients. | At 256k compare 512 vs 1024 batch tokens, plus 2048 only if memory permits. Then hold scheduler size fixed and sweep the MoE chunk. Keep prompt-logprob bound fixed and measure grouped dispatch, per-chunk cold union and decode interference. |
| Continuous batching and workload control | C4/C8 aggregate can improve 0–30% over a same-pack default through batching and reuse if not already saturated. Tail TTFT and per-request output can worsen. At 3.25, more concurrent routes can saturate PCIe early. | **S/M.** Compare request admission, prefill/decode mix and sequence cap. Raising `max_num_seqs` increases local/draft KV and graph/scratch pressure. Keep the eight-request comparison even if a lower cap is tested diagnostically. | Replay equal offered loads with prompt bursts and separate steady decode. Compare goodput under fixed TTFT/ITL targets, queue depth, per-rank cold traffic, saturation and preemption. |
| Prefix reuse and tokenizer | Exact prefix hits can eliminate most repeated prefill compute for hit-heavy traffic. Cold prefill and steady decode gain approximately 0%. A fast tokenizer or pretokenized input might cut cold end-to-end TTFT 0–15% if CPU encoding dominates. The slow-tokenizer warning alone quantifies nothing. | **S/M.** Prefix entries use KV capacity. Pin template/tokenizer versions. A fast tokenizer is usable only with identical IDs and special tokens, templates, stop/decode behavior, Unicode and tool markup. A matching `tokenizer.model` remains required for the current recipe. | A/B identical shared prefixes vs unique prefixes, then split template/encoding time from GPU prefill on 8k and a long prompt. Compare text vs identical token IDs, including tool calls. Inspect CPU load and GPU idle gaps. |
| Prompt-logprob chunk and frontend overhead | Ordinary generation near 0% from scoring knobs. For scoring requests a larger bound may recover 0–15% scoring throughput at 256k by reducing all-gathers. Streaming/serialization can matter at high C even when the GPU is idle. | **S/M.** Bigger full-vocab buffers risk the known warm-up OOM. Preserve returned logprobs and requested token counts. CPU pinning should follow measured host/NUMA topology. | Keep 64 scoring rows as the low-memory control. A/B one larger bound only with headroom, logprob parity and peak VRAM. Trace tokenization, first-byte and stream flush separately from model output. |

## Graphs, kernels and collectives

Both full PCIe profiles already request `FULL_DECODE_ONLY` graphs at
1/2/4/8 requests, BF16 grouped prefill, and the standalone decode path.
The Triton expert combine and ordinary `TP_MOE_PREFILL_RS` default on in
their dispatch and are disabled explicitly in first light. The measured
full profile is configured for aligned decode RS/AG from 16 rows, with
small batches using the ordinary reduce path. A flag only proves intent:
record actual graph hits and kernel calls. PCIe profiles turn off the
Sparknet communicator and FP8 prefill/ring and GB10 attention tuning.
[Profiles](../config/cluster.json) · [MoE dispatch](../spark_ergo/vllm_plugin/ergo_exl3_model.py)
· [Kernel dispatch](../spark_ergo/vllm_plugin/kernels.py)
· [Communicator patch](../spark_ergo/vllm_plugin/sparknet_comm.py)

| Lever | Gain hypothesis and portability | Cost, effort and risk | One bounded experiment |
| --- | --- | --- | --- |
| Decode/verify graph coverage | At 2.5, 0–15% decode/ITL for frequent eager fallbacks or wasted padding. Warm uniform shapes already captured have little upside. Both offload packs start eager, with similar upside only for graph-safe regions. | **S** for capture-size sweep, **M/L** for multiple query lengths or graph breaks. Each capture costs memory. Offload transfers require a live miss list and slot lifetime tracking. Full replay cannot assume the same experts or hosts as capture. | Count actual replay, padded rows and eager reasons at C1/4/8 and under mixed prefill. Add or remove one capture size, then test changing routes and compare VRAM and p95 ITL. |
| Prefill graphs and `torch.compile` | Unverified 0–10% prefill or decode from removing launch and Python overhead. Long compute- or copy-bound chunks may barely move. | **M/L.** Renderer uses compilation mode 0 and no prefill graphs. BF16 grouped and FP8 pipelined paths explicitly exclude capture. Enabling prefill capture can fall back to MGEMM and lose speed. Bucket fixed chunks and consider piecewise capture around expert and DMA paths. Compiler graph breaks, custom operators and private pools raise effort. | Trace one fixed prefill bucket eager. Capture/compile one region with identical kernel dispatch and compare after compilation, including cold-start cost and memory. Reject if grouped dispatch disappears or capture changes output. |
| `SM121_TRITON_ATTN` | 0–15% candidate for attention-heavy long prompts or long-context decode if retuned. The current patch is genuinely GB10-gated, including its 64-tile/32-segment split-K policy, BF16 draft KV and optional FP8-Q path. This is a tuning/dispatch restriction, not a claim that the equations require GB10. | **M/L.** Keep stock Triton on SM120 until separately qualified. Extra split-K scratch and FP8 Q rounding can raise memory or alter quality. | Profile attention by global/window and draft type. Benchmark one SM120 tile/split-K variant against stock at 8k and ~248k with numerical and long-context parity. Test FP8 Q separately. |
| `TRITON_EXPERT_NORM` and nearby fusions | 0–5% endpoint gain beyond current full-profile combine. The shape/dtype/route gates are portable Triton. Fused shared ReLU²/FP8 quant and NoPE QK norm save launches and intermediate traffic on eligible rows. | **S/M.** Keep FP32 norm and operation order. New tile/warp settings can change occupancy, scratch and rounded results. | Compare current implementation with its PyTorch fallback and one retuned shape on padded/masked routes at 8/64/1024 rows. Time combine and count launches, then verify endpoint effect. |
| BF16 grouped prefill, FP8 local projection | BF16 grouped is already enabled. A true FP8 prefill path may provide 0–20% at 2.5, scaled by GPU compute share on offload. SM120 builds the FP8 library with a separate occupancy guard. EP4 compact FP8 is a distinct branch. Ordinary TP4 FP8 currently requires FP8 ring RS, so enabling `FP8_PREFILL` alone does not select local TP4 FP8. | **M/L** for local TP4 FP8 independent of wire compression. E4M3 changes arithmetic. Whole-expert EP4 changes routing ownership and TP layout, with imbalance and separate quality tests. | Compare BF16 and FP8 projection on the same recorded routes and local TP4 slices. Hold collective precision fixed for the local A/B when that path exists. Verify activation outliers, logits, yield and scratch before endpoint tests. |
| `FP8_RING_RS`, pipelined FP8 and `PREFILL_WO_OVERLAP` | Candidate −10% to +15% long-prefill throughput on PCIe. The ring uses NCCL neighbor operations and can be enabled on both capabilities. GB10 tile, high-priority stream and three-hop overlap assumptions may miss on PCIe. wo overlap additionally needs the pipelined path, row-parallel projection conditions and two microchunks. Cross-layer overlap depends on vLLM attention metadata. | **M/L.** Wire quantization, padding, receive buffers, ping-pong buffers and waits. FP8 parity, inter-rank ordering, capture and H2D contention risks. | First qualify uncompressed collectives, then compare one FP8 ring test with communication and compute timers on all ranks. Enable ping-pong and wo overlap separately, confirm their dispatch, and measure concurrent H2D contention on offload. |
| Standalone `DECODE_MOE_SM121`, extension fused MoE and MGEMM crossover | Guess −5% to +15% at 2.5 C1/C8. The standalone library supports both compiled capabilities and takes 1–64 rows only with eligible codebooks and widths. The extension mixed-K path is separate, with renderer default fused-max 0 on PCIe. The cooperative extension path is shape-limited to 5/6 rows. Larger packs need compatible codebooks and offload-aware pointer tables. | **S/M** for crossover, **L** for incompatible format/dispatch. Fused path can require extra workspace or choose an unsuitable kernel. The TP fallback uses `TP_MOE_MGEMM_MAX_TOKENS`; `EXL3_MGEMM_MAX_SLOTS` caps the separate expert-path eager route work and is independent of cold weight staging capacity. | Force each eligible path in isolation for 1, 8, 16, 32, 64 and 128 real verify/prefill rows. Disable the standalone winner when evaluating the hidden fallback. Compare route outputs and graph replay, then map winners to the actual shape histogram. |
| SM120 tiles, autotune and attention backend | 0–15% if profiles show a specific kernel bottleneck. Tune 128/256-column decode variants, grouped row tiles, occupancy, register pressure and pipeline stages. Test packed-weight decode vs reconstruct crossover by row histogram. FlashInfer autotune is currently disabled and the renderer explicitly selects Triton. FlashInfer autotune alone cannot tune Triton. | **M/L.** Architecture-dependent tiles belong in architecture configuration. Autotune adds load time, scratch and potentially more graph variants. An alternate backend must support both global and sliding-window kernels, FP8 KV, draft metadata and the full context. | Use actual mixed-K and long-context shapes. Compare one tile or backend at a time with occupancy, spills/HBM counters, peak memory and parity. Time after JIT/autotune and report startup separately. |
| Ordinary AllReduce vs `TP_MOE_PREFILL_RS` + AllGather | At TP4, RS on the packed shared+routed partials then AG on one combined hidden row cuts ideal ring traffic ~44% at top-8. That is a byte calculation. Endpoint estimate −10% to +15%. Two collectives instead of one can lose on tiny messages. | **S.** Available on both capabilities. Row padding, scratch and graph limitations. Norm happens after TP partials are combined. Summing locally normalized expert outputs would change results. | Compare ordinary AR and RS/AG at 8/16/32/64/1024 rows. Test eager remainder padding and captured aligned batches, measure NCCL time, p95 skew and route/norm parity. |
| PCIe P2P, transport choice and fewer synchronization points | Guess 0–15% endpoint if communication/host gaps dominate. Topology can invalidate this or make peers slower than NCCL fallback. Start with actual vLLM/NCCL/PyNCCL choices and P2P reachability. A specialized peer ring, fused residual/collective boundary, or overlapping independent QKV/projection work is a separate project. | **S** to diagnose, **L** for a custom transport/schedule. Sparknet's configured RoCE ring is not a PCIe transport. Preserve rank order, post-reduction RMSNorm, residual and KV dependencies and graph safety. Avoid removing collectives based solely on a trace. | Check peer accessibility and bandwidth for all pairs. Sweep message sizes from one verify row to full prefill packs with stock vs one supported NCCL/custom-allreduce choice. Trace kernel-to-collective gaps and repeat with simultaneous H2D on both offload packs. |
| Main KV bandwidth and split attention | Guess 0–10% for long-context decode if KV reads, block tables or prefix bookkeeping are exposed. Existing target KV is FP8. Compact grouping targets capacity and may add scheduler overhead. Quantization below FP8, contiguous KV or different attention tiling require separate support and quality evidence. | **S/M** for grouping or supported block geometry. **L** for a new cache dtype/layout. Larger blocks waste slots at boundaries and can reduce prefix reuse. Attention sparsification or eviction beyond the native window changes the computation. | Trace global and local attention at 8k and ~248k. Compare stock and compact grouping with the same admitted context and prefill sizes, plus one supported attention kernel geometry. Measure prefix hit rate, memory bandwidth, throughput and parity. |
| Dense, routing and vocab head work | Guess 0–8% if profiling shows online dense kernel, routing or 262k-vocab gather and sampling hot spots. Existing dense FP8 and vocabulary sharding are already in the recipe. A distributed greedy argmax/top-k fast path may move fewer bytes for eligible requests. Exact sampled or prompt-logprob requests need their own full-distribution path. | **M/L.** Separate dense layout/precision from dispatch. Preserve target logits and distributed sampling semantics, including tie order, API logprobs and filters. A full head on one card concentrates VRAM and can create a bottleneck. | Time dense, router and head/gather separately on 1/8/64 rows. Compare a supported dense implementation at the same precision or one greedy-only reduction prototype, using full logits as the oracle. |
| Alternative expert layout or whole-expert ownership | Range −20% to +15%, low confidence. Whole-expert EP may reduce intermediate route traffic with a different ownership and combine schedule. Current TP4 shards each expert and touches all four ranks. The repo's EP4 path computes only its local experts from replicated input and reduces results, with no all-to-all dispatch in that path. An alternative EP plus token dispatch is separate. | **L.** Balance hot experts and bytes per rank. Offload can concentrate DMA and transfers on the rank that owns a hot expert. Requires new layout/sharder and pack/scale/normalization parity. Leave TP and attention ownership compatible. | Simulate per-rank work/communication from captured routes. Only if the slowest rank benefits, compare one layer on the same weights and realistic route skew with full output parity and measured bytes. |

The FP8 CUDA source has GB10 residency assumptions and an SM120 build
branch. The decode source uses a worklist and stored expert pointers. These
are strong reasons to test the existing builds before changing arithmetic.
The EXL3 loader already uses BF16 embeddings and the PCIe profiles request
FP8 dense projections. Treat changing dense quantization or KV dtype as
quality and capacity experiments. Disabling hybrid KV to change attention
behavior, reducing the admitted context, or evicting prefix state under
pressure can change the comparison. Prioritize real memory reductions that
buy more batch or graph headroom, and verify any gain at fixed context.
[FP8 kernel](../spark_ergo/csrc/grouped_prefill_fp8.cu)
· [Decode kernel](../spark_ergo/csrc/decode_moe_sm121.cu)
· [Port notes](pcie-port.md)

## Offloaded expert levers

Compare each change independently on 3.08 and 3.25. Measure both route
frequency and the union of cold experts per layer per batch. For 2.5
there is no H2D cold fetch to optimize. Its route traces are useful for
shortlisting policy and kernel work, then retrace the actual higher-bpw
pack. At 50 GB/s, 10% misses over 504 expert selections from a single
unbatched token imply roughly 6.5–6.9 ms pure serialized H2D before
synchronization. Verification batches reuse some experts and touch
others for rejected drafts. Distinct misses and emitted tokens matter
more than nominal route hit rate. [Offload design and transfer model](ram-offload-design.md)

| Lever | Gain hypothesis | Cost, effort and risk | One bounded experiment |
| --- | --- | --- | --- |
| Static resident policy, then decayed LFU | A reduction in serialized miss share from 10% to 5% saves ~3.3/3.4 ms per illustrative unbatched token on 3.08/3.25. Guess 5–25% decode and 0–15% prefill vs an untuned static allocation, assuming reuse. LFU can regress. | **M** static, **L** LFU. Keep per-layer/rank byte caps, staging and KV reserves; coordinated rank choices avoid stragglers. Hotness is workload- and pack-specific. Eviction races or refetch churn can erase gains. | Replay disjoint training/held-out route traces at equal bytes. Compare frequency, unique-byte avoided and rank imbalance, then A/B one static policy. Add LFU with hysteresis separately and stress alternating workloads. |
| Pinned NUMA-local RAM, grouped asynchronous copies and resident/streamed overlap | Guess 10–35% decode or prefill over blocking or scattered copies where those dominate. Improvement over a well-overlapped baseline may be zero. Likely higher absolute value at 3.25 if same link topology. | **M/L.** Lock 68/90 GiB at 256k plus CPU staging. Fixed GPU staging slots require headroom. Multiple ranks share host bandwidth. Keep event-scoped copies and avoid per-tensor copies on the busy stream. | Benchmark 6–7 MB transfers and per-layer bursts, one GPU then all four under NCCL load. A/B one deduplicated wave with copy-stream events vs blocking baseline, report exposed copy time, pinned peak and stale-slot/cancellation tests. |
| Prefetch from routing and scores | 0–15% decode where copy latency overlaps shared/resident compute, potentially negative with wasted bytes. Prefill may gain 0–10% if predictable, but saturated links leave little slack. | **L.** Start fetching exact top-k misses as soon as current-layer routing finishes. True next-layer lookahead needs prediction because exact later scores depend on earlier hidden states. Confidence-gated score/history prediction is advisory. Never change which experts execute. Extra DMA and buffers can hurt TTFT and quality indirectly through scheduler pressure. | Replay trace with a capped prefetch byte budget. Compare precision/recall, lead time and useful bytes against no prefetch. Only then A/B the same hot mask and include bandwidth spent on wrong predictions. |
| Scheduling by cold expert reuse and larger staging waves | Guess 0–20% prefill/aggregate decode if concurrent requests reuse wave fills. Gains vanish when nearly all cold experts are touched once per large chunk and bandwidth is saturated. | **M/L.** More staging or waiting can penalize p95; keep fair admission and fixed prompt budget. Preserve route/scatter order and graph-safe lifetimes. | Compare FIFO with bounded reuse within a fixed scheduler window on mixed arrivals. Track bytes per committed token, queue time, tail TTFT, slot utilization and repeated fetches. |
| Separate usage-weighted mixed EXL3 pack | Hot high-bit experts on GPU and cold lower-bit experts in RAM may lower transfer bytes. Re-encoding a cold 3.25-bpw slice to effective 2.5 bpw would remove ~23% of that slice's payload before metadata; analogous 3.08-to-2.5 removes ~19%. Guess 0–15% endpoint gain if PCIe dominates. Higher hot bits can exceed VRAM or increase HBM work. | **L.** New quantization, manifest, mixed-K kernel eligibility and calibration. Usage is distinct from sensitivity. Rare specialists can matter disproportionately. Calibrate per expert/projection with activation/error statistics and held-out tasks. Preserve routers, score test quality against uniform 3.08 and 3.25, and report a separate pack and measured bpw. | First encode a few high- and low-usage/sensitivity layers. Compare teacher-forced logits, rare-domain tasks and byte/route cost at identical residency. Only benchmark a complete mixed pack after the quality gate and long-context cases pass. |

## What transfers from the reference clones

- **spark-ergo `f207fcb`.** The published GB10 C4/C8 aggregate results
  and 4k ping-pong FP8 microchunks show what was tuned for switchless RoCE.
  Its BF16/FP8 kernel and collective source helps isolate each path. The
  percentages and tile choices are not measurements on four PCIe cards.
  See the reference `README.md`, `grouped_prefill.py` and
  `grouped_prefill_fp8.cu`.
- **dgpp `8bb8791`.** Its graph/draft documentation and
  `docs/performance_improvement_plan.md` focus on prefix survival,
  verification-row cost, slot ordering, multi-row per-expert reuse and
  launch/collective gaps. `docs/mtp.md` reports both wins and losses from
  changing proposal sampling across workloads on Spark. These are useful
  experiment controls. The native engine's graph, boundary-fold and
  prefetch implementations are separate from vLLM's Ergo execution.
- **exlr8 `4376bd6`.** Its `README.md`, `FORMAT.md` and `HESSIAN.md`
  describe manifests selecting K2/K3/K4 per expert half, calibrated
  encoding, FP8-rounded codebooks, shared rotations and TP-native layout.
  This supports investigating explicit mixed-width manifests and
  sensitivity-aware calibration. Those packs and layouts target other
  models and require independent Ergo integration and parity.

## Ranked top 10 and GPU test order

Ranked by likely value across the three packs and confidence of isolating a
result. Offload rankings are conditional on first delivering the design's
same-pack parity and memory checks.

1. **Fixed K and endpoint scheduling.** Establish accepted tokens per verify
   step at C1/4/8 and choose the best fixed K under the latency bounds.
2. **Prefill and MoE chunk sizing.** Find the largest useful batch within
   measured VRAM and TTFT limits. Sweep scheduler and MoE chunks separately.
3. **Pinned, batched H2D and static residency.** This is the first offload
   prerequisite and can be the largest lever at 3.25.
4. **Decode and verification graph coverage.** Keep the common shapes on
   graph, and verify the cost of graph memory and padding.
5. **Stock PCIe collective crossover.** Verify P2P and use the measured
   AllReduce vs RS/AG crossover under actual traffic.
6. **Standalone decode and grouped/fused MoE crossover.** Profile observed
   row shapes before allocating effort to SM120 tiles.
7. **Drafter comparison and exact sampler choice.** Evaluate English-code
   and alternative supported proposal policies against the same target.
8. **SM120 prefill and attention retuning.** Start with local kernel
   measurements. Try FP8 ring and overlap only if communication is exposed.
9. **Cold-miss prediction and reuse.** Try static trace optimization before
   LFU/lookahead. Require saved exposed transfer time and bounded tails.
10. **Mixed pack calibrated by usage and sensitivity.** Consider only if
    cold traffic remains material and the high-bpw quality objective holds.

On the GPU host, run the 2.5 bpw 256k baseline and collect A/A variance plus
route, tokenizer, graph and collective timings first. Run the fixed-K,
chunk-size and drafter sweeps next, followed by graph and collective
crossovers. Use the resulting traces to choose one decode kernel and one
prefill/attention candidate. Retest the winners with the long prompt and
qualify the 500k profile before applying them there. In parallel with
analysis of those traces, measure four-link DMA with and without NCCL.
Once offload exists, qualify static eager 3.08 first and 3.25 separately.
Re-run fixed K, chunk sizing and scheduling on each, then test reuse or
prefetch, capture where safe, and leave the mixed pack last.

Open inputs are actual per-pack tensor and codebook layouts, cold expert
unions at C1/4/8, four-link PCIe and HBM utilization, the pinned image's
graph/backend support, and CPU tokenization time. They determine which
ranges are credible and whether either heavier pack improves quality
enough to justify its latency.
