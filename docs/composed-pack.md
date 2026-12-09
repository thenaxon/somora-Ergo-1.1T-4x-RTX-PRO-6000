# Composed Ergo EXL3 pack feasibility

**Decision: the supplied 2.5 and 3.08 packs cannot be composed for the
current TP4 loader and kernels.** The 2.5 routed experts use the MCG
codebook. The 3.08 experts and packed dense weights use `mul1`. Copying
complete experts keeps their stored representation intact, but the
runtime selects a single codebook across all experts in a launch. The
loader also stores one trellis width per layer and projection. A composer
could write a syntactically valid file whose weights load and decode
incorrectly, including when both experts happen to have the same K.
Part B is gated on support for the resulting representation. The byte
and route tables below are counterfactual capacity calculations.

## Evidence and measured baseline

The inputs are the real `pack-meta/mia` source and rank-0 headers,
`pack-meta/308` source headers, `pack-meta/dspark` headers, the two route
dumps, and the four-rank `startup-memory-hostembed-seq2-500k.log`. Model
behavior below comes from this checkout and the image's copied Python
source, vLLM `0.1.dev26190+g7fd7b0f93.d20261201`. Header payloads exclude
header bytes, allocator rounding and unregistered buffers. GiB and MiB
are binary units.

The supplied 2.5 baseline at 500k used two sequences, graph request
counts 1/2, scheduler/MoE chunks 256, and expandable allocator segments.
It peaked at 97,232 MiB/card and passed the gate 6/6. The 481,556-token
prompt completed correctly in 662 s, and the 247,597-token prompt in
282 s. Decode was 162 tok/s at C1 and 239 tok/s aggregate at C2, with
82 tok/s on the 8000-token coding output. Prefill at 2k/8k/32k was
990/1242/1332 tok/s. A separate plain-embedding run with chunk 512
started and failed on the first 2k prefill while concatenating MoE routes.
The 256k reference used eight sequences, chunk 1024 and 96,548 MiB/card
under load. Prefill was 1600–1800 tok/s, and the 247,597-token prompt took
193 s. The weight-capacity calculations preserve these context and
concurrency settings. They do not extrapolate a large-chunk 500k
working set from the small-chunk measurement.

## Exact payload and code-derived TP4 sizes

Source and on-disk rank sizes below are header payload bytes. Runtime
columns are tensor storage derived by applying the loader's TP layouts
and conversions. The 3.08 runtime column describes a uniform 3.08 load
with its own config and BF16 input embedding, before draft and runtime
overhead. It is not a GPU measurement.

| Target tensor group | 2.5 source | 2.5 rank-0 disk | 2.5 device/rank | 3.08 source | 3.08 device/rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routed up, trellis + scales + disk markers | 135,687,896,064 | 34,120,203,264 | 34,120,138,752 | 197,964,921,856 | 49,689,395,200 |
| Routed down, trellis + scales + disk markers | 203,333,630,976 | 51,031,636,992 | 51,031,572,480 | 214,071,049,216 | 53,715,927,040 |
| Attention wqkv | 10,737,418,240 | 10,737,418,240 | 1,342,832,640 | 3,431,203,072 | 858,587,136 |
| Attention wo | 8,589,934,592 | 8,589,934,592 | 1,075,838,976 | 2,745,172,224 | 687,079,424 |
| Shared up | 8,455,716,864 | 8,455,716,864 | 1,057,480,704 | 2,694,807,804 | 674,476,032 |
| Shared down | 8,455,716,864 | 8,455,716,864 | 1,059,028,992 | 2,694,807,804 | 674,476,032 |
| Layer 0 up | 536,870,912 | 536,870,912 | 67,141,632 | 201,408,516 | 50,364,416 |
| Layer 0 down | 536,870,912 | 536,870,912 | 67,141,632 | 201,408,516 | 50,364,416 |
| Vocabulary head | 4,294,967,296 | 4,294,967,296 | 1,073,741,824 | 1,611,153,412 | 402,800,640 |
| Vocabulary input embedding | 8,589,934,592 | 8,589,934,592 | 2,147,483,648 | 8,589,934,592 | 1,073,741,824 |
| Expert output RMSNorm scales | 528,482,304 | 528,482,304 | 528,482,304 | 528,482,304 | 528,482,304 |
| Gate kernel | 264,241,152 | 264,241,152 | 264,241,152 | 264,241,152 | 264,241,152 |
| Remaining native tensors | 14,810,112 | 14,810,112 | 14,810,112 | 14,810,112 | 14,810,112 |
| **Total** | **390,026,490,880** | **136,156,804,096** | **93,849,934,848** | **435,013,400,580** | **108,684,745,728** |

The 2.5 attention, shared and leading dense projections load as BF16 and
the per-token FP8 method retains one FP8 byte per element plus one FP32
scale per output channel on each rank. In a row-parallel projection the
output scale count is local to the complete output width. The 3.08
dense format keeps FP16 input/output vectors and slices only the
parallel side. QKV slices each segment separately. The source widths
8192/1024/1024 become 2048/256/256 per rank. Scalar codebook markers are
read as metadata and skipped as parameters. Non-routed RMSNorm/router
payloads in the table are retained, and the routed expert-output norm
table includes all 256 experts on each TP rank.

The plain 2.5 model **uses FP32 input embeddings**. Its EXL3 config is
`routed_experts_only`, so the plugin's BF16 embedding replacement does
not run. The GPU report directly confirms a 2,147,483,648-byte mapped
host shard in the trial. A full 3.08 EXL3 load enters the BF16
replacement path with the standard environment. The two headers both
store FP32 embeddings. Keep the 2.5 embedding dtype fixed when
isolating the EXL3 dense projection experiment. [TP loader](../spark_ergo/vllm_plugin/ergo_exl3_model.py)
· [FP8 and EXL3 linear methods](../spark_ergo/vllm_plugin/ergo_exl3_quant.py)

The 3.08 attention, shared, leading dense and vocabulary-head source
groups total 13,579,961,348 bytes from headers, vs 41,607,495,680 bytes
for 2.5. After TP and conversion, replacing those FP8/BF16 projections
and head with the 3.08 EXL3 versions saves **2,345,058,304 bytes
(2.1840 GiB) per rank**. Changing the embedding to BF16 separately would
save a further 1,073,741,824 bytes and change the embedding values.
Neither is consumed as a free precision change in the budget simulation
below. Substituting only attention and shared projections saves
1,640,562,688 bytes/rank. The all-3.08 target alone is **101.221 GiB/rank**,
above the card capacity before any drafter, KV or scratch.

### Drafter and the reported 89.16 GiB

The active DSpark pack has 1,905,613,930 bytes of source tensor payload.
The header-derived device sizes before optional projection promotion are:

| Draft group | TP4 bytes per rank |
| --- | ---: |
| QKV and O, five layers | 94,581,760 |
| Gate, up and down MLPs, five layers | 252,026,880 |
| EXL3 tap projection `fc`, before optional FP8 | 63,000,576 |
| Replicated Markov matrices, 134,217,728 bytes each | 268,435,456 |
| Other BF16 checkpoint tensors, including confidence and norms | 216,066 |
| **Independent checkpoint weights** | **678,260,738** |

The supplied draft headers contain neither an input embedding nor a
vocabulary head. The image shares the target embedding module and head
when the draft has no independent weights and its vocab matches. The
active draft has `draft_vocab_size=262144`, and the local loader marks
both as shared for this pack. Neither alias counts another full
embedding/head. Its two BF16 Markov matrices are separate and
replicated; the image's projection explicitly sets `disable_tp=True`.
The plugin can add a 41,943,040-byte fused BF16 K/V weight, and can
replace the 63,000,576-byte tap storage with 83,894,272 FP8-plus-scale
bytes. These are size derivations of conditional runtime hooks. The
top-15 log does not establish whether either had materialized at each
boundary. [DSpark EXL3 implementation](../spark_ergo/vllm_plugin/dspark_exl3_model.py)

| Component or boundary | Rank-0 bytes | Basis |
| --- | ---: | --- |
| Target baseline weights, excluding mapped input shard | 91,702,451,200 | Header-derived TP4 FP8/BF16/EXL3 storage |
| Draft independent checkpoint weights | 678,260,738 | TP4 derivation above, before optional hooks |
| Two RoPE tables | 1,073,741,824 | Named in log and verified by construction |
| Routed pointer and bit tables | 903,168 | 63 × 256 × (6 int64 + 2 int32) |
| Subtotal on that basis | 93,455,356,930 | Base accounting, not an allocator snapshot |
| Named device storage after load | 93,444,306,288 | Measured, after host mapping |
| Torch allocated after load | 93,589,029,888 | Measured, 87.161576 GiB |
| Torch peak allocated at the after-load snapshot | 95,736,513,536 | Measured, 89.161576 GiB |
| Runner's own reported weight-memory delta | 95,690,501,120 | Measured, 89.118724 GiB |
| Mapped input embedding | 2,147,483,648 | Measured host storage |

The measured after-load difference between peak and resident bytes is
exactly the mapped 2 GiB embedding in this run. There is also a
144,723,600-byte gap between measured named storage and Torch live bytes.
The base subtotal is 133,672,958 bytes below Torch live bytes and
11,050,642 bytes above the named-storage subtotal. They count different
things. The named collector follows exposed tensors and deduplicates
storage; runtime buffers and tensors held inside objects may not appear.
The optional draft promotions, safe routed scales and buffers can change
the live total. If every layer materialized safe up scales and inverse
scales, their code-derived extra bound would be 33,094,656 bytes. The
gap cannot be assigned exactly to these components from top-15 data.
In the image, the printed “Model loading took” uses
`DeviceMemoryProfiler.consumed_memory`: a before/after allocator delta,
because CUDA empties cache and resets peaks at each read. It is separate
from the Torch peak reported by the new wrapper. Do not book a second
2 GiB saving as a loader leak.

The supplied startup run used image `a7cad02`, host embedding, two
sequences and chunks 512. The GPU report reached 91.399 GiB allocated
after KV init and 91.490 GiB after warm-up, with 2.315 GiB free in the
CUDA view. The supplied driver readings were 94,880 MiB after start vs
96,912 MiB for the corresponding plain-embedding startup. These are
startup readings for that configuration. The capacity table below uses
the earlier **loaded** plain-profile readings, not this startup margin.

### Rotary cache headroom

Both real configs specify 1,048,576 positions. Target Ergo local
attention passes that size explicitly to `get_rope` with FP32 and
`keep_cache_dtype=True`. The image's Ergo config hook also sets
`fp32_rope_cache=True` on the draft. DSpark inherits DFlash attention and
passes the draft config's position cap. The default `RotaryEmbedding`
builds cosine and sine over that many positions; each stored row has
128 FP32 values. The image factory caches by RoPE parameters, dtype,
style and length, so these are two shared **536,870,912-byte** tables
per rank, not one per layer. Target rotary style and draft style/cache
identity must be respected independently from frequency values.

An opt-in allocation cap of 500,000 rows on both tables has an arithmetic
saving of **561,741,824 bytes (535.72 MiB)/rank**. At 262,144 rows it saves
**805,306,368 bytes (768 MiB)/rank**. Those are upper bounds for those
caps before reserving any additional positions. The image DFlash/DSpark
input kernel clamps draft query positions to `max_model_len - 1` for
model execution but forwards context positions and builds separate
sample positions. A safe allocation-only change must check actual
target and draft RoPE indices, padded/verify/capture and context-KV
paths, and keep graph and fused context-KV pointers stable. Preserve
FP32 and frequencies, leave the original positional limit intact in the
checkpoint, and compare rows and logits near the configured boundary.
`UNVERIFIED(sm_120)` This saving is not included in the mixed-pack budgets.

## Compatibility and kernel consequences

- **Keys and self-contained projections.** 2.5 keys are
  `model.layers.L.mlp.experts.E.{up_proj,down_proj}.{trellis,suh,svh,mcg}`.
  3.08 keys are
  `layers.L.feed_forward.{up_proj,down_proj}.E.{trellis,suh,svh,mul1}`.
  The parser maps them to the same logical (layer, expert, projection)
  slots and accepts the 3.08 dense stems `layers.L.attention.{wqkv,wo}`,
  `layers.L.feed_forward.{up,down,shared_up_proj,shared_down_proj}`, and
  `output`. The 2.5 plain weights use their image Ergo loader mappings,
  including the shared matrix transpose and native gate/norm handling.
  Headers give I16 trellis `[input/16,output/16,16×K]`, two F16 vectors
  `[input]` and `[output]`, and an I32 scalar codebook marker for each
  packed projection. The supplied formats have no separate sign tensors.
  The supplied 3.08 format describes `diag(suh) · H · decoded · H · diag(svh)`
  with block-128 Hadamard; the 2.5 rank slices, scales and kernel use the
  same block interface. Different quantizer rotations/signs are absorbed
  by each projection's stored representation. Preserve both projections,
  both scale vectors and their decoder metadata for every selected expert.
- **Shapes and bit widths.** 2.5 up/down source trellises are
  `[512,256,32]` / `[256,512,48]` (K=2/3). After TP4 they are
  `[512,64,32]` / `[64,512,48]`. The 3.08 shapes keep the same axes
  with K=2/3/4 up and K=3/4 down. The real counts are 2,560/12,288/1,280
  up and 13,568/2,560 down, uniform within each projection of each layer.
  Dense attention/shared widths are K=6 for layers 0–6 where present
  and K=5 thereafter; leading dense and the head are K=6. Routed up
  TP slices the intermediate output and its `svh`; down slices the
  intermediate input and its `suh`. Hidden-side scales replicate.
  The TP sharder handles Mia expert files and ergoq-1 layer files,
  slices routed tensors only, and preserves scalar tags and native
  tensors. The GPU loader slices packed dense tensors and the head as
  it loads them. An existing rank shard is not an unsharded source.
- **Mathematical vs runtime compatibility.** The configs agree on all
  non-quantization fields and both packs name the same BF16 base repo.
  Headers prove shape and declared identity, not the exact base
  revision, router values or expert ordering provenance. If those
  agree, decoding each donor expert with its own codebook and scales
  produces a mathematically well-defined replacement for that logical
  expert, without re-quantization. The current representation does
  **not** implement that model. It discards the scalar tags, takes the
  codebook from the global quantization config, preallocates stacks
  with one K per projection/layer, and populates bit tables with a
  constant value for the entire stack. A different K fails the shape
  check; a different codebook at equal K can silently decode incorrectly.
- **Decode and prefill.** The standalone CUDA decode kernel and BF16/FP8
  grouped prefill kernels look up the expert's pointer and K (2/3/4 in
  the routed CUDA paths). The launch's codebook is selected once, so a
  per-expert K table alone cannot enable MCG plus `mul1`. The extension
  mixed-K wrapper also supplies projection-wide codebook flags. MGEMM
  uses pointers but takes K from a sample trellis shape and one codebook
  per call. This matters for captured fallback paths and small eager
  batches. The grouped Python fallback can infer K per tensor but
  still receives common codebook flags. A compatible runtime would
  need mixed storage and explicit codebook dispatch or partitions on
  **all** relevant paths, including verification/capture. Splitting
  work by codebook could add launches, scratch and scheduling overhead.
- **Dense selection also needs support.** `routed_experts_only` creates
  FP8/native dense modules and a native head. The uniform all-EXL3
  config creates packed dense modules but uses one config codebook for
  both routed and non-routed weights. A 3.08 dense-only experiment over
  2.5 experts needs an independent dense quantization policy. The 3.08
  head at K=6 also changes target logits and draft acceptance. There
  is no safe config-only splice of either proposal today.

[Name parser and TP slicing](../spark_ergo/vllm_plugin/ergoq_loader.py)
· [TP shard writer](../spark_ergo/tp_sharder.py)
· [Packed expert loader and model](../spark_ergo/vllm_plugin/ergo_exl3_model.py)
· [Pointer tables, MGEMM and mixed-K wrappers](../spark_ergo/vllm_plugin/kernels.py)
· [Decode CUDA](../spark_ergo/csrc/decode_moe_sm121.cu)
· [BF16 grouped CUDA](../spark_ergo/csrc/grouped_prefill.cu)
· [FP8 grouped CUDA](../spark_ergo/csrc/grouped_prefill_fp8.cu)

### Dense speed expectation

At small row counts FP8 uses activation FP8 quantization and CUTLASS
scaled GEMM by default. EXL3 dense uses the extension's trellis GEMM
and Hadamard/scale operations, with FP16 input and output intermediates
and a dynamic down-projection scaling path. The smaller weights could
reduce decode bandwidth, but transform overhead, kernel launch cost,
and head and draft acceptance changes can outweigh that benefit.
The current fused shared ReLU²/FP8 input fast path is specifically tied
to an FP8 down projection.

Above the default reconstruct threshold of 144 rows, the EXL3 linear
reconstructs FP16 weights and uses `torch.mm` instead of direct FP8
GEMM. The QKV shard alone reconstructs 41,943,040 bytes, and the
attention output and each shared projection reconstruct 33,554,432
bytes each, before activations and allocator effects. The K=6 head's
output is also sliced in wide reconstruction. Expect extra prefill
work to reconstruct and rotate, especially at the measured 256/1024
chunk sizes. This is a direction-of-effect estimate, not a measured
throughput regression or a quantitative speed promise.
`UNVERIFIED(sm_120)` Compare projection-level peak and duration at 8,
256 and 1024 rows, then test C1/C2 and C4/C8 where admitted, prefill
TTFT and draft acceptance at fixed context. [Linear dispatch](../spark_ergo/vllm_plugin/kernels.py)
· [FP8 path](../spark_ergo/vllm_plugin/ergo_exl3_quant.py)

## Counterfactual budget and route coverage

The header-derived 3.08 increase is exactly 18,253,611,008 bytes/rank
for all 16,128 routed experts. The per-expert increases are 0 MiB for
2,560, 1 MiB for 10,752, 2 MiB for 1,792, and 3 MiB for 1,024.
A zero-growth donor changes quantization/codebook and is a selection,
not evidence of an accuracy upgrade. The 3.25 pack has no headers in
the dataset. Its proxy uses the 3.08 layer-wise differences plus
380,520 bytes per TP4 expert, by distributing the difference between
the brief's approximate 428 GiB pack and the 3.08 header payload
over four ranks and all routed experts. This intentionally charges
that entire difference to routed weights. The “EXL3 dense” rows use
**3.08** dense savings in both cases, with the original FP32
embedding retained.

The observed plain-profile driver margins are 1,339 MiB at 256k and
655 MiB at 500k. To demonstrate the effect of allowing headroom, keep a
further illustrative 512 MiB/card unused, giving 827 and 143 MiB for
the routed swaps before any dense credit. Exact ranking calculation:
form one mask shared by decode and prefill. Sum training hits across
both phases. In every layer select one expert by descending hits per
added byte, considering zero-byte candidates first. Then process all
remaining candidates in that order, breaking ties by layer and expert
ID, and skip candidates that cannot fit. Report each phase independently
on the same mask and reuse the training mask on held-out routes.

| Donor | Context / dense | Spend, bytes/rank | Selected (positive cost) | Target payload bytes/rank | Train decode / prefill | Held-out decode / prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3.08 | 256k / current | 867,172,352 | 3,351 (791) | 94,717,107,200 | 29.49% / 39.22% | 24.50% / 35.47% |
| 3.08 | 256k / EXL3 | 3,211,788,288 | 5,434 (2,874) | 94,716,664,832 | 53.63% / 63.25% | 41.30% / 56.77% |
| 3.08 | 500k / current | 149,946,368 | 2,688 (128) | 93,999,881,216 | 18.07% / 24.13% | 17.35% / 22.71% |
| 3.08 | 500k / EXL3 | 2,494,562,304 | 4,807 (2,247) | 93,999,438,848 | 47.32% / 57.52% | 36.40% / 51.60% |
| 3.25 proxy | 256k / current | 867,080,696 | 1,339 (1,339) | 94,717,015,544 | 15.72% / 25.12% | 12.50% / 21.64% |
| 3.25 proxy | 256k / EXL3 | 3,212,042,648 | 3,583 (3,583) | 94,716,919,192 | 39.40% / 50.37% | 29.45% / 44.58% |
| 3.25 proxy | 500k / current | 149,884,840 | 201 (201) | 93,999,819,688 | 3.86% / 7.87% | 3.08% / 6.76% |
| 3.25 proxy | 500k / EXL3 | 2,494,891,096 | 2,999 (2,999) | 93,999,767,640 | 33.48% / 44.31% | 25.47% / 39.57% |

With zero extra reserve the same simulation selects 3,834/5,888 experts
at 256k and 3,182/5,277 at 500k for the 3.08 donor (current/EXL3 dense).
The 3.25 proxy selects 1,984/3,996 and 1,091/3,437, respectively. These
are theoretical ceilings at unchanged runtime cost. EXL3 reconstruction
and mixed-codebook dispatch could change that cost. The route dumps
were collected on 2.5 in eager mode using the row-count phase heuristic.
They contain 10,874,304 / 21,789,936 train decode/prefill route hits and
11,450,880 / 12,261,312 held-out hits. They measure selection coverage,
not a new pack's routing or quality. The supplied per-phase top-50%
report (86.13%/86.68% train and 71.35%/76.56% held-out) uses separate
equal-share masks and is not the composed selection policy.

## Host commands and prerequisites

The read-only route report can be rerun from the checkout:

```bash
python3 scripts/route_stats_report.py \
  ../ref/pack-meta/train.json ../ref/pack-meta/held-out.json
```

Part B's compatibility gate failed. There is no compose dry run or
mixed-pack launch command, and no new shard storage or build time is
required for this analysis. The source files total 390,041,012,911
bytes (2.5) and 435,027,738,116 bytes (3.08) including their safetensors
headers. A future streamed rank layout retaining the 2.5 disk format
would use one shared dense payload of 51,004,963,840 bytes and four
routed payloads of 85,151,840,256 bytes each before upgrades, headers
and temporary files. This is a planning floor requiring same-filesystem
sharing of the dense files. Additional selected routed bytes add four
times their per-rank cost. Runtime of a future writer depends on
measured storage throughput and whether reads can be shared across
ranks; the analysis does not measure a composer.

A future compatibility trial needs the BF16 source revision or matching
expert/router identities, a compatible second pack or new per-codebook
dispatch for decode, prefill and graph fallback, and the real 3.25
headers before selecting it. Then compare a donor expert's output to
that same expert in the source pack, followed by full-logit, gate,
draft acceptance, memory, long-context and C1/C4/C8 speed checks. The
separate RoPE cap experiment can proceed without composing a pack.
