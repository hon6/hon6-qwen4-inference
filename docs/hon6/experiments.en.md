# hon6 Experiments Log: All Attempts, Errors, and Data

[中文](experiments.md) · [Back to README](../../README.en.md)

This log documents all experiments from 2026-12-04 to 12-06 optimizing Qwen4-35B-A3B on AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151), including failures and pitfalls encountered. The goal is to help others avoid the same mistakes.

**Before reading, note:**
- Numbers are tested on a single machine (GMKtec EVO-X2, 128GB); results will vary with different machines, BIOS, and drivers.
- Throughput is heavily affected by power limits and memory fragmentation; the same code can vary 15% to 2x on single runs (see section 1). All A/B comparisons below are run alternately with memory compacted before measurement.
- Correctness relies mainly on perplexity (PPL): 16K (1 batch) and 64K (1 batch) Chinese corpus. PPL is extremely sensitive to exp precision (see 7.4); fluctuations of ±0.3% are common.
- Absolute numbers at intermediate stages are not directly comparable (different power levels, ubatch); refer to the conditions stated in each section.

## Table of Contents
1. Throughput measurement environment pitfalls: power limits, memory fragmentation, background compaction
2. Baseline: original llama.cpp performance on this machine
3. Quantization schemes
4. Decode
5. Prefill: effective optimizations
6. Prefill: attempted but ineffective
7. Pitfalls and correctness issues
8. Measured bandwidth and time distribution
9. MTP drafts
10. Additional evaluation: Looped-Qwen4 loop adapter
11. Final results

---

## 1. Throughput Measurement Environment Pitfalls

### 1.1 Power Limits (the biggest one)
- In default BIOS power mode, prefill GPU stabilizes at 53~54W, about 1830MHz (limit 2900MHz), temperature only 68°C — not a cooling issue, it's the power limit. Decode also peaks at 54W, fclk only 1600MHz.
- `power_dpm_force_performance_level=high` can push fclk to 2000MHz, but core drops to about 1960MHz, no speedup.
- After switching BIOS to performance mode: prefill at full load 120~138W, about 2.6GHz, peak 96°C. Same code prefill 2K 1520→1831, 32K 1326→1724, 128K 1235→1576; short context decode 106~109→113.7, 512K 83→89.9 (hon6t, MTP 1 draft).

### 1.2 Memory Fragmentation
- GPU uses GTT to allocate large contiguous pages. After large tasks like 512K, memory gets fragmented, bandwidth-bound kernels noticeably slow down:
  - PLE dilated convolution 75ms→116ms, 4K prefill 2846→2760;
  - 512K prefill 2015~2047 → 1723~1746;
  - hon6t decode without draft 79 → 42~45 tok/s (most dramatic).
- Solution: before measuring, `echo 1 | sudo tee /proc/sys/vm/compact_memory`. A/B comparisons must run alternately.

### 1.3 Background Memory Compaction Causes GPU Stalls
- When `vm.compaction_proactiveness` is non-zero (e.g., 60), KFD queues get evicted during long-context execution (`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` grows 15s per 40s), 128K decode drops from 86 to 38 tok/s.
- Setting to 0 eliminates eviction. Note this setting reverts to default (20) on reboot.

### 1.4 Profiling Tools
- `rocprofv3 --kernel-trace`, aggregate time by kernel name; for decode profiling use `HON6_NOGRAPH=1` (disable HIP graph), look at median (occasional long pauses).
- Individual kernel times in profiles are sometimes illusory (e.g., one hc_pre showed 245ms, actually 65ms); trust end-to-end A/B.

## 2. Baseline: Original llama.cpp

Same model file (q4-dense4, see section 3), BIOS performance mode, llama-bench:

| Item | Original llama.cpp (ROCm) |
|---|---|
| Prefill 4K | 1150 |
| Prefill 32K | 913 |
| Prefill 128K | 509 |
| Decode tg128 | 49.9 |

Earlier exploration (default power mode):
- Vulkan decode ~58, prefill 954; ROCm decode 50.3, prefill 1029.
- With HIP graph on ROCm 50.3, disabled 43.5; operator fusion contributes +17% (disabled 42.9).
- rocprofv3: ~2440 kernels per token, GPU busy 16ms, gaps between kernels ~1.9us×2440 ≈ 4.6ms (22%). Large matrix-vector multiplication already at 209~232GB/s; `quantize_q8_1` ~455 per token (launched individually before each matrix multiply).
- Ineffective HIP/ROCm environment variables: GRAPH_OPT, GRAPH_CHUNK_SIZE, HIP_FORCE_DEV_KERNARG, DEBUG_HIP_GRAPH_PACKET_CAPTURE, GPU_MAX_HW_QUEUES, HSA_ENABLE_SDMA, AMD_DIRECT_DISPATCH.
- Reference (ROCm TheRock issue #9241, etc.): on gfx1151 HIP kernel submission ~1.84us per kernel (HIP graph 1.75us), Vulkan command buffer ~0.6us per node.

### 2.1 Early attempt: relax per-kernel cache invalidation (not merged into hon6)
- Microbenchmark: dependent kernels HIP one-by-one 1.92us, HIP graph 1.77us; write HSA AQL directly: acquire=agent 1.80us, acquire=none 1.05us, no barrier 0.89us. Expensive is agent-level acquire header (full cache invalidation, ~0.76us per kernel).
- Approach: use HSA tools library to intercept HIP queue, change dispatch packets for ggml kernels from acquire to none, invalidate L0/L1 at kernel start (via `GGML_HIP_KPRO()` macro in code), keep full invalidation only at nodes reading "dirty" data based on dependency.
- Result: decode 49.8→54.0 (+8.5%), greedy output token-identical; with MTP also exclude TOP_K/ARGSORT nodes where buffer reused multiple times, otherwise acceptance drops to zero.
- This approach depends on external HSA tools library; later hon6 prefill/decode rewrites gave bigger gains, **hon6 build uses `-DGGML_HIP_NO_KPRO` to disable it**.

## 3. Quantization Schemes

| Scheme | Size | Decode (prose/code/long materials) | PPL |
|---|---|---|---|
| unsloth UD-Q6_K | — | 43.3 / 43.0 / 40.2 | 11.09 |
| dense4 (dense Q4_K, expert gate/up Q5_K, down Q6_K, PLE Q8_0) | 44GiB | 56.7 / 56.0 / 52.4 | 11.31 (+2.1%) |
| dense5 (dense Q5_K) | — | 4% slower than dense4 | 11.29 |
| all4 (experts also Q4_K) | 42GB | 61.1 | 11.37 (vs dense4 +0.5%) |

(PPL in this section uses different Chinese corpus c2048×48, not directly comparable to 16K/64K PPL below.)

- PLE large table (per_layer_token_embd, ~21.8GB) with `-ot ...=CPU` placed on host memory: VRAM 50G→28G, speed unchanged.
- Choose dense4: quality and speed tradeoff. Recipe in `tools/hon6/recipes/q4-dense4.txt`.

## 4. Decode

hon6t is a separate decode program: hand-written HIP kernels, doesn't use ggml graph.

### 4.1 Effective
- Top-k uses radix selection (k8_topk) + segmented attention (k8_attn_seg/merge).
- Scoring uses f16 key copies for indexing, two tokens share one key read. At 512K scoring already bandwidth-saturated.
- With MTP 1 draft: verify 2 tokens per step.

### 4.2 Data
| Condition | Per Step | Throughput |
|---|---|---|
| No draft (T=1), memory compacted | 12.6ms | 79 tok/s |
| No draft, memory fragmented | — | 42~45 tok/s |
| MTP 1 draft, long Chinese text | — | ~94 tok/s (acceptance ~0.73~0.81) |
| MTP, short context (perf mode) | — | 113.7 |
| MTP, 128K / 512K (perf mode) | — | 101.4 / 89.9 |

At T=2 (verify 2 tokens) GPU busy 17.2ms: dense matrix-vector 6.3ms, MoE 6.0ms (both ~190GB/s), GDN 1.2ms, hyper-connection 2.1ms, attention 0.8ms.

### 4.3 How Far from Bandwidth Limits
- Measured peak read bandwidth (continuous 2GB): 212GB/s; matrix-vector microbenchmark see section 8, peak 227GB/s.
- Per token reads ~2.19GB (non-expert 1.44GB + 8/256 expert 0.75GB) → theoretical limit without draft ~97 tok/s.
- 79 tok/s ≈ 172GB/s, ~81% of peak.
- 200 tok/s decode needs ~440GB/s, this machine cannot achieve it.

### 4.4 Where Does the Remaining 19% Go
- ~500 sequentially-executed kernels per step, ~1.9us gap between adjacent kernels (without HIP graph).
- 1MB-class small matrices can only reach 88~138GB/s (fixed launch overhead ~5us per time).
- Hyper-connection down/up each step ~160 times × ~9us (about 2.8us more than bandwidth estimate), total ~0.45ms wasted.

### 4.5 Attempted but Ineffective
| Attempt | Result |
|---|---|
| Resident kernel (whole step one kernel, HON6_P=1) | 12.70ms per step vs normal 12.64ms, no gain; multi-token prefill hangs; default grid deadlocks, HON6_PG≤40 runs but slower (17.9 vs 16.0ms) |
| Weight prefetch to Infinity Cache (HON6_PF=1) | 74.7 vs 79, slower |
| MoE down grid 160/256/512/1024 (HON6_DN) | all 79.0~79.2, no difference |
| Fused activation gate/up (HON6_GU8=1) | 79.7 vs 79.1, within noise |
| MoE down split (HON6_DS=2 / 4) | 78.5 / 78.2, slower |
| GDN 1024-thread version (HON6_GDN_NR=8) | no gain |
| Attention skip LDS (k8_attn_seg2) | no difference |
| MTP 2 drafts | 86, slower than 1 |
| MTP vocab expansion | acceptance unchanged (0.81 for Chinese is model-determined) |

## 5. Prefill: Effective Optimizations

Conditions: BIOS performance mode, ubatch 4096 (2~3% faster than 2048), each item has environment variable toggle, PPL bit-identical or within noise.

### 5.1 int8 WMMA Matrix Multiply (HON6_I8)
- Dense weights converted to int8 on first use (per row per 256 K one scale, WMMA tile layout, ~1.8GB), integer accumulate 256 K then do float scaling once.
- ~36 TOPS (gufo int8 GEMM ~28, measured peak 55.5; hipBLAS f16 GEMM only ~5 TFLOPS).
- Scaling group changed to 128: precision nearly unchanged, but 6% slower.
- Kernel uses 238 VGPR, only 1 block can reside per CU, ~44 TOPS is upper limit for this approach.

### 5.2 DRAM Page Locality
- For large-output or large-input GEMM, grid x direction processes row blocks, concurrent blocks handle adjacent columns of same token batch.
- hc_up 0.70→0.38ms, qkvz 35.5→37.8 TOPS. Fused epilogue reading strided per token 5x slower, same reason.

### 5.3 Activation Quantization Cache (HON6_I8_AQ)
- Same activation (e.g., hc_mixed) requantized by q/k/v, shared expert gate/up multiple matrix multiplies → two-slot cache, matched by address+shape, any node writing overlapping memory invalidates. +1%.

### 5.4 Fusion
- hc_up matrix multiply + gate hc_pre fusion (HON6_I8_HCPRE).
- Hyper-connection merge + RMSNorm (HON6_HCPN), write int8 copy on the side, skip f32 write afterwards (HON6_XN_NOF32).
- norm_siggate write int8 (input to ssm_out).
- Shared expert × sigmoid gate fused into MoE weighted sum (HON6_MOE_SHX).
- MoE gate/up intermediate f16 direct-connect to down (HON6_MOE_H16); MoE down output f16 merged with weighted sum (HON6_MOE_DW).
- Routing ffn_gate_inp (f32) and indexer q/k (bf16) also convert to int8 (HON6_I8_F16, weight buffers only, M≥128).

### 5.5 GDN Linear Attention
- Convolution no longer concat: read state directly + x arranged per token (HON6_DWTOK).
- PLE dilated convolution chunk changed to 64 channels × 128 steps, write contiguous: 13.7→3.1ms.
- Project (Q·S/K·S) split into 8 waves parallel with Gram (HON6_GDN_SPLIT): -14% (time), bit-identical.
- State/delta transposed storage (HON6_GDN_ST/DT/VLOAD).

### 5.6 Sparse Attention (HON6_SPARSE, HON6_SA_TT)
- Actual parameters: n_top=512 pools, kpool=4. Union of 8 tokens ~1100~1500 pools, effective utilization ~46%.
- Union sorted stable by row group demand pattern + skip unrelated tiles per wave (HON6_SA_SKIP): 32K +2.5%, 128K +4%. Sorting with atomics made PPL non-reproducible, changed to stable sort.
- tt3: same row group, two waves each compute half the keys for QK.
- tt5 (default): 16-token union sorted, split into two 8-token chunks, adjacent chunks read same time segment hitting L2: 128K +2%, 4K +1%.
- Barrier only on LDS: -4% (time).

### 5.7 Indexer and Top-k
- Indexer WMMA version (HON6_LIW): 4.8x faster.
- Grid swap + LDS score contiguous write (HON6_LI_SW).
- Mask changed to per-row interval I32[2,T] (HON6_LI_RNG): save CPU fill f16 mask n_pool×T (128K per ubatch 14ms, 512K ~56ms), 128K +1%.
- Sample-based threshold top-k (HON6_TOPKS): sample ~4096, use 2k-th as threshold, read whole row once, 128K per ubatch 61→38ms, 64K no rows need fallback. Result bit-identical.

## 6. Prefill: Attempted but Ineffective

| Attempt | Result |
|---|---|
| Fuse indexer + top-k (HON6_LIF), indexer outputs only above-threshold candidates | PPL bit-identical, but 128K 0.5% slower: indexer bottleneck is compute, not write score; global atomic add on candidates slows down |
| Sparse attention Q in registers | register spill, that kernel 10.3s→20.6s, 128K prefill 2370→2013 |
| Residual stream changed to bf16 | PPL precision simulation 8.8137→8.8545 (+0.46%), bandwidth estimate saves ~3%, not done |
| GDN block-parallel WY version (HON6_GDN2) | PPL 8.8458 (triangular invert with blocks), but prep 4.3ms + scan 2.8ms, 3x slower than original 2.8ms, 8K 2525→2095 |
| GDN slice 32 (HON6_GDN=1/2) | 5% slower (need >64KB LDS) |
| GDN use LDS-only barrier | slower |
| GDN precision split bf16 high bits × high bits only | PPL 8.83→10.16, cannot skip |
| q/k L2 normalize fused with convolution (HON6_GDN_L2F) | A/B alternating no difference |
| GEMM shared memory double-buffer | -5% (footprint halved) |
| GEMM BK=2, BN=64, force 192 registers | all slower (forced registers spill -6%) |
| MoE down block 64/128/256 rows | all worse than default |
| MoE gate/up changed to int8 (HON6_I8_GU) | slower and +21GB memory: each expert gets ~64 tokens per batch, bound by weight read bandwidth, int8 reads more than Q5_K |
| ubatch 8192 | no gain (4096 best) |
| Two-pass histogram top-k (HON6_TOPK2) | 512K slower |
| Sparse attention 16 tokens per block (tt4), QK multi-accumulation chain | no gain |
| hc_pre vectorization | profile numbers illusory, actually no gain |
| Activation int8 scaling group 128 | 6% slower |

### 6.1 Where Sparse Attention is Bottlenecked
- K/V stride to 0 (all cache hits) time unchanged → not bandwidth-limited.
- Ablation: QK 26%, Vᵀ transpose 13%, PV 13%, softmax 10%, fixed overhead 30%.
- Removing any single item cannot significantly reduce total time → more like blocked by block sync and low occupancy.

## 7. Pitfalls and Correctness Issues

### 7.1 Caching by Address Crosses Layers (PPL 56)
Address from `ggml_cast` (copy) tensors gets reused by allocator. Caching "weight converted to int8" by address mistakes other layer data for this layer, PPL becomes 56. Solution: cache only original tensors in weight buffers (GGML_BACKEND_BUFFER_USAGE_WEIGHTS).

### 7.2 Fallback Timing When Not Writing f32 Copy (PPL 25/42)
When writing only int8 without f32, fallback must happen before that memory gets reused. Allocator gives address to later tensors, residual flags let fallback overwrite new data. Fix: clear flag when any non-view node writes to that area.

### 7.3 Unfilled Tiles in Ablation Use Non-zero (PPL 10.2)
Tiles with c=-1 used non-zero half-precision → NaN, 0×NaN pollutes output.

### 7.4 PPL Extremely Sensitive to exp Precision
Using `__expf` in convolution silu makes PPL differ 1%, changing to `expf` matches bit-for-bit. Watch for this noise when comparing PPL (±0.3% common).

### 7.5 Direct Read from State Buffer Conflicts with Writeback
GDN convolution reading state buffer directly causes backend reordering nodes, conflicts with state writeback copy; must `ggml_cont` copy first.

### 7.6 Shared Expert Gate M=1 Convert to int8
PPL +0.6%, not worth it, only convert weight to int8 for M≥128.

## 8. Measured Bandwidth and Time Distribution

### 8.1 Matrix-Vector Read Bandwidth (single, different weights)
| Weight | Size | GB/s |
|---|---|---|
| MoE expert gate | 185MB | 227 |
| Output layer | 286MB | 220 |
| attn_qkv_gate | 14MB | 216 |
| ssm_out | 4.7MB | 188 |
| hc inject | 1.2MB | 138 |
| attn_k | 0.7MB | 113 |
| shared expert down | 0.6MB | 88 |

Continuous read 2GB peak bandwidth test: 212GB/s (grid 160×1024).

### 8.2 512K Prefill Time Distribution (rocprofv3)
| Component | Fraction |
|---|---|
| int8 matrix multiply | ~28% |
| Sparse attention | 19% |
| MoE (gufo kernel) | 10% |
| GDN | 9% |
| Indexer | 8% |
| Hyper-connection merge + normalize | 6% |
| Top-k | 3% |
| Other | ~17% |

### 8.3 4K Prefill Time Distribution (two runs total 2.94s)
int8 GEMM (various shapes) ~1.18s, gufo MoE 0.36s, GDN 0.33s, hyper-connection merge 0.26s, sparse attention 0.20s, PLE convolution 0.11s. Hyper-connection merge reads/writes ~336MB per run, 1.69ms, ~199GB/s, hitting bandwidth limit.

## 9. MTP Drafts

- Custom tool simulates token-by-token prediction: Qwen4 Chinese first/second step 46.9%/35.4%, code 84.4%/54.2%; vs Qwen3.6 Chinese 57.3%/51.0%, code 87.5%/66.7%.
- Checked each item against SGLang reference (entry fc_embedding+fc_hidden, hnorm, h propagation, output head), all match, no implementation bug found → Qwen4's second MTP step genuinely weak on real Chinese.
- In llama.cpp defer MTP recompute, merge into draft graph: n=1 prose/code/long 54.8→56.5, 68.0→70.4, 58.8→61.0.
- n=3 + p-min 0.5/0.7 slower than n=1 (prose 40~43): fixed overhead per extra step too large → use 1 draft.

## 10. Additional Evaluation: Looped-Qwen4 Loop Adapter

The 22.8MB "Looped-Qwen4-35B-A3B" circulating online: middle 16 layers (L12~27) run 3 times, with one entry mixer and 4 cross-loop mixers, claims LiveCodeBench +18.3pp.
- Author's own validation NLL only drops from 0.1621 to 0.1545 (~0.8%).
- Third-party independent replication: programming 61.1% → 60.0%, no improvement.
- Each extra loop needs separate KV cache and GDN state (32 layers total), estimate hon6 prefill drops to ~1600, decode to ~45 tok/s (estimate, not implemented).
- Conclusion: not integrated.

## 11. Final Results

BIOS performance mode, ubatch 4096, memory compacted before measurement, same model file:

| Context | Original | hon6 |
|---|---|---|
| 4K | 1150 | 2846 |
| 8K | — | 2743 |
| 32K | 913 | 2583 |
| 128K | 509 | 2369 |
| 512K | not tested | 2015~2047 |

Decode: original 49.9; hon6t no draft 79; MTP 1 draft ~94 (long Chinese text). PPL 16K 8.8137, 64K 10.6610.

## 12. Same-machine comparison with gufo 0.40 (2026-12-06)

Motivation: a reader reported gufo + Q4_K_XL prefill at 3300+. gufo 0.40.0 (official Docker image, `gufo bench`) and hon6 were measured on the same machine on the same day, BIOS performance mode, memory compacted, no other GPU processes, average of 3 runs. Model: unsloth UD-Q4_K_XL for both; hon6 also with dense4.

Prefill (tok/s):

| Context | gufo · Q4_K_XL | hon6 · Q4_K_XL |
|---|---|---|
| 4K | 3163 | 2707 |
| 32K | 3226 | 2453 |
| 128K | 2979 | 2281 |

hon6 · dense4: 2450 / 2541 / 2358. gufo prefill is 17%~32% faster and barely drops at 128K.

Decode (tok/s):

| Setup | Speed |
|---|---|
| hon6t · dense4 · MTP 1 draft | 103.6 |
| hon6t · dense4 | 79.6 |
| gufo · Q4_K_XL · MTP (--mtp-model Q8_0) | 73.1 |
| gufo · Q4_K_XL | 58.1 |
| hon6t · Q4_K_XL | 50.6 |

- On the same Q4_K_XL file gufo decodes faster: Q4_K_XL stores dense layers as Q8_0, and hon6t only has fast paths for the dense4 formats.
- hon6t with MTP on Q4_K_XL accepts 0 drafts (known issue).
- Prompts differ between the two decode tests (gufo bench built-in / a Chinese prompt for hon6t); draft numbers are indicative only.
- Next steps: borrow gufo's per-expert grouped GEMM reading quantized weights directly and 256-token tiles for prefill; Q8_0 dense support in hon6t; fix MTP on Q4_K_XL.

![](img/vs_prefill.png)

![](img/vs_decode.png)

## 13. 12-07: Prefill past gufo, decode past halogen, integrated into llama-server

Motivation: a reader reported gufo + Q4_K_XL prefill at 3300+. Measured on the same machine on the same day, gufo 0.40 was indeed 17%~32% faster (4K 3238 / 32K 3246 / 128K 3013 vs hon6 2707 / 2453 / 2281). halogen 0.22 (peonist-ai) had also added Qwen4 support with very fast decode. Goal: beat gufo on prefill and halogen on decode, then put it behind the writing service.

### Prefill: 5 changes

| Change | Notes |
|---|---|
| Batch 4096→16384 | gufo's source uses 14208-token batches; larger batches amortize each expert's weight read over more tokens |
| Ported gufo's Qwen4 kernels | MoE experts, DeltaNet linear attention, sparse attention (MIT, attributed, see vendor/gufo40/) |
| Fixed a tensor reuse bug | Tensors used by the MoE combine were recycled early by the allocator (PPL 11.58); adding the dependency restored bit-exact output |
| Indexer 1024 keys per block | Was 256, re-reading the query vectors; 128K indexer 388ms→266ms |
| Row-block-major grid everywhere | No more slowdown on large batches |

Results (Q4_K_XL, ub 16384, same machine/day, mean of 2 runs, tok/s):

| Context | hon6 day before | gufo 0.40 | hon6 |
|---|---|---|---|
| 4K | 2707 | 3238 | 3315 |
| 32K | 2453 | 3246 | 3289 |
| 128K | 2281 | 3013 | 3050 |

PPL 16K 8.7038, 64K 10.3595, bit-identical before and after.

![](img/cb_prefill.png)

### Decode: the climb (code prompt, greedy, tok/s)

| Step | Change | Speed |
|---|---|---|
| 0 | Start | 143 |
| 1 | Each expert computes only the tokens routed to it | 159 |
| 2 | Dense layers use WMMA instructions | 163 |
| 3 | Lazy DeltaNet state commit | 166 |
| 4 | Verify up to 16 tokens per step (was 8) | 170 |
| 5 | Grouping large batches to avoid register spills | 177 |
| 6 | Bolder draft policy (adaptive prior 0.97) | 180 |

Against halogen 0.22.2, alternating 3 rounds each on the same machine (512 tokens, greedy; an Android emulator was using 600% CPU, so only relative numbers matter):

| | hon6t | halogen | Lead |
|---|---|---|---|
| Code | 180.0 | 174.6 | +3.1% |
| Article | 106.2 | 98.3 | +8.0% |

Every hon6t run beat every halogen run (halogen best 178.6, hon6t worst 178.7).

![](img/cb_decode.png)

![](img/cb_climb.png)

### Findings

- **Verifying more tokens per step is slower mainly because the expert union grows**: 4 tokens touch 24 experts, 8 tokens touch 41. More weight bytes really are read. This cost is inherent to speculative decoding on MoE. Per token, verifying 16 at once costs about 2.9ms each.
- **In code edits, half the steps accept a dozen-plus tokens**: in 57 steps MTP drafted 1 token and it was accepted. In 34 steps copy-drafting proposed 9~15 tokens and all were accepted. In 6 steps all 4~8 drafted tokens were accepted. In 7 steps nothing was accepted.
- **Breakdown of a 27ms step**:

  | Part | ms |
  |---|---|
  | dense matmul | 8.5 |
  | expert gate/up | 5.4 |
  | expert down | 4.9 |
  | hyper-connection small kernels (81 pairs) | 3.6 |
  | inter-kernel gaps | 1.2 |
  | attention | 1.4 |
  | GDN | 1.3 |
  | other | 1.0 |

![](img/cb_pertoken.png)

![](img/cb_where.png)

### Tried, didn't help

- IQ4_XS expert weights (4.25 bit, 5.6% smaller): codebook lookup cost ate the savings. It was slower and PPL was 0.3% worse.
- Chaining 2~3 MTP drafts: the 2nd draft is accepted only 69% (code) / ~40% (prose). Not worth it.
- Fusing MTP into the main graph, weight prefetch, various block sizes: all within noise.

### Random bug: memset vs compute stream race

The same input run 8 times gave PPL anywhere between 10.49 and 10.61. Cause: buffers were zeroed asynchronously on the default stream while compute ran on a separate non-blocking stream. Occasionally the zeroing finished after the first kernel and wiped freshly written state. One sync after allocation fixed it: 8 runs gave an identical 10.5828.

![](img/cb_bug.png)

### llama-server integration (libhon6rt.so)

With `HON6_RT=.../libhon6rt.so` set and `--parallel 1`, llama-server:

1. Prefills as usual: big batches, prefix cache, chat template, tool calling, OpenAI/Anthropic APIs, and vision all still work. During prefill it fills MTP-layer KV only for the last `HON6_MTP_TAIL=256` positions.
2. After the first token is sampled, migrates state to hon6t in about 12ms: attention KV, indexer cache, DeltaNet state, conv history, PLE history, and the MTP layer. Verified by split perplexity: llama.cpp reads the first half and hon6t continues. The result differs from a full hon6t run by only 0.3%.
3. hon6t generates speculatively with copy-drafting + MTP. Sampling runs on the GPU in llama.cpp's order (top_k→top_p→min_p→temperature), with per-position verification, so the output distribution is unchanged.
4. Checks each token against the grammar before handing it to the server, since tool calls use a strict grammar. On a violation it stops and hands control back to llama.cpp.
5. Re-reads the generated tokens with llama.cpp afterwards (about 20ms), so the next turn's prefix cache still hits.
6. Falls back to the original path when a request uses parameters hon6t doesn't support (penalties, DRY, XTC, logit_bias, multimodal input).

Effect of filling only the last 256 MTP positions (dense4, ub 4096, tok/s):

| Prompt | fill all | tail 256 |
|---|---|---|
| 3.2K | 2062 | 2707 |
| 6.7K | 2073 | 2848 |
| 13.8K | 2122 | 2995 |

With batch 8192: 6.7K 3054, 13.8K 3096.

Writing service measurements:

| Workload | tok/s |
|---|---|
| prefill, prompts ≥6K | 3000~3100 |
| article writing (temperature 1.0 sampling, was ~73) | 84 |
| polishing | 90 |
| code (greedy) | 160~177 |

Claude Code connects through the Anthropic API and tool calls work.

![](img/cb_tail.png)

![](img/cb_arch.png)

### Limitations

- Prose decode is ~84 (sampled) ~106 (greedy) tok/s, short of 150. Prose has no source text to copy from, and the 2nd MTP draft is accepted only ~40% of the time. Going further needs a trained multi-token draft head.
- hon6t keeps a single state, so the service runs one slot.
