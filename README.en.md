# hon6-qwen4-inference

Optimized inference framework for Qwen4-35B-A3B on AMD Ryzen AI Max+ 395.

[中文](README.md)

## Introduction

hon6 is a branch of llama.cpp optimized for AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151) to accelerate inference of Qwen4-35B-A3B (architecture name qwen4exp).

### Two Components

1. **Modified llama.cpp** (ggml HIP backend + qwen4exp model graph): Handles prefill (input processing). Original tools like llama-server, llama-bench, and llama-perplexity can be used directly.
2. **tools/hon6/hon6t**: Custom single-stream generation program (decode) with hand-written HIP kernels and MTP drafting, operates outside the ggml graph.

### Supported Hardware and Limitations

- Tested and verified only on AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151, RDNA 3.5 iGPU).
- WMMA kernels can be compiled on other RDNA3/3.5 variants (gfx1100~1103, gfx1150~1152), but performance and correctness are not tested.
- CDNA/Instinct, NVIDIA, and Vulkan are not supported.
- hon6t supports only Qwen4-35B-A3B.

## Performance

All measurements taken in BIOS performance mode, ub=4096, with memory compaction before testing, using the same model file.

### Input (Prefill) Performance

| Context | upstream llama.cpp, same version (ROCm) | hon6 |
|---------|--------------------------|------|
| 4K      | 1150                     | 2846 |
| 32K     | 913                      | 2583 |
| 128K    | 509                      | 2369 |
| 512K    | Not tested               | 2047 |

Prefill performance measured with `llama-bench -p N -n 0 -ub 4096 -b 4096 -fa 1`.

![Prefill speed](docs/hon6/img/h6_prefill.png)

### Generation Performance

- llama-bench baseline (tg128): 49.9 tok/s
- hon6t without drafts: 79 tok/s
- hon6t + 1 MTP draft (Chinese long text): ~94 tok/s

### Bandwidth Notes

Measured peak read bandwidth ~212GB/s (sequential), matrix-multiply-vector on large matrices 216~227GB/s, 1MB-scale small matrices 88~138GB/s. Per-token read is ~2.19GB, theoretical limit ~97 tok/s, hon6t achieves ~81%.

![Decode speed vs bandwidth ceiling](docs/hon6/img/h6_decode.png)

![Measured bandwidth by matrix size](docs/hon6/img/h6_bw.png)

### Quality

Perplexity: 8.8137 at 16K context, 10.6610 at 64K context. Each optimization was A/B tested on/off: perplexity is bit-identical or within measurement noise.

## Experiment Log

**Same-machine comparison with gufo 0.40** (2026-12-06): gufo prefill is 17%~32% faster (Q4_K_XL: gufo 3163/3226/2979 vs hon6 2707/2453/2281 at 4K/32K/128K); hon6t + dense4 decodes faster (79.6, MTP 103.6; gufo 58.1, MTP 73.1), while on the same Q4_K_XL file gufo is faster. See section 12 of the experiment log.

Every attempt (including the ones that did not help), pitfalls and full experimental data: [docs/hon6/experiments.en.md](docs/hon6/experiments.en.md). Charts are labeled in Chinese.

![512K prefill time breakdown](docs/hon6/img/h6_prof.png)

![Effect of memory fragmentation](docs/hon6/img/h6_frag.png)

## Environment Requirements

- Linux (tested on Ubuntu, kernel 7.0)
- ROCm 7.13 or higher (must support gfx1151)
- Recommended: enlarged GTT (e.g., 124GiB)
- BIOS performance mode
- Memory compaction and compaction_proactiveness adjustment before long-context operations (see Performance Tips)

## Compilation

```
cmake -B build-hon6 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
      -DCMAKE_HIP_FLAGS=-DGGML_HIP_NO_KPRO -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      -DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++
cmake --build build-hon6 -j
```

Build artifacts:
- `build-hon6/bin/llama-server`
- `build-hon6/bin/llama-bench`
- `build-hon6/bin/llama-perplexity`
- `build-hon6/bin/hon6t`

## Model Preparation

1. Obtain Qwen/Qwen4-35B-A3B weights from Hugging Face
2. Convert to GGUF using `convert_hf_to_gguf.py` from this repository
3. Quantize using `llama-quantize` with `tools/hon6/recipes/q4-dense4.txt`:

```
llama-quantize --imatrix imatrix.dat --tensor-type-file tools/hon6/recipes/q4-dense4.txt \
               --output-tensor-type q4_K --token-embedding-type q4_K model-bf16.gguf q4-dense4.gguf Q4_K_M
```

Quantization scheme:
- Dense layers: Q4_K
- Expert gate/up: Q5_K
- Expert down: Q6_K
- PLE table: Q8_0
- With imatrix

Model file size: ~44GiB. PLE large table (per_layer_token_embd, ~21.8GB) goes to host memory. Add `-ot "per_layer_token_embd.weight=CPU"` parameter at runtime.

## Running

### Input Service

```
llama-server -m q4-dense4.gguf -ngl 999 -fa 1 -ub 4096 -b 4096 -c 262144 -ot "per_layer_token_embd.weight=CPU"
```

### Benchmark

```
llama-bench -m q4-dense4.gguf -ngl 999 -fa 1 -p 4096 -n 0 -ub 4096 -b 4096 -ot "per_layer_token_embd.weight=CPU"
```

### Generation (hon6t)

```
HON6_MODEL=q4-dense4.gguf build-hon6/bin/hon6t "prompt" 256
```

Without drafts:
```
HON6_MODEL=... HON6_NDRAFT=0 hon6t "..." 256
```

Long-context generation benchmark:
```
HON6_MODEL=... HON6_CTX=524288 HON6_FAKEPOS=500000 hon6t "..." 256
```

Runtime library path setup:
```
export LD_LIBRARY_PATH=build-hon6/bin:$ROCM_PATH/lib
```

## Performance Tips

### Memory Compaction

For long-context operations, run memory compaction before inference:

```
echo 1 | sudo tee /proc/sys/vm/compact_memory
```

Memory fragmentation can slow bandwidth-limited kernels by 20~50%, reducing generation from 79 tok/s to ~44 tok/s.

### compaction_proactiveness

For long-context operations, disable background memory compaction to prevent GPU queue eviction:

```
echo 0 | sudo tee /proc/sys/vm/compaction_proactiveness
```

### BIOS Performance Mode

Enable BIOS performance mode for performance testing.

### GTT Configuration

Recommended to increase GTT size (e.g., to 124GiB).

## Environment Variable Switches

### Main Optimizations

| Switch | Default | Purpose |
|--------|---------|---------|
| HON6_I8 | On | int8 WMMA matrix multiplication |
| HON6_I8_MIN | - | Minimum token count for int8 |
| HON6_I8_AQ | On | Activation quantization dual-slot cache reuse |
| HON6_I8_F16 | On | Convert f32/f16/bf16 weights (routing, indexer q/k) to int8 |
| HON6_MOE_SHX | On | Fuse shared-expert gating into the MoE weighted sum |
| HON6_MOE_H16 | On | Pass MoE gate/up intermediate to down in f16 |
| HON6_SPARSE | On | Sparse attention kernel |
| HON6_SA_TT | 5 | Sparse attention version (5 = 16-token union sort + 8-token blocks) |
| HON6_TOPKS | On | Long-context top-k selection (threshold sampling) |
| HON6_LIW | On | Indexer WMMA version |
| HON6_LI_SW | On | Indexer grid swap (blocks sharing the same keys run together) |
| HON6_LI_RNG | On | Indexer mask as one [start, end) range per row |
| HON6_HCPN | On | Hyperconnection merging + RMSNorm fusion |

Experimental switches, off by default (tried, no gain, code kept): `HON6_LIF` (fused indexer + top-k), `HON6_GDN2` (chunk-parallel GDN), `HON6_TOPK2` (two-pass top-k), `HON6_GDN_L2F` (q/k L2 norm fused into conv), `HON6_RES_BF16SIM` (simulate bf16 residual precision).

### hon6t Generation Switches

| Switch | Default | Purpose |
|--------|---------|---------|
| HON6_MODEL | Required | Model file path |
| HON6_NDRAFT | 1 | Number of drafts (0 = no MTP) |
| HON6_CTX | 8192 | Context length |
| HON6_FAKEPOS | - | Long-context benchmark: fill fake KV for first P positions |
| HON6_MTP_NV | 65536 | MTP draft vocabulary truncation |

### Debug Switches

| Switch | Purpose |
|--------|---------|
| HON6_OPDUMP | List graph nodes of the given op name |
| HON6_I8_QDBG | List matmuls that quantize activations separately |
| HON6_TOPKS_DBG | Print fallback row counts of sampled top-k |
| HON6_LIF_DBG | Print candidate / fallback counts of fused top-k |
| HON6_KP_T | Print indexer mask fill time |
| HON6_NOGRAPH | Disable HIP graph (for profiling) |

## Known Limitations

- Prefill is still noticeably slower at long context (about 2047 tok/s at 512K).
- Single-stream decode is memory-bandwidth bound: the theoretical ceiling without drafts is about 97 tok/s; 200 tok/s would need about 440GB/s, beyond this machine.
- Persistent kernel mode (hon6t HON6_P=1) hangs on multi-token input, disabled by default.
- Long-context generation is affected by GPU queue eviction by kernels; compaction_proactiveness must be disabled.
- Verified on only one machine; no automated tests, correctness verified by perplexity comparison.

## Optimization Attempts That Did Not Help

These optimization approaches were tested and found to be ineffective or counterproductive:

- Indexer+top-k fusion: 0.5% slower
- Keeping Q in registers in sparse attention: register spills, that kernel 2x slower
- Persistent kernels: no improvement
- Weight prefetch: no improvement
- MoE gate/up int8: slower
- bf16 residual stream (evaluated by precision simulation): PPL +0.46%, estimated only ~3% faster from traffic, not implemented
- GDN block parallelism: slower

## Acknowledgments and License

This project is based on llama.cpp (upstream commit 72a780e6a, ggml-org/llama.cpp) and is licensed under MIT.

Third-party code: ggml/src/ggml-cuda/vendor/gufo (gufo project MoE kernels, MIT), original LICENSE preserved.

Upstream llama.cpp LICENSE is preserved.
