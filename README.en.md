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

### Core Achievements

On AMD Ryzen AI Max+ 395 (Strix Halo), hon6 prefill matches or exceeds gufo 0.40 (open-source inference engine), and generation surpasses halogen 0.22.2 (peonist-ai's Strix Halo inference service):

| Task | hon6 | Baseline | Advantage |
|---|---|---|---|
| Prefill 4K (tok/s) | 3315 | gufo 3238 | +2.4% |
| Prefill 32K (tok/s) | 3289 | gufo 3246 | +1.3% |
| Prefill 128K (tok/s) | 3050 | gufo 3013 | +1.2% |
| Decode·Write Code (tok/s) | 180.0 | halogen 174.6 | +3.1% |
| Decode·Write Article (tok/s) | 106.2 | halogen 98.3 | +8.0% |

**vs original llama.cpp** (dense4 model, ub=4096, BIOS performance mode, prefill tok/s):

| Context | Original llama.cpp (ROCm) | hon6 (ub=4096) |
|---------|---|------|
| 4K      | 1150 | 2846 |
| 32K     | 913 | 2583 |
| 128K    | 509 | 2369 |
| 512K    | not tested | 2047 |

The gufo comparison above uses the Q4_K_XL model file with ub=16384, measured on the same machine on the same day in alternating runs; this table is the earlier dense4 + ub=4096 data. The conditions differ, so don't compare across the two tables.

### Generation Performance

- llama-bench baseline (tg128): 49.9 tok/s
- hon6t without drafts: 79 tok/s
- hon6t + 1 MTP draft (Chinese long text): ~94 tok/s
- hon6t + speculative decoding (llama-server integrated): writing 84 tok/s, code generation 160~177 tok/s

### Quality

Perplexity: 8.8137 at 16K context, 10.6610 at 64K context. Each optimization was A/B tested on/off: perplexity is bit-identical or within measurement noise.

## Experiment Log

The complete journey from stock llama.cpp to slightly beating gufo on prefill and beating halogen on generation includes 5 prefill optimizations, 7 generation improvements, key findings, and full data: [docs/hon6/experiments.en.md](docs/hon6/experiments.en.md).

All attempts (including ineffective ones), pitfalls and comprehensive experimental data are documented there. Charts are labeled in Chinese.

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

## Prebuilt package and Docker (no compiling)

[Releases](https://github.com/hon6/hon6-qwen4-inference/releases) ship two forms, both only for AMD Ryzen AI Max+ 395 / 390 (gfx1151) on Linux x86_64. **No ROCm install needed.**

**Tarball**:

```bash
tar xzf hon6-qwen4-v2026.12.10-gfx1151-linux-x64.tar.gz && cd hon6-qwen4-v2026.12.10-gfx1151-linux-x64
./run-server.sh /path/to/qwen4-35b-a3b.gguf            # default 2 slots x 128K, port 8080
NP=4 CTX=65536 PORT=8093 ./run-server.sh model.gguf   # 4 slots x 64K
```

**Docker image** (`hon6-qwen4-docker-*.tar.gz` in the release):

```bash
docker load -i hon6-qwen4-docker-v2026.12.10.tar.gz
docker run -d --device /dev/kfd --device /dev/dri \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined -p 8080:8080 -v /path/to/models:/models \
  hon6/qwen4:latest /models/qwen4-35b-a3b.gguf
```

`NP`, `CTX`, `UB`, `PORT` env vars work the same; `-e HON6_RT=` disables hon6 generation and uses stock llama.cpp. Models other than Qwen4-35B-A3B fall back to llama.cpp automatically.
Packaging script and Dockerfile live in `tools/hon6/release/`.

## Serving with llama-server (HON6_RT)

hon6t was originally a benchmarking tool. It's now embedded in llama-server to function as a production service, supporting OpenAI and Anthropic interfaces and tool calling (compatible with Claude Code).

### How It Works

Speculative decoding: Prefill with llama.cpp, migrate all layer states to hon6t after the first token for speculative generation, then recompute the new token through llama.cpp, letting prefix caching work for the next round.

```
llama.cpp prefill → Migrate state (~12ms) → hon6t speculative gen + sampling → Recompute new token (~20ms)
```

Sampling runs on GPU (temperature, top_k, top_p, min_p), verified per-position. Requests with images automatically fall back to llama.cpp; requests with penalties/DRY/mirostat parameters also fall back.

### Build and Launch

```bash
cmake --build build -j --target llama-server hon6rt
HON6_RT=$PWD/build/bin/libhon6rt.so HON6_MTP_TAIL=256 \
./build/bin/llama-server -m q4-dense4.gguf -ngl 99 -c 262144 --parallel 2 --no-kv-unified -fa on --jinja \
  -ctk f16 -ctv f16 -b 8192 -ub 8192 -ot per_layer_token_embd.weight=CPU --port 8093
```

| Parameter | Description |
|---|---|
| `--parallel N --no-kv-unified` | Multi-slot (2–4 streams); `-c` is the total across slots, each slot has its own context |
| `HON6_RT=libhon6rt.so` | Path to speculative decoding library |
| `HON6_MTP_TAIL=256` | Only compute MTP KV for last 256 positions, prefill returns to ~3000 tok/s |

### Measured Performance

- **Prefill** (6K+ prompts): 3000~3100 tok/s (was ~2600)
- **Generation** (sampling, temperature 1.0): 84 tok/s (was ~73)
- **Generation** (write code, greedy): 160~177 tok/s
- **Correctness**: Verified by split perplexity: llama.cpp prefill half, hon6t continues, differs by only 0.3%

### Integrating with Claude Code

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8093
export ANTHROPIC_API_KEY=sk-test  # arbitrary
claude
```

Tool calling: llama-server enforces strict syntax for tool calls; hon6t checks syntax before yielding each token, proceeds if valid, falls back to llama.cpp if invalid.

### Multi-slot (2026-12-08)

When several streams generate at once, the tokens each stream needs to verify this step are packed into one batch, so **the weights are read once** (`forward_multi` / `hon6_decode_multi`). KV and DeltaNet state stay per stream. Up to 16 rows per step; draft length per stream follows its live acceptance rate.

- New sampling kernel (histogram + candidate set, `k_sample_k`): sampling time at 4 streams drops to ~1/6, bit-identical to the old kernel (`HON6_SAMP_OLD=1` switches back)
- When one stream finishes it returns immediately; the remaining streams are re-synced together in one llama_batch
- A newly arriving request preempts generation, gets prefilled by llama.cpp, then joins the batch

Total throughput (tok/s, 512 tokens per stream, same machine and model):

| Scenario | stock llama.cpp | hon6 |
|---|---|---|
| 1 stream code / prose / sampled | 52 / 53 / 53 | 156 / 93 / 89 |
| 2 streams | 83 / 82 / 79 | 156 / 127 / 100 |
| 4 streams | 120 / 150 / 124 | 163 / 156 / 132 |

At 4 streams a step is ~8 rows and ~40 ms, close to the bandwidth limit, so the gap narrows.

### Q8_0

Generation kernels support Q8_0 experts, dense layers and token embeddings (`k_embed_q80`). Same-machine comparison, Q8_0 (55.9G) vs Q4 (44.4G): Q4 decodes 34–44% faster, prefills 28–34% faster and uses 11G less VRAM; six lm-evaluation-harness tasks plus our 33-task agent suite score the same within noise.

### Limitations

- Article generation ~84 tok/s (sampled): prose has nothing to copy from, and the 2nd chained MTP draft is accepted only ~40% of the time; going further needs a trained multi-token draft head like halogen's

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
