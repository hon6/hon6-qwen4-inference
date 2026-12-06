# tools/hon6 — hon6t 生成工具

## 中文

### hon6t 是什么

hon6t 是自写的单路生成程序（decode），使用 HIP 手写内核 + MTP 草稿机制，不走 ggml 图。专门针对 Qwen4-35B-A3B 架构优化，仅支持该模型。

### 开关说明

**必填：**
- `HON6_MODEL=<路径>`：模型文件路径（GGUF 格式）

**生成配置：**
- `HON6_NDRAFT`（默认 1）：草稿数。设置为 0 时不使用 MTP（多 token 预测）草稿机制。
- `HON6_CTX`（默认 8192）：上下文长度。
- `HON6_MTP_NV`（默认 65536）：MTP 草稿词表截断大小。

**测试和调试：**
- `HON6_FAKEPOS`：用于长上下文测速，前 P 个位置的 K/V 置零、索引键随机，用来在没有长提示词的情况下测长上下文生成速度（内存照常分配）。
- `HON6_NOGRAPH=1`：关闭 HIP 图优化，改用内核直接调度（性能分析时使用）。

### 基本用法

```
HON6_MODEL=q4-dense4.gguf build-hon6/bin/hon6t "提示词" 256
```

其中 `256` 是生成的 token 数。

### 进阶用法

**不使用 MTP 草稿：**
```
HON6_MODEL=q4-dense4.gguf HON6_NDRAFT=0 hon6t "提示词" 256
```

**长上下文生成测速（前 50 万个位置用假 KV）：**
```
HON6_MODEL=q4-dense4.gguf HON6_CTX=524288 HON6_FAKEPOS=500000 hon6t "提示词" 256
```

**性能分析模式（禁用 HIP 图）：**
```
HON6_MODEL=q4-dense4.gguf HON6_NOGRAPH=1 hon6t "提示词" 256
```

---

## English

### What is hon6t

hon6t is a custom single-stream generation program (decode) using hand-written HIP kernels and MTP (Multi-Token Prediction) drafting mechanism, operating outside the ggml graph. Optimized specifically for Qwen4-35B-A3B architecture and supports only this model.

### Environment Variables

**Required:**
- `HON6_MODEL=<path>`：Path to model file (GGUF format)

**Generation Configuration:**
- `HON6_NDRAFT` (default 1): Number of drafts. Set to 0 to disable MTP (Multi-Token Prediction).
- `HON6_CTX` (default 8192): Context length.
- `HON6_MTP_NV` (default 65536): MTP draft vocabulary truncation size.

**Testing and Debugging:**
- `HON6_FAKEPOS`: For long-context benchmarking, zero the K/V of the first P positions (random indexer keys) to measure long-context decode speed without a long prompt (memory is still allocated).
- `HON6_NOGRAPH=1`: Disable HIP graph optimization, use direct kernel scheduling instead (for performance analysis).

### Basic Usage

```
HON6_MODEL=q4-dense4.gguf build-hon6/bin/hon6t "prompt" 256
```

Where `256` is the number of tokens to generate.

### Advanced Usage

**Without MTP drafts:**
```
HON6_MODEL=q4-dense4.gguf HON6_NDRAFT=0 hon6t "prompt" 256
```

**Long-context generation benchmark (first 500k positions filled with fake KV):**
```
HON6_MODEL=q4-dense4.gguf HON6_CTX=524288 HON6_FAKEPOS=500000 hon6t "prompt" 256
```

**Performance profiling mode (disable HIP graph):**
```
HON6_MODEL=q4-dense4.gguf HON6_NOGRAPH=1 hon6t "prompt" 256
```
