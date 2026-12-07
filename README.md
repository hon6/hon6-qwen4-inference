# hon6-qwen4-inference

Qwen4-35B-A3B 在 AMD Ryzen AI Max+ 395 上的优化推理框架。

[English](README.en.md)

## 简介

hon6 是基于 llama.cpp 的分支，针对 AMD Ryzen AI Max+ 395（Strix Halo，gfx1151）优化，用来把 Qwen4-35B-A3B（架构名 qwen4exp）跑快。

### 两个组成部分

1. **改过的 llama.cpp**（ggml HIP 后端 + qwen4exp 模型图）：负责读入（prefill），llama-server、llama-bench、llama-perplexity 等原工具都能用。
2. **tools/hon6/hon6t**：自写的单路生成程序（decode），HIP 手写内核 + MTP 草稿，不走 ggml 图。

### 适用硬件与范围限制

- 仅在 AMD Ryzen AI Max+ 395（Strix Halo，gfx1151，RDNA 3.5 iGPU）上测试验证。
- 其他 RDNA3/3.5（gfx1100~1103、gfx1150~1152）上 WMMA 内核能编译，但性能和正确性未测试。
- CDNA/Instinct、NVIDIA、Vulkan 未适配。
- hon6t 仅支持 Qwen4-35B-A3B。

## 性能

所有数据在 BIOS 性能模式、ub=4096、测前整理内存的条件下测得，使用同一模型文件。

### 读入性能

| 上下文 | 原版 llama.cpp（同一上游版本，ROCm） | hon6 |
|--------|-------------------|------|
| 4K     | 1150              | 2846 |
| 32K    | 913               | 2583 |
| 128K   | 509               | 2369 |
| 512K   | 未测              | 2047 |

读入性能使用命令 `llama-bench -p N -n 0 -ub 4096 -b 4096 -fa 1` 测量。

![读入速度](docs/hon6/img/h6_prefill.png)

### 生成性能

- 原版 llama-bench tg128：49.9 tok/s
- hon6t 不带草稿：79 tok/s
- hon6t + MTP 1 个草稿（中文长文）：约 94 tok/s

### 带宽说明

实测读带宽峰值约 212GB/s（连续读），矩阵乘向量大矩阵 216~227GB/s，1MB 级小矩阵 88~138GB/s。每 token 读约 2.19GB，理论上限约 97 tok/s，hon6t 达到约 81%。

![生成速度与带宽上限](docs/hon6/img/h6_decode.png)

![不同大小矩阵的实测带宽](docs/hon6/img/h6_bw.png)

### 质量

PPL：16K 上下文 8.8137，64K 上下文 10.6610。每项优化开/关前后对比，PPL 逐位一致或在测量噪声内。

## 实验记录

**与 gufo 0.40 的同机对比**（2026-12-06）：读入 gufo 快 17%~32%（Q4_K_XL：gufo 3163/3226/2979 vs hon6 2707/2453/2281，4K/32K/128K）；生成 hon6t + dense4 更快（79.6，MTP 103.6；gufo 58.1，MTP 73.1），同一份 Q4_K_XL 上 gufo 更快。详见实验记录第 12 节。

所有尝试（包括没用的）、踩过的坑和完整实验数据见 [docs/hon6/experiments.md](docs/hon6/experiments.md)。

![512K 读入时间分布](docs/hon6/img/h6_prof.png)

![内存碎片的影响](docs/hon6/img/h6_frag.png)

## 环境要求

- Linux（测试环境：Ubuntu，内核 7.0）
- ROCm 7.13 或更高（需支持 gfx1151）
- 建议调大 GTT（如 124GiB）
- BIOS 性能模式
- 长上下文前运行内存整理和设置 compaction_proactiveness（见性能建议章节）

## 编译

```
cmake -B build-hon6 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
      -DCMAKE_HIP_FLAGS=-DGGML_HIP_NO_KPRO -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      -DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++
cmake --build build-hon6 -j
```

编译产物：
- `build-hon6/bin/llama-server`
- `build-hon6/bin/llama-bench`
- `build-hon6/bin/llama-perplexity`
- `build-hon6/bin/hon6t`

## 准备模型

1. 获取 Qwen/Qwen4-35B-A3B 权重（Hugging Face）
2. 用本仓库 `convert_hf_to_gguf.py` 转换为 GGUF
3. 用 `llama-quantize` 按 `tools/hon6/recipes/q4-dense4.txt` 量化：

```
llama-quantize --imatrix imatrix.dat --tensor-type-file tools/hon6/recipes/q4-dense4.txt \
               --output-tensor-type q4_K --token-embedding-type q4_K model-bf16.gguf q4-dense4.gguf Q4_K_M
```

量化方案：
- 稠密层：Q4_K
- 专家 gate/up：Q5_K
- 专家 down：Q6_K
- PLE 表：Q8_0
- 配 imatrix

模型文件约 44GiB。PLE 大表（per_layer_token_embd，约 21.8GB）放主机内存，运行时加 `-ot "per_layer_token_embd.weight=CPU"` 参数。

## 运行

### 读入服务

```
llama-server -m q4-dense4.gguf -ngl 999 -fa 1 -ub 4096 -b 4096 -c 262144 -ot "per_layer_token_embd.weight=CPU"
```

### 基准测试

```
llama-bench -m q4-dense4.gguf -ngl 999 -fa 1 -p 4096 -n 0 -ub 4096 -b 4096 -ot "per_layer_token_embd.weight=CPU"
```

### 生成（hon6t）

```
HON6_MODEL=q4-dense4.gguf build-hon6/bin/hon6t "提示词" 256
```

不带草稿：
```
HON6_MODEL=... HON6_NDRAFT=0 hon6t "..." 256
```

长上下文生成测速：
```
HON6_MODEL=... HON6_CTX=524288 HON6_FAKEPOS=500000 hon6t "..." 256
```

运行时库路径设置：
```
export LD_LIBRARY_PATH=build-hon6/bin:$ROCM_PATH/lib
```

## 性能建议

### 内存整理

长上下文前运行内存整理可显著提升性能：

```
echo 1 | sudo tee /proc/sys/vm/compact_memory
```

内存碎片会让带宽内核慢 20~50%，生成可从 79 tok/s 掉到约 44 tok/s。

### compaction_proactiveness

长上下文建议关闭后台内存整理，否则会打断 GPU 队列：

```
echo 0 | sudo tee /proc/sys/vm/compaction_proactiveness
```

### BIOS 性能模式

性能测试需启用 BIOS 性能模式。

### GTT 配置

建议调大 GTT 大小（如调至 124GiB）。

## 环境变量开关

### 主要优化

| 开关 | 默认 | 作用 |
|------|------|------|
| HON6_I8 | 开 | int8 WMMA 矩阵乘 |
| HON6_I8_MIN | - | int8 最小 token 数 |
| HON6_I8_AQ | 开 | 激活量化结果两槽缓存复用 |
| HON6_I8_F16 | 开 | f32/f16/bf16 权重（路由、索引器 q/k）转 int8 |
| HON6_MOE_SHX | 开 | MoE 共享专家门并进加权求和 |
| HON6_MOE_H16 | 开 | MoE gate/up 中间结果 f16 直连 down |
| HON6_SPARSE | 开 | 稀疏注意力内核 |
| HON6_SA_TT | 5 | 稀疏注意力版本选择（5 = 16 token 并集排序 + 8 token 块） |
| HON6_TOPKS | 开 | 长上下文选前 k（抽样定阈值） |
| HON6_LIW | 开 | 索引器 WMMA 版 |
| HON6_LI_SW | 开 | 网格交换 |
| HON6_LI_RNG | 开 | 区间掩码 |
| HON6_HCPN | 开 | 超连接合并 + RMSNorm 融合 |

默认关闭的实验开关（试过没有收益，代码保留）：`HON6_LIF`（索引器与选前 k 融合）、`HON6_GDN2`（分块并行 GDN）、`HON6_TOPK2`（两遍选前 k）、`HON6_GDN_L2F`（q/k 归一化并入卷积）、`HON6_RES_BF16SIM`（模拟残差 bf16 精度）。

### hon6t 生成开关

| 开关 | 默认 | 作用 |
|------|------|------|
| HON6_MODEL | 必填 | 模型文件路径 |
| HON6_NDRAFT | 1 | 草稿数（0 = 不用 MTP） |
| HON6_CTX | 8192 | 上下文长度 |
| HON6_FAKEPOS | - | 长上下文测速：前 P 个位置填假 KV |
| HON6_MTP_NV | 65536 | MTP 草稿词表截断 |

### 调试开关

| 开关 | 作用 |
|------|------|
| HON6_OPDUMP | 列出指定类型算子的图节点（值为算子名） |
| HON6_I8_QDBG | 列出单独做激活量化的矩阵乘 |
| HON6_TOPKS_DBG | 打印抽样选前 k 的兜底行数 |
| HON6_LIF_DBG | 打印融合选前 k 的候选数与兜底行数 |
| HON6_KP_T | 打印索引器掩码填充耗时 |
| HON6_NOGRAPH | 关 HIP 图（剖析用） |

## 已知限制

- 读入在长上下文下仍明显低于短上下文（512K 约 2047 tok/s）。
- 单路生成受内存带宽限制：不带草稿的理论上限约 97 tok/s；要到 200 tok/s 需要约 440GB/s 带宽，超出这台机器的硬件能力。
- 常驻内核模式（hon6t HON6_P=1）在多 token 读入时会卡死，默认关闭。
- 长上下文生成受 GPU 队列被内核驱逐影响，需要关闭 compaction_proactiveness。
- 仅在一台机器上验证；没有自动化测试，正确性靠 PPL 对比。

## 试过无效的优化

这些优化方案经测试无效或有负效果，可供参考避坑：

- 索引器+选前 k 融合：慢 0.5%
- 稀疏注意力的 Q 放进寄存器：寄存器溢出，该内核慢 2 倍
- 常驻内核：无收益
- 权重预取：无收益
- MoE gate/up 改 int8：更慢
- 残差改 bf16（按精度模拟评估）：PPL +0.46%，按读写量估算只快约 3%，没有实现
- GDN 分块并行：更慢

## 致谢与许可证

本项目基于 llama.cpp（上游 commit 72a780e6a，ggml-org/llama.cpp），采用 MIT 许可证。

第三方代码：ggml/src/ggml-cuda/vendor/gufo（gufo 项目 MoE 内核，MIT），保留原 LICENSE。

保留上游 llama.cpp LICENSE。
