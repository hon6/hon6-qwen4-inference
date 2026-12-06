#pragma once
#include "common.cuh"
// qwen4-opt：Q4_K 权重 × F32 向量的矩阵-向量乘（不先把向量量化成 q8_1，省一个内核）
bool qwen_mmv_q4k_f32_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void qwen_mmv_q4k_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
