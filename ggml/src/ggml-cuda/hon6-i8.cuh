#pragma once
#include "common.cuh"
// hon6：读入阶段稠密矩阵乘走 int8 粗缩放 GEMM；不适用时返回 false
bool hon6_i8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// hon6：hc_up 矩阵乘 + 门控 hc_pre 融合（权重行重排），不适用时返回 false
bool hon6_i8_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, float scale);
// hon6：登记 xn（key = f32 xn 的地址）的 int8 副本缓冲区，返回 false 表示不登记（调用方只写 f32）
bool hon6_i8_xq_prepare(cudaStream_t st, const void * key, int64_t N, int64_t K, int8_t ** q, float ** sc);
// int8 片段布局里第 r 行第 k 列的字节偏移（KB = K/32）
static __device__ __forceinline__ int64_t hon6_i8_off(int64_t r, int64_t k, int64_t KB) {
    const int64_t kb = k >> 5, kk = k & 31;
    return ((((r >> 4) * KB + kb) * 32 + (r & 15) + (kk & 16)) << 4) + (kk & 15);
}
// hon6：MoE down 走 int8（专家权重首用时转换）；不适用返回 false
bool hon6_i8_moe_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void hon6_i8_xq_set_nof32(const void * key);
void hon6_i8_xq_materialize(const void * key, cudaStream_t st);
bool hon6_i8_xq_is_nof32(const void * key);
void hon6_i8_xq_note_write(const void * p, size_t n);
bool hon6_i8_moe_gu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void hon6_i8_aq_reset();
void hon6_i8_aq_note_write(const void * p, size_t n);
void hon6_moe_shx_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool hon6_i8_aq_reserve(cudaStream_t st, int64_t N, int64_t K, int8_t ** q, float ** sc, int * slot);
void hon6_i8_aq_commit(int slot, const void * key, int64_t N, int64_t K, int64_t sx);
bool hon6_moe_out_h16(const ggml_tensor * gu);
bool hon6_moe_in_h16(const ggml_tensor * down);
void hon6_moe_h16_to_f32(ggml_backend_cuda_context & ctx, const void * src, float * dst, int64_t n);

// gufo v0.40 路由 down（HON6_MOE40=1）；不适用时返回 false
bool hon6_moe40_down_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// MoE 收尾融合：原样输出的 f16 专家行（[T][8][H]）、路由权重 [T][8]、共享专家 sh [T][H] 与门 sg [T]
struct hon6_moe_raw_t { const void * dst; const half * yh; const float * w; const float * sh; const float * sg; int T, H; };
const hon6_moe_raw_t * hon6_moe_raw_find(const void * dst);
void hon6_moe_raw_clear();
