// hon6：gufo 量化直读 WMMA GEMM 的接口（实现 hon6-gq.cu 单独用 wave64 编译，不引 ggml 头）
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

// ggml_type 编号：Q4_K=12、Q5_K=13、Q6_K=14
bool   hon6_gq_type_ok(int ggml_type);
size_t hon6_gq_act_bytes(int64_t batch, int64_t k);
// y[t*m + r] = sum_k W[r, k] * x[t*sx + k]；W 为 GGUF 原始块，xq 为 hon6_gq_act_bytes 大小的临时区
void   hon6_gq_mul_mat(int ggml_type, const void * w, const float * x, int64_t sx, void * xq, float * y,
                       int64_t m, int64_t k, int64_t batch, hipStream_t st);

// MoE down（路由）：x [T*U][F] f32（槽位顺序），ids [T][U]（行距 si），w [E][H][F] Q6_K；y [T*U][H]
size_t hon6_moe_down_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F);
bool   hon6_moe_down(int wtype, const void * w, const float * x, const int32_t * ids, int64_t si, float * y,
                     int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st);
