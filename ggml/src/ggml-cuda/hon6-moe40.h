#pragma once
// hon6：gufo v0.40 千问4 路由专家 GEMM（读入用）
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
size_t hon6_moe40_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F);
// gate/up + SwiGLU，act 输出 f16 [T*U][F]（按槽位 t*U+k）
bool hon6_moe40_gu(int wtype, const void * gate, const void * up, const float * x, int64_t sx, const int32_t * ids, int64_t si,
                   __half * act, int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st);
// down：x 为 [T*U][F]（f16 或 f32），输出 yh f16 [T*U][H]；Q6_K 首次使用时转 Q8_0（捕获中且未缓存返回 false）
bool hon6_moe40_down(int wtype, const void * w, const void * x, bool x_h16, const int32_t * ids, int64_t si, __half * yh,
                     int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st);
// GDN 读入融合：conv 行 [T][2*kh*128 + vh*128]、beta_alpha [T][beta vh | alpha vh]、z 行距 z_stride；state 原地更新，out [T][vh*128]
bool hon6_gdn40_run(const float * conv, const float * ba, const float * a, const float * dt, const float * z, int64_t z_stride,
                    const float * norm_w, float * state, float * out, int64_t T, int k_heads, int v_heads, float eps, hipStream_t st);
// gufo v0.40 稀疏窗口 WMMA 注意力：q [T][16*256] f32、k/v [pos][2*256] f16、mask [T][mask_words]（位 p = 第 p 个 4 token 块）
bool hon6_sa40_run(const float * q, const __half * k, const __half * v, const uint32_t * mask, uint32_t mask_words, float * out,
                   uint32_t n_tok, const int32_t * pos, hipStream_t st);
