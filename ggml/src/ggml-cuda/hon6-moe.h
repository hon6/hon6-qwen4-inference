// hon6：gufo（MIT）路由专家成对 gate/up GEMM 的接口（实现见 hon6-moe.cu，不引 ggml 头）
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

size_t hon6_moe_gu_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F);
// x [T][H] f32（行距 sx），ids [T][U] i32（行距 si），gate/up [E][F][H] Q4_K/Q5_K（ggml_type 12/13）
// dst [T][U][F] f32 = silu(gate·x) * (up·x)；返回 false 表示不支持
bool hon6_moe_gu(int wtype, const void * gate, const void * up, const float * x, int64_t sx, const int32_t * ids, int64_t si,
                 float * dst, int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st, bool out_h16 = false);
