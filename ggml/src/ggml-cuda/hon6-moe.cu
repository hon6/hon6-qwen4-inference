// hon6：MoE gate/up 读入走 gufo 的路由 F16 WMMA 成对 GEMM（按专家排序压缩，一次算 gate 和 up 并做 SwiGLU）
#include "hon6-moe.h"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_fp16.h>
#include <vector>
#include <cstdio>
#define H6F(m) do { fprintf(stderr, "hon6_moe_gu: %s (%s)\n", m, hipGetErrorString(hipGetLastError())); return false; } while (0)

using namespace gufo::models::qwen38_flash_next::rocm;

static constexpr int HON6_MOE_TILE = 128, HON6_MOE_PAD = 16;

static __global__ void hon6_moe_prep(const float * __restrict__ x, int64_t sx, __half * __restrict__ x16, const int32_t * __restrict__ ids, int64_t si,
                                     int32_t * __restrict__ ids_c, int H, int U) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) x16[(int64_t) t * H + i] = __float2half(x[t * sx + i]);
    if (threadIdx.x < U) ids_c[t * U + threadIdx.x] = ids[t * si + threadIdx.x];
}
static __global__ void hon6_moe_out(const __half * __restrict__ a, float * __restrict__ d, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const __half2 p = *(const __half2 *) (a + i), q = *(const __half2 *) (a + i + 2);
        *(float4 *) (d + i) = make_float4(__low2float(p), __high2float(p), __low2float(q), __high2float(q));
    } else for (int64_t j = i; j < n; ++j) d[j] = __half2float(a[j]);
}

static __global__ void hon6_moe_tiles(const uint32_t * __restrict__ counts, int32_t * __restrict__ tiles, int E, int cap) {
    __shared__ int base[1024];
    // 每个专家的块数 → 前缀和（E ≤ 1024，单线程串行足够快）
    if (threadIdx.x == 0) {
        int o = 0;
        for (int e = 0; e < E; ++e) { base[e] = o; const int p = (counts[e] + HON6_MOE_PAD - 1) / HON6_MOE_PAD * HON6_MOE_PAD; o += (p + HON6_MOE_TILE - 1) / HON6_MOE_TILE; }
        base[E] = o;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        for (int j = 0; j < base[e + 1] - base[e]; ++j) tiles[base[e] + j] = e | (j << 16);
    for (int i = base[E] + threadIdx.x; i < cap; i += blockDim.x) tiles[i] = -1;
}

struct Lay { size_t x16, ids, counts, bounds, cursors, rt, rs, tiles, act, total; int64_t rows, tcap; };
static Lay lay(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F) {
    Lay l{}; size_t o = 0; auto put = [&](size_t b) { size_t r = o; o += (b + 255) / 256 * 256; return r; };
    l.rows = RoutedCompactRows(T * U, E);
    l.tcap = (T * U + E * (HON6_MOE_PAD - 1)) / HON6_MOE_PAD + E + 1;
    l.x16 = put(T * H * 2); l.ids = put(T * U * 4); l.counts = put(E * 4); l.bounds = put((E + 1) * 4); l.cursors = put(E * 4);
    l.rt = put(l.rows * 4); l.rs = put(l.rows * 4); l.tiles = put(l.tcap * 4); l.act = put(T * U * F * 2); l.total = o;
    return l;
}

size_t hon6_moe_gu_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F) { return lay(T, U, E, H, F).total; }

bool hon6_moe_gu(int wtype, const void * gate, const void * up, const float * x, int64_t sx, const int32_t * ids, int64_t si,
                 float * dst, int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st, bool out_h16) {
    if ((wtype != 12 && wtype != 13) || H % 256 != 0 || U > 64 || E > 1023) H6F("形状");
    const WeightType wt = wtype == 12 ? WeightType::kQ4_K : WeightType::kQ5_K;
    const Lay l = lay(T, U, E, H, F);
    char * s = (char *) scratch;
    __half * x16 = (__half *) (s + l.x16); int32_t * idc = (int32_t *) (s + l.ids); uint32_t * counts = (uint32_t *) (s + l.counts);
    int32_t * bounds = (int32_t *) (s + l.bounds), * cursors = (int32_t *) (s + l.cursors), * rt = (int32_t *) (s + l.rt), * rs = (int32_t *) (s + l.rs);
    int32_t * tiles = (int32_t *) (s + l.tiles); __half * act = out_h16 ? (__half *) dst : (__half *) (s + l.act);
    hon6_moe_prep<<<T, 256, 0, st>>>(x, sx, x16, ids, si, idc, (int) H, (int) U);
    ExpertCounts(idc, counts, T, E, U, st);
    // 块表在 GPU 上排（读入跑在 HIP 图捕获里，不能主机同步），网格按上限发射，多余项 -1
    hon6_moe_tiles<<<1, 256, 0, st>>>(counts, tiles, (int) E, (int) l.tcap);
    const uint32_t nt = (uint32_t) l.tcap;
    RoutedCompact(idc, counts, bounds, cursors, rt, rs, T, U, E, st);
    if (!RoutedGatedF16Gemm(gate, up, wt, x16, tiles, nt, HON6_MOE_TILE, bounds, rt, rs, act, F, H, st)) H6F("GEMM");
    const int64_t n = T * U * F;
    if (out_h16) return true;   // 下游 MOE_DOWN 直接读 f16
    hon6_moe_out<<<(n / 4 + 255) / 256, 256, 0, st>>>(act, dst, n);
    return true;
}
