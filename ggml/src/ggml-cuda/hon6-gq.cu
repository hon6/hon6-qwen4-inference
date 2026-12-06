// hon6：接入 gufo（MIT）的量化直读 WMMA GEMM，读入阶段 Q4_K/Q5_K/Q6_K 稠密矩阵乘用
// 本文件单独以 -mwavefrontsize64 编译（见 ggml-hip/CMakeLists.txt），不能包含 ggml-cuda 的公共头
#include "hon6-gq.h"
#include <algorithm>
#include <cstdlib>
#include "src/models/qwen/hip/kernels/prefill_quant_gemm.hpp"

using namespace gufo;
using namespace gufo::hip;

// 激活量化成 gufo 的 16 token 分块布局（带每块和）：8 个线程管一个 32 元素块，每线程 4 个值（float4 读、char4 写）
static __global__ void __launch_bounds__(256) hon6_gq_quant_act(const float * __restrict__ x, int64_t sx, void * __restrict__ y, size_t batch, size_t k) {
    const size_t nb = k / 32, g = (size_t) blockIdx.x * 32 + (threadIdx.x >> 3), j = threadIdx.x & 7;
    if (g >= batch * nb) return;
    const size_t tok = g / nb, blk = g % nb;
    const float4 v = *(const float4 *) (x + tok * sx + blk * 32 + j * 4);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 8));
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    char4 q; q.x = (int8_t) roundf(v.x * id); q.y = (int8_t) roundf(v.y * id); q.z = (int8_t) roundf(v.z * id); q.w = (int8_t) roundf(v.w * id);
    int qs = (int) q.x + q.y + q.z + q.w;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) qs += __shfl_xor(qs, o, 8);
    const size_t tt = tok / kQ8ActTileTokens, tl = tok % kQ8ActTileTokens;
    int8_t * tile = Q8ActTile(y, nb, tt, blk);
    const size_t e = j * 4, half = e >> 4, pos = e & 15;
    *(char4 *) (tile + half * 256 + tl * 16 + pos) = q;
    if (j == 0) {
        *(float *) (tile + kQ8ActScaleOffset + tl * sizeof(float)) = d;
        Q8ActSumSidecar(y, batch, k)[((tt * nb) + blk) * kQ8ActTileTokens + tl] = d * (float) qs;
    }
}

bool hon6_gq_type_ok(int t) { return t == 12 || t == 13 || t == 14; }

size_t hon6_gq_act_bytes(int64_t batch, int64_t k) { return Q8ActTiledBytes(batch, k) + Q8ActSumBytes(batch, k); }

void hon6_gq_mul_mat(int t, const void * w, const float * x, int64_t sx, void * xq, float * y,
                     int64_t m, int64_t k, int64_t batch, hipStream_t st) {
    hon6_gq_quant_act<<<(batch * (k / 32) + 31) / 32, 256, 0, st>>>(x, sx, xq, batch, k);
    // 块太少（输出维度小）时按 K 拆分，结果原子累加
    const int64_t nblk = ((batch + 127) / 128) * ((m + 127) / 128);
    static const int target = getenv("HON6_GQ_BLK") ? atoi(getenv("HON6_GQ_BLK")) : 160;
    int splits = 1;
    if (nblk < target) splits = (int) std::min<int64_t>((target + nblk - 1) / nblk, k / 256);
    if (splits > 1) (void) hipMemsetAsync(y, 0, (size_t) batch * m * sizeof(float), st);
    const dim3 g((batch + 127) / 128, (m + 127) / 128, splits);
    switch (t) {
        case 12: WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 4, 1, core::GgmlType::kQ4_K, 64><<<g, 256, 0, st>>>(w, xq, y, batch, m, k, splits); break;
        case 13: WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 4, 1, core::GgmlType::kQ5_K, 64><<<g, 256, 0, st>>>(w, xq, y, batch, m, k, splits); break;
        case 14: WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 4, 1, core::GgmlType::kQ6_K, 64><<<g, 256, 0, st>>>(w, xq, y, batch, m, k, splits); break;
    }
}

// ---------------- MoE down：按专家压缩 token，gufo 量化 GEMM 的路由模式 ----------------
#ifndef HON6_MD_BN
#define HON6_MD_BN 64
#endif
static constexpr int MD_BN = HON6_MD_BN;   // 每块 token 数（平均每专家约 64 个槽；试过 128 更慢）

static __global__ void md_count(const int32_t * __restrict__ ids, int64_t si, int U, int T, uint32_t * __restrict__ counts, int32_t * __restrict__ idc) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= T * U) return;
    const int e = ids[(s / U) * si + s % U];
    idc[s] = e;
    atomicAdd(counts + e, 1u);
}
// 前缀和（每专家补到 MD_BN）、块表、游标清零
static __global__ void md_bounds(const uint32_t * __restrict__ counts, int32_t * __restrict__ bounds, int32_t * __restrict__ cursors,
                                 int32_t * __restrict__ tiles, int E, int cap) {
    __shared__ int base[1025];
    if (threadIdx.x == 0) {
        int o = 0;
        for (int e = 0; e < E; ++e) { base[e] = o; o += (counts[e] + MD_BN - 1) / MD_BN; }
        base[E] = o;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        bounds[e] = base[e] * MD_BN; cursors[e] = 0;
        for (int j = base[e]; j < base[e + 1]; ++j) tiles[j] = e | (j << 16);
    }
    for (int i = base[E] + threadIdx.x; i < cap; i += blockDim.x) tiles[i] = -1;
}
static __global__ void md_scatter(const int32_t * __restrict__ idc, const int32_t * __restrict__ bounds, int32_t * __restrict__ cursors,
                                  int32_t * __restrict__ rows, int n) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const int e = idc[s];
    rows[bounds[e] + atomicAdd(cursors + e, 1)] = s;
}
// 按压缩行聚集激活并量化成 gufo 分块布局；rows[r] < 0 的行写 0
static __global__ void __launch_bounds__(256) md_quant(const float * __restrict__ x, const int32_t * __restrict__ rows, void * __restrict__ y,
                                                       size_t batch, size_t k) {
    const size_t nb = k / 32, g = (size_t) blockIdx.x * 32 + (threadIdx.x >> 3), j = threadIdx.x & 7;
    if (g >= batch * nb) return;
    const size_t tok = g / nb, blk = g % nb;
    const int src = rows[tok];
    const float4 v = src >= 0 ? *(const float4 *) (x + (size_t) src * k + blk * 32 + j * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 8));
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    char4 q; q.x = (int8_t) roundf(v.x * id); q.y = (int8_t) roundf(v.y * id); q.z = (int8_t) roundf(v.z * id); q.w = (int8_t) roundf(v.w * id);
    int qs = (int) q.x + q.y + q.z + q.w;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) qs += __shfl_xor(qs, o, 8);
    const size_t tt = tok / kQ8ActTileTokens, tl = tok % kQ8ActTileTokens;
    int8_t * tile = Q8ActTile(y, nb, tt, blk);
    const size_t e = j * 4;
    *(char4 *) (tile + (e >> 4) * 256 + tl * 16 + (e & 15)) = q;
    if (j == 0) {
        *(float *) (tile + kQ8ActScaleOffset + tl * sizeof(float)) = d;
        Q8ActSumSidecar(y, batch, k)[((tt * nb) + blk) * kQ8ActTileTokens + tl] = d * (float) qs;
    }
}

struct MdLay { size_t counts, idc, bounds, cursors, rows, tiles, xq, total; int64_t cap_rows, cap_tiles; };
static MdLay md_lay(int64_t T, int64_t U, int64_t E, int64_t F) {
    MdLay l{}; size_t o = 0; auto put = [&](size_t b) { size_t r = o; o += (b + 255) / 256 * 256; return r; };
    l.cap_tiles = (T * U + MD_BN - 1) / MD_BN + E;
    l.cap_rows = l.cap_tiles * MD_BN;
    l.counts = put(E * 4); l.idc = put(T * U * 4); l.bounds = put(E * 4); l.cursors = put(E * 4);
    l.rows = put(l.cap_rows * 4); l.tiles = put(l.cap_tiles * 4); l.xq = put(Q8ActTiledBytes(l.cap_rows, F) + Q8ActSumBytes(l.cap_rows, F));
    l.total = o; return l;
}
size_t hon6_moe_down_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F) { (void) H; return md_lay(T, U, E, F).total; }

bool hon6_moe_down(int wtype, const void * w, const float * x, const int32_t * ids, int64_t si, float * y,
                   int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st) {
    if (wtype != 14 || F % 256 != 0 || E > 1024) return false;
    const MdLay l = md_lay(T, U, E, F);
    char * s = (char *) scratch;
    uint32_t * counts = (uint32_t *) (s + l.counts); int32_t * idc = (int32_t *) (s + l.idc), * bounds = (int32_t *) (s + l.bounds);
    int32_t * cursors = (int32_t *) (s + l.cursors), * rows = (int32_t *) (s + l.rows), * tiles = (int32_t *) (s + l.tiles); void * xq = s + l.xq;
    const int n = (int) (T * U);
    (void) hipMemsetAsync(counts, 0, E * 4, st);
    (void) hipMemsetAsync(rows, 0xff, l.cap_rows * 4, st);
    md_count<<<(n + 255) / 256, 256, 0, st>>>(ids, si, (int) U, (int) T, counts, idc);
    md_bounds<<<1, 256, 0, st>>>(counts, bounds, cursors, tiles, (int) E, (int) l.cap_tiles);
    md_scatter<<<(n + 255) / 256, 256, 0, st>>>(idc, bounds, cursors, rows, n);
    md_quant<<<(l.cap_rows * (F / 32) + 31) / 32, 256, 0, st>>>(x, rows, xq, l.cap_rows, F);
    const size_t rb = (size_t) F / 256 * 210;   // Q6_K 行字节
    const dim3 g((H + 127) / 128, l.cap_tiles, 1);
    WKQuantA8BlockedWmmaGEMMKernel<128, MD_BN, 2, 4, 1, core::GgmlType::kQ6_K, 64><<<g, 256, 0, st>>>(
        w, xq, y, l.cap_rows, H, F, 1, tiles, rows, rb * H);
    return true;
}
