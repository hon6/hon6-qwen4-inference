// hon6：生成路径融合内核 v2（基于 mv2 点积库：f16 输入 + dot2）
#pragma once
#include "hon6-fused.cuh"
#include "hon6-mv2.cuh"

namespace hon6 {

// ---------- 超连接降维：lo[r] = W_r·(res*rms*w)/HC，同时输出 rms ----------
template <int W>
__global__ void __launch_bounds__(256) k2_hc_down(const float * __restrict__ res, const float * __restrict__ w_norm,
        const uint8_t * __restrict__ Wt, int64_t rbytes, int nlo, float * __restrict__ lo, float * __restrict__ rms_out, float eps) {
    __shared__ uint4 xh[HD / 8];
    __shared__ float s16[HD / 16];
    __shared__ float red[8], rr[HC];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        const int s = wave >> 1;
        float ss = 0.f;
        for (int i = (wave & 1) * 32 + lane; i < NE; i += 64) { const float v = res[s * NE + i]; ss += v * v; }
        ss = wave_sum(ss);
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        if (threadIdx.x < HC) rr[threadIdx.x] = rsqrtf((red[2 * threadIdx.x] + red[2 * threadIdx.x + 1]) / NE + eps);
        __syncthreads();
    }
    stage_x(xh, s16, HD, [&](int i) { return res[i] * rr[i / NE] * w_norm[i]; });
    if (blockIdx.x == 0 && threadIdx.x < HC) rms_out[threadIdx.x] = rr[threadIdx.x];
    __syncthreads();
    for (int r = blockIdx.x * 8 + wave; r < nlo; r += gridDim.x * 8) {
        const float v = wave_sum(wave_row_dot<W, 2>(Wt + (int64_t) r * rbytes, HD / 256, xh, s16));
        if (lane == 0) lo[r] = v / HC;
    }
}

// ---------- 超连接升维 + 混合：一个波管一个 d，4 组 lane 各算一路 ----------
template <int W>
__global__ void __launch_bounds__(256) k2_hc_up_mix(const float * __restrict__ lo, const uint8_t * __restrict__ Wt, int64_t rbytes,
        const float * __restrict__ res, const float * __restrict__ rms, const float * __restrict__ w_norm, float * __restrict__ mixed, _Float16 * __restrict__ mixed16) {
    __shared__ uint4 xh[32];
    __shared__ float s16[16];
    stage_x(xh, s16, 256, [&](int i) { return siluf(lo[i]); });
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, s = lane >> 3;
    for (int d = blockIdx.x * 8 + wave; d < NE; d += gridDim.x * 8) {
        const auto p = Q2<W>::load(Wt + (int64_t) (s * NE + d) * rbytes, l8);
        float g = group8_sum(Q2<W>::dot(p, l8, XSb{xh, s16}));
        float m = res[s * NE + d] * rms[s] * w_norm[s * NE + d] * sigmoidf(g);   // 组内各 lane 都有同样的值
        m += __shfl_xor(m, 8, 32);
        m += __shfl_xor(m, 16, 32);
        if (lane == 0) { mixed[d] = m / HC; mixed16[d] = (_Float16) (m / HC); }
    }
}

// ---------- 多段合并矩阵乘（同一输入），段可选：写回×scale / 超连接回写 / 写回+argmax ----------
enum { EPI_STORE = 0, EPI_HCPOST = 1, EPI_ARGMAX = 2 };
struct Mv2Seg { const uint8_t * w; int64_t rbytes; int nrows; int type; int epi; float * y; float scale; int rpw; };
struct Mv2Group {
    Mv2Seg s[6]; int n; int blk_start[7];
    float * res; const float * inj;               // EPI_HCPOST
    unsigned long long * amax;                    // EPI_ARGMAX
};

__device__ __forceinline__ unsigned long long amax_key(float v, int idx) {
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);    // 浮点 → 可比较的无符号
    return ((unsigned long long) u << 32) | (uint32_t) (0xFFFFFFFFu - (uint32_t) idx);
}

__device__ __forceinline__ void mv2_epi(const Mv2Group & g, const Mv2Seg & sg, int row, float v, unsigned long long & best) {
    if (sg.epi == EPI_HCPOST) {
#pragma unroll
        for (int s = 0; s < HC; ++s) g.res[s * NE + row] += 2.f * sigmoidf(g.inj[s]) * v;
    } else {
        sg.y[row] = v * sg.scale;
        if (sg.epi == EPI_ARGMAX) { const unsigned long long k = amax_key(v, row); best = k > best ? k : best; }
    }
}

// f32 / bf16 权重：输入用全局 f32（精度不打折），lane 按 4 个一组读
__device__ __forceinline__ float wave_row_dot_f(const uint8_t * row, int type, int K, const float * __restrict__ x) {
    const int lane = threadIdx.x & 31;
    float acc = 0.f;
    if (type == 0) {   // f32：每 lane 一轮 4 个 float4 在途
        const float4 * w4 = (const float4 *) row; const float4 * x4 = (const float4 *) x;
        for (int i0 = lane; i0 < K / 4; i0 += 128) {
            float4 a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) { if (i0 + 32 * u < K / 4) { const uint4 q = ldw16((const uint8_t *) (w4 + i0 + 32 * u)); a[u] = float4{__uint_as_float(q.x), __uint_as_float(q.y), __uint_as_float(q.z), __uint_as_float(q.w)}; } else a[u] = float4{0, 0, 0, 0}; }
#pragma unroll
            for (int u = 0; u < 4; ++u) if (i0 + 32 * u < K / 4) { const float4 b = x4[i0 + 32 * u]; acc += a[u].x * b.x + a[u].y * b.y + a[u].z * b.z + a[u].w * b.w; }
        }
    } else {           // bf16：每 lane 一轮 8 个权重 × 2
        const uint4 * w8 = (const uint4 *) row; const float4 * x4 = (const float4 *) x;
        for (int i0 = lane; i0 < K / 8; i0 += 64) {
            uint4 a[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) a[u] = i0 + 32 * u < K / 8 ? ldw16((const uint8_t *) (w8 + i0 + 32 * u)) : uint4{0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 2; ++u) if (i0 + 32 * u < K / 8) {
                const int i = i0 + 32 * u;
                const float4 b0 = x4[2 * i], b1 = x4[2 * i + 1];
                acc += __uint_as_float(a[u].x << 16) * b0.x + __uint_as_float(a[u].x & 0xFFFF0000u) * b0.y
                     + __uint_as_float(a[u].y << 16) * b0.z + __uint_as_float(a[u].y & 0xFFFF0000u) * b0.w
                     + __uint_as_float(a[u].z << 16) * b1.x + __uint_as_float(a[u].z & 0xFFFF0000u) * b1.y
                     + __uint_as_float(a[u].w << 16) * b1.z + __uint_as_float(a[u].w & 0xFFFF0000u) * b1.w;
            }
        }
    }
    return acc;
}

__global__ void __launch_bounds__(256) k2_mv_group(Mv2Group g, const float * __restrict__ x, const uint4 * __restrict__ x16, int K) {
    __shared__ unsigned long long sbest[8];
    int si = 0;
    while (si + 1 < g.n && (int) blockIdx.x >= g.blk_start[si + 1]) ++si;
    const Mv2Seg sg = g.s[si];
    const int lblk = blockIdx.x - g.blk_start[si];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nsb = K / 256;
    unsigned long long best = 0;
    for (int k = 0; k < sg.rpw; ++k) {
        const int row = (lblk * sg.rpw + k) * 8 + wave;
        if (row >= sg.nrows) break;
        const uint8_t * wr = sg.w + (int64_t) row * sg.rbytes;
        float v;
        switch (sg.type) {
            case 12: v = wave_row_dot<12, 2>(wr, nsb, x16, nullptr); break;
            case 13: v = wave_row_dot<13, 2>(wr, nsb, x16, nullptr); break;
            case 14: v = wave_row_dot<14, 2>(wr, nsb, x16, nullptr); break;
            default: v = wave_row_dot_f(wr, sg.type, K, x); break;
        }
        v = wave_sum(v);
        if (lane == 0) mv2_epi(g, sg, row, v, best);
    }
    if (sg.epi == EPI_ARGMAX) {
        if (lane == 0) sbest[wave] = best;
        __syncthreads();
        if (threadIdx.x == 0) { unsigned long long b = 0; for (int i = 0; i < 8; ++i) b = sbest[i] > b ? sbest[i] : b; atomicMax(g.amax, b); }
    }
}

__global__ void k2_amax_reset(unsigned long long * a) { *a = 0ull; }
__global__ void k2_amax_read(const unsigned long long * a, int32_t * out) { *out = (int32_t) (0xFFFFFFFFu - (uint32_t) (*a & 0xFFFFFFFFu)); }

// ---------- 专家 gate/up + SwiGLU（块内路由）：一个波管一个 j（gate、up 两行）----------
template <int W>
__global__ void __launch_bounds__(256) k2_moe_gu(const float * __restrict__ logits, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const uint4 * __restrict__ x16, _Float16 * __restrict__ h16,
        const float * __restrict__ gs, const float * __restrict__ us, const float * __restrict__ sg,
        int32_t * __restrict__ ids_out, float * __restrict__ w_out) {
    __shared__ int ids[8];
    __shared__ float wts[8];
    block_route(logits, ids, wts);   // 内部有 __syncthreads
    if (blockIdx.x == 0) {
        if (threadIdx.x < 8) { ids_out[threadIdx.x] = ids[threadIdx.x]; w_out[threadIdx.x] = wts[threadIdx.x]; }
        const float gate = sigmoidf(sg[0]);
        for (int i = threadIdx.x; i < ff; i += 256) h16[8 * ff + i] = (_Float16) (siluf(gs[i]) * us[i] * gate);
    }
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int q = blockIdx.x * 8 + wave; q < 8 * ff; q += gridDim.x * 8) {
        const int e = q / ff, j = q % ff;
        const int64_t row = (int64_t) ids[e] * ff + j;
        const float gv = wave_sum(wave_row_dot<W, 2>(Wg + row * rbytes, NE / 256, x16, nullptr));
        const float uv = wave_sum(wave_row_dot<W, 2>(Wu + row * rbytes, NE / 256, x16, nullptr));
        if (lane == 0) h16[q] = (_Float16) (wts[e] * siluf(gv) * uv);
    }
}

// ---------- 专家 down（8 个专家拼一行）+ 共享专家 down + 超连接回写 ----------
// 输入拼接：[h 8×ff | 共享 silu(gs)·us·σ(sg)]，一个波管一行
template <int WE, int WS>
__global__ void __launch_bounds__(256) k2_moe_down(const uint8_t * __restrict__ Wd, int64_t rbd, const int32_t * __restrict__ ids, const uint4 * __restrict__ h16, int ff,
        const uint8_t * __restrict__ Wsh, int64_t rbs, float * __restrict__ res, const float * __restrict__ inj) {
    __shared__ int sid[8];
    if (threadIdx.x < 8) sid[threadIdx.x] = ids[threadIdx.x];
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, grp = lane >> 3;
    const int nsb_e = ff / 256, nsb = 8 * nsb_e;
    for (int row = blockIdx.x * 8 + wave; row < NE; row += gridDim.x * 8) {
        float acc = 0.f;
        for (int sb0 = grp; sb0 < nsb; sb0 += 8) {
            typename Q2<WE>::Pre p[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int sb = sb0 + 4 * u;
                if (sb < nsb) { const int e = sb / nsb_e, k = sb % nsb_e;
                    p[u] = Q2<WE>::load(Wd + ((int64_t) sid[e] * NE + row) * rbd + (int64_t) k * Q2<WE>::bytes, l8); }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) { const int sb = sb0 + 4 * u; if (sb < nsb) acc += Q2<WE>::dot(p[u], l8, XSb{h16 + sb * 32, nullptr}); }
        }
        for (int k = grp; k < nsb_e; k += 4) {
            const auto p = Q2<WS>::load(Wsh + (int64_t) row * rbs + (int64_t) k * Q2<WS>::bytes, l8);
            acc += Q2<WS>::dot(p, l8, XSb{h16 + (nsb + k) * 32, nullptr});
        }
        acc = wave_sum(acc);
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < HC; ++s) res[s * NE + row] += 2.f * sigmoidf(inj[s]) * acc;
        }
    }
}

} // namespace hon6
