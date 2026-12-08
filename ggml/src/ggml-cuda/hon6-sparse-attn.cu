// hon6 稀疏注意力：每个 token 只在索引器选中的格子（选中的池 × kpool + 尾部格子）上做注意力。
#include "lightning-indexer.cuh"
#include "hon6-moe40.h"
// 替代原来的「n_kv × n_tokens 掩码 + 整段 Flash Attention」，计算量和读量与上下文长度基本无关。
//
// 分工：一个块 = (token, kv 头, 分段)；块内 G 个波（每波 32 线程）各负责一个 q 头（GQA 同组共用一份 K/V）。
// 每次取 32 个格子：K、V 按格子号聚集读进 LDS（行距 129 个 dword，读写都无冲突），
// 波内 lane = 格子算分数，在线 softmax，再由 lane 分管输出维度累加 P·V。
// 生成阶段 token 少，把格子拆成多段并行（flash-decoding），最后一个合并内核归一化。
#include "hon6-sparse-attn.cuh"
#include "hon6-i8.cuh"
#include <type_traits>
#include <vector>

#define HON6_TILE 32

static __device__ __forceinline__ float hon6_wmax(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor(x, o, 32));
    return x;
}
static __device__ __forceinline__ float hon6_wsum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor(x, o, 32);
    return x;
}

// 第 j 个候选槽对应的格子号，无效返回 -1（语义与 top_k_mask 一致）
static __device__ __forceinline__ int hon6_cell(
        int j, int t, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra,
        int n_top, int kpool, int n_pool, int n_kv,
        int64_t sk1, int64_t ss1, int64_t sb1, int64_t se1) {
    const int n_pick = n_top * kpool;
    int c;
    if (j < n_pick) {
        const int p = top_k[(j / kpool) + t * sk1];
        if (p < 0 || p >= n_pool) return -1;
        if (score && !(score[p + t * ss1] > -INFINITY)) return -1;
        c = blocks[(j % kpool) + p * sb1];
    } else {
        c = extra[(j - n_pick) + t * se1];
    }
    return (c >= 0 && c < n_kv) ? c : -1;
}

template <int D, int G>
static __global__ void __launch_bounds__(G * 32)
hon6_sparse_attn_kernel(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ top_k, const float * __restrict__ score,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst, float * __restrict__ part_o, float2 * __restrict__ part_ml,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int n_top, const int kpool, const int n_pool, const int n_extra, const int n_split,
        const int64_t sq1, const int64_t sq2,                       // q 步长（float）
        const int64_t sk1, const int64_t sk2, const int64_t sk3,    // k 步长（half）
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t stk1, const int64_t ssc1, const int64_t sbl1, const int64_t sex1,
        const float scale) {
    GGML_HIP_KPRO();
    static_assert(D % 64 == 0, "D 必须是 64 的倍数");
    constexpr int ROW = D / 2 + 1;   // 一行 D 个 half = D/2 个 dword，再补 1 个错开 bank
    constexpr int NP  = D / 64;      // 每 lane 管 NP 个 half2 输出

    __shared__ uint32_t sK[HON6_TILE * ROW];
    __shared__ uint32_t sV[HON6_TILE * ROW];
    __shared__ int      sCell[HON6_TILE];
    __shared__ float    sQ[G * D];

    const int t    = blockIdx.x / n_head_kv;
    const int g    = blockIdx.x % n_head_kv;
    const int sp   = blockIdx.y;
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int h    = g * G + wave;
    const int s    = t / tok_per_stream;

    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

    // q 预乘 scale 放进 LDS
    for (int i = threadIdx.x; i < G * D; i += G * 32) {
        const int hh = g * G + i / D;
        sQ[i] = q[(i % D) + hh * sq1 + t * sq2] * scale;
    }

    const int n_slot  = n_top * kpool + n_extra;
    const int n_tiles = (n_slot + HON6_TILE - 1) / HON6_TILE;
    const int tiles_per = (n_tiles + n_split - 1) / n_split;
    const int tile0 = sp * tiles_per;
    const int tile1 = min(n_tiles, tile0 + tiles_per);

    float m = -INFINITY, l = 0.0f;
    float2 o[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) o[i] = make_float2(0.0f, 0.0f);

    for (int tile = tile0; tile < tile1; ++tile) {
        __syncthreads();
        if (threadIdx.x < HON6_TILE) {
            const int j = tile * HON6_TILE + threadIdx.x;
            sCell[threadIdx.x] = j < n_slot ? hon6_cell(j, t, top_k, score, blocks, extra, n_top, kpool, n_pool, n_kv, stk1, ssc1, sbl1, sex1) : -1;
        }
        __syncthreads();
        // 聚集读 K/V：每行 D/8 个 16 字节块
        constexpr int CH = D / 8;
        for (int i = threadIdx.x; i < HON6_TILE * CH; i += G * 32) {
            const int r = i / CH, ch = i % CH;
            const int c = sCell[r];
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (c >= 0) {
                kk = *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8);
                vv = *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8);
            }
            uint32_t * dk = sK + r * ROW + ch * 4;
            uint32_t * dv = sV + r * ROW + ch * 4;
            dk[0] = kk.x; dk[1] = kk.y; dk[2] = kk.z; dk[3] = kk.w;
            dv[0] = vv.x; dv[1] = vv.y; dv[2] = vv.z; dv[3] = vv.w;
        }
        __syncthreads();

        // 分数：lane = 格子
        const float * qh = sQ + wave * D;
        const uint32_t * kr = sK + lane * ROW;
        float acc = 0.0f;
#pragma unroll 8
        for (int d2 = 0; d2 < D / 2; ++d2) {
            const uint32_t w = kr[d2];
            const float2 kf = __half22float2(*(const half2 *) &w);
            acc = fmaf(qh[2 * d2], kf.x, acc);
            acc = fmaf(qh[2 * d2 + 1], kf.y, acc);
        }
        const float sc = sCell[lane] >= 0 ? acc : -INFINITY;

        const float m_new = fmaxf(m, hon6_wmax(sc));
        if (m_new == -INFINITY) continue;   // 这一段全无效
        const float p     = sc == -INFINITY ? 0.0f : __expf(sc - m_new);
        const float corr  = m == -INFINITY ? 0.0f : __expf(m - m_new);
        l = l * corr + hon6_wsum(p);
        m = m_new;
#pragma unroll
        for (int i = 0; i < NP; ++i) { o[i].x *= corr; o[i].y *= corr; }

        // P·V：lane 管第 lane + 32*i 个 half2
#pragma unroll 4
        for (int c = 0; c < HON6_TILE; ++c) {
            const float pc = __shfl(p, c, 32);
            if (pc == 0.0f) continue;
            const uint32_t * vr = sV + c * ROW;
#pragma unroll
            for (int i = 0; i < NP; ++i) {
                const uint32_t w = vr[lane + 32 * i];
                const float2 vf = __half22float2(*(const half2 *) &w);
                o[i].x = fmaf(pc, vf.x, o[i].x);
                o[i].y = fmaf(pc, vf.y, o[i].y);
            }
        }
    }

    if (n_split == 1) {
        const float il = l > 0.0f ? 1.0f / l : 0.0f;
        float2 * out = (float2 *) (dst + ((int64_t) t * n_head + h) * D);
#pragma unroll
        for (int i = 0; i < NP; ++i) out[lane + 32 * i] = make_float2(o[i].x * il, o[i].y * il);
    } else {
        const int64_t row = ((int64_t) sp * n_tok + t) * n_head + h;
        float2 * out = (float2 *) (part_o + row * D);
#pragma unroll
        for (int i = 0; i < NP; ++i) out[lane + 32 * i] = o[i];
        if (lane == 0) part_ml[row] = make_float2(m, l);
    }
}


// ---------- WMMA 版（读入用，n_split == 1）：块 = (token, kv 头)，4 个波；8 个 q 头补到 16 行 ----------
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define HON6_SA_WMMA 1
#endif
typedef _Float16 hon6_v16h __attribute__((ext_vector_type(16)));
typedef float    hon6_v8f  __attribute__((ext_vector_type(8)));

template <int D>
static __global__ void __launch_bounds__(128)
hon6_sparse_attn_wmma(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ top_k, const float * __restrict__ score,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int n_top, const int kpool, const int n_pool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t stk1, const int64_t ssc1, const int64_t sbl1, const int64_t sex1,
        const float scale) {
#ifdef HON6_SA_WMMA
    constexpr int TL = 32;                 // 每轮格子数
    constexpr int KP = D + 16;             // sK 行距（half），错开 bank
    constexpr int VP = TL + 16;            // sVt 行距（half）
    __shared__ _Float16 sQ[16 * KP];       // 行 8..15 为 0
    __shared__ _Float16 sK[TL * KP];
    __shared__ _Float16 sVt[D * VP];       // 转置：[d][cell]
    __shared__ _Float16 sP[16 * VP];       // 行 8..15 为 0
    __shared__ float    sS[8][TL];
    __shared__ float    sM[8], sL[8], sC[8];
    __shared__ int      sCell[TL];

    const int t = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = t / tok_per_stream;
    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

    for (int i = tid; i < 16 * D; i += 128) {
        const int r = i / D, d = i % D;
        sQ[r * KP + d] = r < 8 ? (_Float16) (q[d + (g * 8 + r) * sq1 + t * sq2] * scale) : (_Float16) 0.f;
    }
    for (int i = tid; i < 16 * VP; i += 128) sP[i] = (_Float16) 0.f;
    if (tid < 8) { sM[tid] = -INFINITY; sL[tid] = 0.f; }

    hon6_v8f acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const int n_slot = n_top * kpool + n_extra;
    for (int c0 = 0; c0 < n_slot; c0 += TL) {
        __syncthreads();
        if (tid < TL) {
            const int j = c0 + tid;
            sCell[tid] = j < n_slot ? hon6_cell(j, t, top_k, score, blocks, extra, n_top, kpool, n_pool, n_kv, stk1, ssc1, sbl1, sex1) : -1;
        }
        __syncthreads();
        // 聚集 K（行存）与 V（转置存）
        constexpr int CH = D / 8;
        for (int i = tid; i < TL * CH; i += 128) {
            const int r = i / CH, ch = i % CH, c = sCell[r];
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (c >= 0) {
                kk = *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8);
                vv = *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8);
            }
            *(uint4 *) (sK + r * KP + ch * 8) = kk;
            const _Float16 * vh = (const _Float16 *) &vv;
#pragma unroll
            for (int e = 0; e < 8; ++e) sVt[(ch * 8 + e) * VP + r] = vh[e];
        }
        __syncthreads();
        // S = Q·Kᵀ：波 0、1 各算 16 个格子
        if (wave < 2) {
            hon6_v8f sc = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
            for (int ks = 0; ks < D / 16; ++ks) {
                const hon6_v16h a = *(const hon6_v16h *) (sQ + l16 * KP + ks * 16);
                const hon6_v16h b = *(const hon6_v16h *) (sK + (wave * 16 + l16) * KP + ks * 16);
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sc);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) sS[2 * j + hi][wave * 16 + l16] = sc[j];
        }
        __syncthreads();
        // 在线 softmax：波 w 管行 2w、2w+1，lane = 格子
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = 2 * wave + rr;
            const float sv = sCell[lane] >= 0 ? sS[r][lane] : -INFINITY;
            const float m_old = sM[r];
            const float m_new = fmaxf(m_old, hon6_wmax(sv));
            const float p = (m_new == -INFINITY || sv == -INFINITY) ? 0.f : __expf(sv - m_new);
            const float corr = (m_old == -INFINITY) ? (m_new == -INFINITY ? 1.f : 0.f) : __expf(m_old - m_new);
            const float ps = hon6_wsum(p);
            sP[r * VP + lane] = (_Float16) p;
            if (lane == 0) { sL[r] = sL[r] * corr + ps; sM[r] = m_new; sC[r] = corr; }
        }
        __syncthreads();
        // O += P·V：波 w 管 d ∈ [64w, 64w+64)
        float cr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) cr[j] = sC[2 * j + hi];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[dt][j] *= cr[j];
            const int d0 = wave * 64 + dt * 16;
#pragma unroll
            for (int ks = 0; ks < TL / 16; ++ks) {
                const hon6_v16h a = *(const hon6_v16h *) (sP + l16 * VP + ks * 16);
                const hon6_v16h b = *(const hon6_v16h *) (sVt + (d0 + l16) * VP + ks * 16);
                acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[dt]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d = wave * 64 + dt * 16 + l16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = 2 * j + hi;
            const float L = sL[r];
            dst[((int64_t) t * n_head + g * 8 + r) * D + d] = L > 0.f ? acc[dt][j] / L : 0.f;
        }
    }
#endif
}

// ---------- 按 token 分块版（读入用）：8 个相邻 token 共用一份 K/V ----------
// 相邻 token 选中的池高度重合，先求 8 个 token 选中池的并集（每个池带 8 位「哪些 token 选了它」），
// 再让 64 行（8 token × 8 个 q 头）一起对并集做注意力，K/V 读量降到逐 token 版的 1/8 左右。
#ifndef HON6_SA_QREG
#define HON6_SA_QREG 0   // 12-05：Q 放寄存器溢出，128K 稀疏注意力 10.3→20.6s，别开
#endif
#define HON6_TT 8   // 每块 token 数
#ifndef HON6_SA_LBAR_ON
#define HON6_SA_LBAR_ON 1
#endif
#if HON6_SA_LBAR_ON
#define HON6_SA_LBAR() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#else
#define HON6_SA_LBAR() __syncthreads()
#endif
#ifndef HON6_SA_QKC
#define HON6_SA_QKC 8
#endif
#ifndef HON6_SA_QK2
#define HON6_SA_QK2 0
#endif

// 每个 token 选中池的位图 bits[t][W]（调用前清零）
static __global__ void hon6_sa_selbits(const int32_t * __restrict__ top_k, const float * __restrict__ score,
        uint32_t * __restrict__ bits, int n_top, int n_pool, int W, int64_t stk1, int64_t ssc1) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
        const int p = top_k[i + t * stk1];
        if (p < 0 || p >= n_pool) continue;
        if (score && !(score[p + t * ssc1] > -INFINITY)) continue;   // 融合选前 k 时不可见位置已记 -1
        atomicOr(bits + (int64_t) t * W + (p >> 5), 1u << (p & 31));
    }
}

// 每个 token 块的并集表：list[tile][i] = 池号 << 8 | token 掩码；cnt[tile] = 条数
template <int TT = HON6_TT>
static __global__ void __launch_bounds__(256) hon6_sa_union(const uint32_t * __restrict__ bits, int32_t * __restrict__ list,
        int32_t * __restrict__ cnt, int n_tok, int W, int lmax) {
    const int tile = blockIdx.x, t0 = tile * TT, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    __shared__ int s_wsum[8], s_base;
    if (tid == 0) s_base = 0;
    int32_t * out = list + (int64_t) tile * lmax;
    for (int w0 = 0; w0 < W; w0 += 256) {
        const int w = w0 + tid;
        uint32_t b[TT], U = 0;
#pragma unroll
        for (int i = 0; i < TT; ++i) {
            b[i] = (w < W && t0 + i < n_tok) ? bits[(int64_t) (t0 + i) * W + w] : 0u;
            U |= b[i];
        }
        const int c = __popc(U);
        int x = c;   // 波内包含前缀和
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
        __syncthreads();
        if (lane == 31) s_wsum[wave] = x;
        __syncthreads();
        int off = s_base;
        for (int i = 0; i < wave; ++i) off += s_wsum[i];
        off += x - c;
        while (U) {
            const int bit = __ffs(U) - 1; U &= U - 1;
            int m = 0;
#pragma unroll
            for (int i = 0; i < TT; ++i) m |= ((b[i] >> bit) & 1) << i;
            out[off++] = ((w * 32 + bit) << 8) | m;
        }
        __syncthreads();
        if (tid == 255) { int s = 0; for (int i = 0; i < 8; ++i) s += s_wsum[i]; s_base += s; }
    }
    __syncthreads();
    if (tid == 0) cnt[tile] = s_base;
}

// 并集按行组需求模式（4 位：行组 rg 的两个 token 有没有选它）计数排序，让注意力里不需要的波能整步跳过
static __global__ void __launch_bounds__(256) hon6_sa_sortpat(const int32_t * __restrict__ in, int32_t * __restrict__ out,
        const int32_t * __restrict__ cnt, int lmax) {
    const int tile = blockIdx.x, tid = threadIdx.x, n = cnt[tile];
    const int32_t * a = in + (int64_t) tile * lmax;
    int32_t * o = out + (int64_t) tile * lmax;
    __shared__ int hist[16], base[16];
    if (tid < 16) hist[tid] = 0;
    __syncthreads();
    auto pat = [](int e) { const int m = e & 255; return ((m & 3) ? 1 : 0) | ((m & 12) ? 2 : 0) | ((m & 48) ? 4 : 0) | ((m & 192) ? 8 : 0); };
    for (int i = tid; i < n; i += 256) atomicAdd(&hist[pat(a[i])], 1);
    __syncthreads();
    if (tid == 0) { int s = 0; for (int q = 0; q < 16; ++q) { base[q] = s; s += hist[q]; } }
    __syncthreads();
    // 稳定散写：按 256 条一段顺序处理，段内名次 = 前面同模式的条数
    __shared__ unsigned char sp[256];
    __shared__ int cnt16[16];
    for (int i0 = 0; i0 < n; i0 += 256) {
        const int i = i0 + tid;
        const int e = i < n ? a[i] : 0, pe = i < n ? pat(e) : 255;
        sp[tid] = (unsigned char) pe;
        if (tid < 16) cnt16[tid] = 0;
        __syncthreads();
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += sp[j] == pe;
        if (i < n) { o[base[pe] + rank] = e; atomicAdd(&cnt16[pe], 1); }
        __syncthreads();
        if (tid < 16) base[tid] += cnt16[tid];
        __syncthreads();
    }
}

template <int D>
static __global__ void __launch_bounds__(128)
hon6_sparse_attn_tt(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ ulist, const int32_t * __restrict__ ucnt, const int lmax,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int kpool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sbl1, const int64_t sex1,
        const float scale) {
#ifdef HON6_SA_WMMA
    constexpr int TL = 32;                 // 每轮格子数
    constexpr int KP = D + 8;              // sQ / sK 行距（half）
    constexpr int VP = TL + 8;             // sVt 行距（half）
    constexpr int ROWS = HON6_TT * 8;      // 64 行
    __shared__ _Float16 sQ[ROWS * KP];
    __shared__ _Float16 sKV[(TL * KP > D * VP) ? TL * KP : D * VP];   // 先放 K，再放 Vᵀ
    __shared__ _Float16 sP[4][16 * VP];
    __shared__ int      sCell[TL], sMask[TL];

    const int tile = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv, t0 = tile * HON6_TT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = t0 / tok_per_stream;
    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

    for (int i = tid; i < ROWS * D; i += 128) {
        const int R = i / D, d = i % D, t = t0 + R / 8;
        sQ[R * KP + d] = t < n_tok ? (_Float16) (q[d + (g * 8 + R % 8) * sq1 + t * sq2] * scale) : (_Float16) 0.f;
    }

    hon6_v8f acc[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], l[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m[j] = -INFINITY; l[j] = 0.f; }

    const int n_u = ucnt[tile];
    const int32_t * ul = ulist + (int64_t) tile * lmax;
    const int n_pick = n_u * kpool;
    const int n_slot = n_pick + HON6_TT * n_extra;
    constexpr int CH = D / 8;
    for (int c0 = 0; c0 < n_slot; c0 += TL) {
        __syncthreads();
        if (tid < TL) {
            const int j = c0 + tid;
            int c = -1, mk = 0;
            if (j < n_pick) {
                const int e = ul[j / kpool];
                c = blocks[(j % kpool) + (int64_t) (e >> 8) * sbl1];
                mk = e & 255;
            } else if (j < n_slot) {
                const int jj = j - n_pick, tl = jj / n_extra;
                if (t0 + tl < n_tok) { c = extra[jj % n_extra + (int64_t) (t0 + tl) * sex1]; mk = 1 << tl; }
            }
            if (c < 0 || c >= n_kv) { c = -1; mk = 0; }
            sCell[tid] = c; sMask[tid] = mk;
        }
        __syncthreads();
        // K 行存
        for (int i = tid; i < TL * CH; i += 128) {
            const int r = i / CH, ch = i % CH, c = sCell[r];
            uint4 kk = make_uint4(0, 0, 0, 0);
            if (c >= 0) kk = *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8);
            *(uint4 *) (sKV + r * KP + ch * 8) = kk;
        }
        __syncthreads();
        // S = Q·Kᵀ：每波 16 行 × 32 格
        hon6_v8f s0 = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
#pragma unroll 2
        for (int ks = 0; ks < D / 16; ++ks) {
            const hon6_v16h a  = *(const hon6_v16h *) (sQ + (wave * 16 + l16) * KP + ks * 16);
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + l16 * KP + ks * 16);
            const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (16 + l16) * KP + ks * 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, s1);
        }
        const int mk0 = sMask[l16], mk1 = sMask[16 + l16];
        __syncthreads();
        // Vᵀ 写 LDS：[d][格]，每线程 2 个格子 × 4 个 8 维块
        {
            const int rp = tid & 15, chb = tid >> 4;
            const int ca = sCell[2 * rp], cb = sCell[2 * rp + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch = chb + 8 * i;
                const uint4 va = ca >= 0 ? *(const uint4 *) (vb + (int64_t) ca * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
                const uint4 vc = cb >= 0 ? *(const uint4 *) (vb + (int64_t) cb * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
                const _Float16 * ha = (const _Float16 *) &va;
                const _Float16 * hc = (const _Float16 *) &vc;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
                    h2 pr; pr[0] = ha[e]; pr[1] = hc[e];
                    *(h2 *) (sKV + (ch * 8 + e) * VP + 2 * rp) = pr;
                }
            }
        }
        // 在线 softmax（C 布局：元素 j 是第 2j+hi 行，lane 是格子）
        _Float16 * P = sP[wave];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bit = 1 << (2 * wave + (j >> 2));
            const float x0 = (mk0 & bit) ? s0[j] : -INFINITY;
            const float x1 = (mk1 & bit) ? s1[j] : -INFINITY;
            float mx = fmaxf(x0, x1);
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            const float mn = fmaxf(m[j], mx);
            const float p0 = x0 == -INFINITY ? 0.f : __expf(x0 - mn);
            const float p1 = x1 == -INFINITY ? 0.f : __expf(x1 - mn);
            const float corr = m[j] == -INFINITY ? 0.f : __expf(m[j] - mn);
            float ps = p0 + p1;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) ps += __shfl_xor(ps, o, 32);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) acc[dt][j] *= corr;
            P[(2 * j + hi) * VP + l16]      = (_Float16) p0;
            P[(2 * j + hi) * VP + 16 + l16] = (_Float16) p1;
        }
        __syncthreads();
        // O += P·V
        const hon6_v16h pa0 = *(const hon6_v16h *) (P + l16 * VP);
        const hon6_v16h pa1 = *(const hon6_v16h *) (P + l16 * VP + 16);
#pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) {
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (dt * 16 + l16) * VP);
            const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (dt * 16 + l16) * VP + 16);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, b0, acc[dt]);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, b1, acc[dt]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi, t = t0 + 2 * wave + (r >> 3), h = g * 8 + (r & 7);
        if (t >= n_tok) continue;
        const float il = l[j] > 0.f ? 1.f / l[j] : 0.f;
#pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) dst[((int64_t) t * n_head + h) * D + dt * 16 + l16] = acc[dt][j] * il;
    }
#endif
}

// ---------- 分块版 v2：8 个波，波 w 管行组 w&3（16 行）、输出维度半区 w>>2；下一轮 K/V 预取进寄存器 ----------
template <int D>
static __global__ void __launch_bounds__(256)
hon6_sparse_attn_tt2(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ ulist, const int32_t * __restrict__ ucnt, const int lmax,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int kpool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sbl1, const int64_t sex1,
        const float scale, const bool skip_ok = false) {
#ifdef HON6_SA_WMMA
    constexpr int TL = 32, KP = D + 8, VP = TL + 8, ROWS = HON6_TT * 8, DH = D / 2;
    __shared__ _Float16 sQ[ROWS * KP];
    __shared__ _Float16 sKV[(TL * KP > D * VP) ? TL * KP : D * VP];
    __shared__ _Float16 sP[4][16 * VP];
    __shared__ int sCell[2][TL], sMask[2][TL];

    const int tile = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv, t0 = tile * HON6_TT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int rg = wave & 3, dh = wave >> 2;
    const int s = t0 / tok_per_stream;
    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

    for (int i = tid; i < ROWS * D; i += 256) {
        const int R = i / D, d = i % D, t = t0 + R / 8;
        sQ[R * KP + d] = t < n_tok ? (_Float16) (q[d + (g * 8 + R % 8) * sq1 + t * sq2] * scale) : (_Float16) 0.f;
    }
    const int n_u = ucnt[tile];
    const int32_t * ul = ulist + (int64_t) tile * lmax;
    const int n_pick = n_u * kpool, n_slot = n_pick + HON6_TT * n_extra;
    auto cells = [&](int c0, int b) {
        if (tid < TL) {
            const int j = c0 + tid;
            int c = -1, mk = 0;
            if (j < n_pick) {
                const int e = ul[j / kpool];
                c = blocks[(j % kpool) + (int64_t) (e >> 8) * sbl1];
                mk = e & 255;
            } else if (j < n_slot) {
                const int jj = j - n_pick, tl = jj / n_extra;
                if (t0 + tl < n_tok) { c = extra[jj % n_extra + (int64_t) (t0 + tl) * sex1]; mk = 1 << tl; }
            }
            if (c < 0 || c >= n_kv) { c = -1; mk = 0; }
            sCell[b][tid] = c; sMask[b][tid] = mk;
        }
    };
    // 每线程管 K、V 各 4 个 uint4：格子 r = tid / 8，8 维块 ch = (tid & 7) + 8 * i
    uint4 rk[4], rv[4];
    auto fetch = [&](int b) {
        const int r = tid >> 3, c = sCell[b][r];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ch = (tid & 7) + 8 * i;
            rk[i] = c >= 0 ? *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8) : make_uint4(0, 0, 0, 0);
            rv[i] = c >= 0 ? *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    cells(0, 0);
    __syncthreads();
    fetch(0);

    hon6_v8f acc[DH / 16];
#pragma unroll
    for (int i = 0; i < DH / 16; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], l[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m[j] = -INFINITY; l[j] = 0.f; }

    int b = 0;
    for (int c0 = 0; c0 < n_slot; c0 += TL, b ^= 1) {
        // 1. K 写 LDS（行存）
        {
            const int r = tid >> 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4 *) (sKV + r * KP + ((tid & 7) + 8 * i) * 8) = rk[i];
        }
        __syncthreads();
        // 2. S = Q·Kᵀ（同一行组的两个波各算一遍，结果相同）
        hon6_v8f s0 = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
        const bool act = !skip_ok || __ballot(((sMask[b][lane] >> (2 * rg)) & 3) != 0) != 0;
#pragma unroll 2
        for (int ks = 0; ks < (act ? D / 16 : 0); ++ks) {
            const hon6_v16h a  = *(const hon6_v16h *) (sQ + (rg * 16 + l16) * KP + ks * 16);
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + l16 * KP + ks * 16);
            const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (16 + l16) * KP + ks * 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, s1);
        }
        const int mk0 = sMask[b][l16], mk1 = sMask[b][16 + l16];
        __syncthreads();
        // 3. Vᵀ 写 LDS；准备下一轮的格子
        {
            const int r = tid >> 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch = (tid & 7) + 8 * i;
                const _Float16 * hv = (const _Float16 *) &rv[i];
#pragma unroll
                for (int e = 0; e < 8; ++e) sKV[(ch * 8 + e) * VP + r] = hv[e];
            }
        }
        if (c0 + TL < n_slot) cells(c0 + TL, b ^ 1);
        // 4. 在线 softmax（两个波结果一致，只由 dh==0 写 P）
        _Float16 * P = sP[rg];
        if (act)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bit = 1 << (2 * rg + (j >> 2));
            const float x0 = (mk0 & bit) ? s0[j] : -INFINITY;
            const float x1 = (mk1 & bit) ? s1[j] : -INFINITY;
            float mx = fmaxf(x0, x1);
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            const float mn = fmaxf(m[j], mx);
            const float p0 = x0 == -INFINITY ? 0.f : __expf(x0 - mn);
            const float p1 = x1 == -INFINITY ? 0.f : __expf(x1 - mn);
            const float corr = m[j] == -INFINITY ? 0.f : __expf(m[j] - mn);
            float ps = p0 + p1;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) ps += __shfl_xor(ps, o, 32);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int dt = 0; dt < DH / 16; ++dt) acc[dt][j] *= corr;
            if (dh == 0) {
                P[(2 * j + hi) * VP + l16]      = (_Float16) p0;
                P[(2 * j + hi) * VP + 16 + l16] = (_Float16) p1;
            }
        }
        __syncthreads();
        // 5. 预取下一轮 K/V（与下面的 P·V 重叠）
        if (c0 + TL < n_slot) fetch(b ^ 1);
        // 6. O += P·V（本波负责 DH 维）
        if (act) {
        const hon6_v16h pa0 = *(const hon6_v16h *) (P + l16 * VP);
        const hon6_v16h pa1 = *(const hon6_v16h *) (P + l16 * VP + 16);
#pragma unroll
        for (int dt = 0; dt < DH / 16; ++dt) {
            const int d0 = dh * DH + dt * 16;
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP);
            const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP + 16);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, b0, acc[dt]);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, b1, acc[dt]);
        }
        }
        __syncthreads();   // 下一轮写 K 之前，所有波读完 Vᵀ 和 P
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi, t = t0 + 2 * rg + (r >> 3), h = g * 8 + (r & 7);
        if (t >= n_tok) continue;
        const float il = l[j] > 0.f ? 1.f / l[j] : 0.f;
#pragma unroll
        for (int dt = 0; dt < DH / 16; ++dt) dst[((int64_t) t * n_head + h) * D + dh * DH + dt * 16 + l16] = acc[dt][j] * il;
    }
#endif
}

// ---------- 分块版 v3：同 v2，但同一行组的两个波各算一半键的 QK（v2 两个波重复算整块），只交换行最大值 ----------
template <int D>
static __global__ void __launch_bounds__(256)
hon6_sparse_attn_tt3(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ ulist, const int32_t * __restrict__ ucnt, const int lmax,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int kpool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sbl1, const int64_t sex1,
        const float scale, const bool skip_ok = false, const int xm = 0) {
#ifdef HON6_SA_WMMA
    constexpr int TL = 32, KP = D + 8, VP = TL + 8, ROWS = HON6_TT * 8, DH = D / 2;
#if !HON6_SA_QREG
    __shared__ _Float16 sQ[ROWS * KP];
#endif
    __shared__ _Float16 sKV[(TL * KP > D * VP) ? TL * KP : D * VP];
    __shared__ _Float16 sP[4][16 * VP];
    __shared__ int sCell[2][TL], sMask[2][TL];
    __shared__ float sMx[4][2][16];

    const int tile = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv, t0 = tile * HON6_TT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int rg = wave & 3, dh = wave >> 2;
    const int s = t0 / tok_per_stream;
    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

#if HON6_SA_QREG
    // Q 放寄存器：本波行组 rg 的 16 行 × D 维（A 片段，两半 lane 同一行）
    hon6_v16h qa[D / 16];
    {
        const int R = rg * 16 + l16, t = t0 + R / 8;
        const float * qr = q + (g * 8 + R % 8) * sq1 + (int64_t) (t < n_tok ? t : 0) * sq2;
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
#pragma unroll
            for (int e = 0; e < 16; ++e) qa[ks][e] = t < n_tok ? (_Float16) (qr[ks * 16 + e] * scale) : (_Float16) 0.f;
    }
#else
    for (int i = tid; i < ROWS * D; i += 256) {
        const int R = i / D, d = i % D, t = t0 + R / 8;
        sQ[R * KP + d] = t < n_tok ? (_Float16) (q[d + (g * 8 + R % 8) * sq1 + t * sq2] * scale) : (_Float16) 0.f;
    }
#endif
    const int n_u = ucnt[tile];
    const int32_t * ul = ulist + (int64_t) tile * lmax;
    const int n_pick = n_u * kpool, n_slot = n_pick + HON6_TT * n_extra;
    auto cells = [&](int c0, int b) {
        if (tid < TL) {
            const int j = c0 + tid;
            int c = -1, mk = 0;
            if (j < n_pick) {
                const int e = ul[j / kpool];
                c = blocks[(j % kpool) + (int64_t) (e >> 8) * sbl1];
                mk = e & 255;
            } else if (j < n_slot) {
                const int jj = j - n_pick, tl = jj / n_extra;
                if (t0 + tl < n_tok) { c = extra[jj % n_extra + (int64_t) (t0 + tl) * sex1]; mk = 1 << tl; }
            }
            if (c < 0 || c >= n_kv) { c = -1; mk = 0; }
            sCell[b][tid] = c; sMask[b][tid] = mk;
        }
    };
    // 每线程管 K、V 各 4 个 uint4：格子 r = tid / 8，8 维块 ch = (tid & 7) + 8 * i
    uint4 rk[4], rv[4];
    auto fetch = [&](int b) {
        const int r = tid >> 3, c = sCell[b][r];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ch = (tid & 7) + 8 * i;
            rk[i] = c >= 0 && !(xm & 16) ? *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8) : make_uint4(0, 0, 0, 0);
            rv[i] = c >= 0 && !(xm & 16) ? *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    cells(0, 0);
    HON6_SA_LBAR();
    fetch(0);

    hon6_v8f acc[DH / 16];
#pragma unroll
    for (int i = 0; i < DH / 16; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], l[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m[j] = -INFINITY; l[j] = 0.f; }

    int b = 0;
    for (int c0 = 0; c0 < n_slot; c0 += TL, b ^= 1) {
        // 1. K 写 LDS（行存）
        {
            const int r = tid >> 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4 *) (sKV + r * KP + ((tid & 7) + 8 * i) * 8) = rk[i];
        }
        HON6_SA_LBAR();
        // 2. S = Q·Kᵀ：本波只算第 dh 半的 16 个键
        hon6_v8f s0 = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
        const bool act = !skip_ok || __ballot(((sMask[b][lane] >> (2 * rg)) & 3) != 0) != 0;
#if HON6_SA_QK2
        if (act && !(xm & 1)) {
            constexpr int NC = HON6_SA_QKC;   // 独立累加链数
            hon6_v8f sc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) sc[c] = s0;
#pragma unroll
            for (int ks = 0; ks < D / 16; ++ks) {
                const hon6_v16h a0 = *(const hon6_v16h *) (sQ + (rg * 16 + l16) * KP + ks * 16);
                const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (dh * 16 + l16) * KP + ks * 16);
                sc[ks % NC] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, sc[ks % NC]);
            }
#pragma unroll
            for (int c = 1; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 8; ++j) sc[0][j] += sc[c][j];
            s0 = sc[0];
        }
#else
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) if (act) {
#if HON6_SA_QREG
            const hon6_v16h a  = qa[ks];
#else
            const hon6_v16h a  = *(const hon6_v16h *) (sQ + (rg * 16 + l16) * KP + ks * 16);
#endif
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (dh * 16 + l16) * KP + ks * 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s0);
        }
#endif
        const int mk0 = sMask[b][dh * 16 + l16];
        float xs[8];
        if (act) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int bit = 1 << (2 * rg + (j >> 2));
                xs[j] = (mk0 & bit) ? s0[j] : -INFINITY;
                float mx = xs[j];
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                if (l16 == 0) sMx[rg][dh][2 * j + hi] = mx;
            }
        }
        HON6_SA_LBAR();
        // 3. Vᵀ 写 LDS；准备下一轮的格子
        if (!(xm & 4)) {
            const int r = tid >> 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch = (tid & 7) + 8 * i;
                const _Float16 * hv = (const _Float16 *) &rv[i];
#pragma unroll
                for (int e = 0; e < 8; ++e) sKV[(ch * 8 + e) * VP + r] = hv[e];
            }
        }
        if (c0 + TL < n_slot) cells(c0 + TL, b ^ 1);
        // 4. 在线 softmax：行最大值取两半的较大者；每个波写自己那半的 P，l 各记一半最后相加
        _Float16 * P = sP[rg];
        if (act && !(xm & 2))
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mx = fmaxf(sMx[rg][0][2 * j + hi], sMx[rg][1][2 * j + hi]);
            const float mn = fmaxf(m[j], mx);
            const float p0 = xs[j] == -INFINITY ? 0.f : __expf(xs[j] - mn);
            const float corr = m[j] == -INFINITY ? 0.f : __expf(m[j] - mn);
            float ps = p0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) ps += __shfl_xor(ps, o, 32);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int dt = 0; dt < DH / 16; ++dt) acc[dt][j] *= corr;
            P[(2 * j + hi) * VP + dh * 16 + l16] = (_Float16) p0;
        }
        HON6_SA_LBAR();
        // 5. 预取下一轮 K/V（与下面的 P·V 重叠）
        if (c0 + TL < n_slot) fetch(b ^ 1);
        // 6. O += P·V（本波负责 DH 维）
        if (act && !(xm & 8)) {
        const hon6_v16h pa0 = *(const hon6_v16h *) (P + l16 * VP);
        const hon6_v16h pa1 = *(const hon6_v16h *) (P + l16 * VP + 16);
#pragma unroll
        for (int dt = 0; dt < DH / 16; ++dt) {
            const int d0 = dh * DH + dt * 16;
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP);
            const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP + 16);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, b0, acc[dt]);
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, b1, acc[dt]);
        }
        }
        HON6_SA_LBAR();   // 下一轮写 K 之前，所有波读完 Vᵀ 和 P
    }
    // 两半的 l 相加（同一行组两个波的 m 序列相同）
    HON6_SA_LBAR();
#pragma unroll
    for (int j = 0; j < 8; ++j) if (l16 == 0) sMx[rg][dh][2 * j + hi] = l[j];
    HON6_SA_LBAR();
#pragma unroll
    for (int j = 0; j < 8; ++j) l[j] = sMx[rg][0][2 * j + hi] + sMx[rg][1][2 * j + hi];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi, t = t0 + 2 * rg + (r >> 3), h = g * 8 + (r & 7);
        if (t >= n_tok) continue;
        const float il = l[j] > 0.f ? 1.f / l[j] : 0.f;
#pragma unroll
        for (int dt = 0; dt < DH / 16; ++dt) dst[((int64_t) t * n_head + h) * D + dh * DH + dt * 16 + l16] = acc[dt][j] * il;
    }
#endif
}

// ---------- v6：4 token 一块（参考 gufo：并集只合 4 个 token，读的键少约 4 成）----------
// 32 行 = 4 token × 8 头，2 个行组；每轮 64 个键。8 个波 = 2 行组 × 4 个四分之一：
// QK 时波 (rg, dq) 算行组 rg 对第 dq 个 16 键的打分；PV 时负责第 dq 个 64 维输出
#ifndef HON6_T4_MINB
#define HON6_T4_MINB 2
#endif
template <int D>
static __global__ void __launch_bounds__(256, HON6_T4_MINB)
hon6_sparse_attn_t4(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const int32_t * __restrict__ ulist, const int32_t * __restrict__ ucnt, const int lmax,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv, const int tok_per_stream,
        const int kpool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sbl1, const int64_t sex1,
        const float scale) {
#ifdef HON6_SA_WMMA
    constexpr int TT = 4, TL = 64, KP = D + 8, VP = TL + 8, ROWS = TT * 8, DQ = D / 4;
    __shared__ _Float16 sQ[ROWS * KP];
    __shared__ _Float16 sKV[(TL * KP > D * VP) ? TL * KP : D * VP];
    __shared__ _Float16 sP[2][16 * VP];
    __shared__ int sCell[2][TL], sMask[2][TL];
    __shared__ float sMx[2][4][16];

    const int tile = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv, t0 = tile * TT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int rg = wave & 1, dq = wave >> 1;
    const int s = t0 / tok_per_stream;
    const half * kb = k + g * sk1 + s * sk3;
    const half * vb = v + g * sv1 + s * sv3;

    for (int i = tid; i < ROWS * D; i += 256) {
        const int R = i / D, d = i % D, t = t0 + R / 8;
        sQ[R * KP + d] = t < n_tok ? (_Float16) (q[d + (g * 8 + R % 8) * sq1 + t * sq2] * scale) : (_Float16) 0.f;
    }
    const int n_u = ucnt[tile];
    const int32_t * ul = ulist + (int64_t) tile * lmax;
    const int n_pick = n_u * kpool, n_slot = n_pick + TT * n_extra;
    auto cells = [&](int c0, int b) {
        if (tid < TL) {
            const int j = c0 + tid;
            int c = -1, mk = 0;
            if (j < n_pick) {
                const int e = ul[j / kpool];
                c = blocks[(j % kpool) + (int64_t) (e >> 8) * sbl1];
                mk = e & 255;
            } else if (j < n_slot) {
                const int jj = j - n_pick, tl = jj / n_extra;
                if (t0 + tl < n_tok) { c = extra[jj % n_extra + (int64_t) (t0 + tl) * sex1]; mk = 1 << tl; }
            }
            if (c < 0 || c >= n_kv) { c = -1; mk = 0; }
            sCell[b][tid] = c; sMask[b][tid] = mk;
        }
    };
    // 每线程管 K、V 各 8 个 uint4：格子 r = tid / 4，8 维块 ch = (tid & 3) + 4 * i
    uint4 rk[8], rv[8];
    auto fetch = [&](int b) {
        const int r = tid >> 2, c = sCell[b][r];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ch = (tid & 3) + 4 * i;
            rk[i] = c >= 0 ? *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8) : make_uint4(0, 0, 0, 0);
            rv[i] = c >= 0 ? *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    cells(0, 0);
    HON6_SA_LBAR();
    fetch(0);

    hon6_v8f acc[DQ / 16];
#pragma unroll
    for (int i = 0; i < DQ / 16; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], l[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m[j] = -INFINITY; l[j] = 0.f; }

    int b = 0;
    for (int c0 = 0; c0 < n_slot; c0 += TL, b ^= 1) {
        {
            const int r = tid >> 2;
#pragma unroll
            for (int i = 0; i < 8; ++i) *(uint4 *) (sKV + r * KP + ((tid & 3) + 4 * i) * 8) = rk[i];
        }
        HON6_SA_LBAR();
        // 本行组在这 64 个键里有没有要算的（4 个四分之一波结论相同）
        const int mA = sMask[b][lane], mB = sMask[b][lane + 32];
        const bool act = __ballot((((mA | mB) >> (2 * rg)) & 3) != 0) != 0;
        hon6_v8f s0 = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) if (act) {
            const hon6_v16h a  = *(const hon6_v16h *) (sQ + (rg * 16 + l16) * KP + ks * 16);
            const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (dq * 16 + l16) * KP + ks * 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s0);
        }
        const int mk0 = sMask[b][dq * 16 + l16];
        float xs[8];
        if (act) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int bit = 1 << (2 * rg + (j >> 2));
                xs[j] = (mk0 & bit) ? s0[j] : -INFINITY;
                float mx = xs[j];
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                if (l16 == 0) sMx[rg][dq][2 * j + hi] = mx;
            }
        }
        HON6_SA_LBAR();
        // Vᵀ 写 LDS；准备下一轮格子
        {
            const int r = tid >> 2;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ch = (tid & 3) + 4 * i;
                const _Float16 * hv = (const _Float16 *) &rv[i];
#pragma unroll
                for (int e = 0; e < 8; ++e) sKV[(ch * 8 + e) * VP + r] = hv[e];
            }
        }
        if (c0 + TL < n_slot) cells(c0 + TL, b ^ 1);
        _Float16 * P = sP[rg];
        if (act)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mx = fmaxf(fmaxf(sMx[rg][0][2 * j + hi], sMx[rg][1][2 * j + hi]), fmaxf(sMx[rg][2][2 * j + hi], sMx[rg][3][2 * j + hi]));
            const float mn = fmaxf(m[j], mx);
            const float p0 = xs[j] == -INFINITY ? 0.f : __expf(xs[j] - mn);
            const float corr = m[j] == -INFINITY ? 0.f : __expf(m[j] - mn);
            float ps = p0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) ps += __shfl_xor(ps, o, 32);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int dt = 0; dt < DQ / 16; ++dt) acc[dt][j] *= corr;
            P[(2 * j + hi) * VP + dq * 16 + l16] = (_Float16) p0;
        }
        HON6_SA_LBAR();
        if (c0 + TL < n_slot) fetch(b ^ 1);
        if (act) {
            hon6_v16h pa[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) pa[kk] = *(const hon6_v16h *) (P + l16 * VP + kk * 16);
#pragma unroll
            for (int dt = 0; dt < DQ / 16; ++dt) {
                const int d0 = dq * DQ + dt * 16;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP + kk * 16);
                    acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[kk], b0, acc[dt]);
                }
            }
        }
        HON6_SA_LBAR();
    }
    // 四个四分之一的 l 相加（同一行组的 m 序列相同）
    HON6_SA_LBAR();
#pragma unroll
    for (int j = 0; j < 8; ++j) if (l16 == 0) sMx[rg][dq][2 * j + hi] = l[j];
    HON6_SA_LBAR();
#pragma unroll
    for (int j = 0; j < 8; ++j) l[j] = sMx[rg][0][2 * j + hi] + sMx[rg][1][2 * j + hi] + sMx[rg][2][2 * j + hi] + sMx[rg][3][2 * j + hi];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi, t = t0 + 2 * rg + (r >> 3), h = g * 8 + (r & 7);
        if (t >= n_tok) continue;
        const float il = l[j] > 0.f ? 1.f / l[j] : 0.f;
#pragma unroll
        for (int dt = 0; dt < DQ / 16; ++dt) dst[((int64_t) t * n_head + h) * D + dq * DQ + dt * 16 + l16] = acc[dt][j] * il;
    }
#endif
}

// ---------- v4：16 token 一块（并集访存比 8 token 省约 32%）----------
// 条目 64 位：(池号 << 16) | 16 位 token 掩码
static __global__ void __launch_bounds__(256) hon6_sa_union16(const uint32_t * __restrict__ bits, long long * __restrict__ list,
        int32_t * __restrict__ cnt, int n_tok, int W, int lmax) {
    const int tile = blockIdx.x, t0 = tile * 16, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    __shared__ int s_wsum[8], s_base;
    if (tid == 0) s_base = 0;
    long long * out = list + (int64_t) tile * lmax;
    for (int w0 = 0; w0 < W; w0 += 256) {
        const int w = w0 + tid;
        uint32_t b[16], U = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            b[i] = (w < W && t0 + i < n_tok) ? bits[(int64_t) (t0 + i) * W + w] : 0u;
            U |= b[i];
        }
        const int c = __popc(U);
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
        HON6_SA_LBAR();
        if (lane == 31) s_wsum[wave] = x;
        HON6_SA_LBAR();
        int off = s_base;
        for (int i = 0; i < wave; ++i) off += s_wsum[i];
        off += x - c;
        while (U) {
            const int bit = __ffs(U) - 1; U &= U - 1;
            int m = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) m |= ((b[i] >> bit) & 1) << i;
            out[off++] = ((long long) (w * 32 + bit) << 16) | m;
        }
        HON6_SA_LBAR();
        if (tid == 255) { int s2 = 0; for (int i = 0; i < 8; ++i) s2 += s_wsum[i]; s_base += s2; }
    }
    HON6_SA_LBAR();
    if (tid == 0) cnt[tile] = s_base;
}

// 按 8 个行组（每组 2 token）的出现模式稳定排序，让同模式的池挨在一起，波能整步跳过
static __global__ void __launch_bounds__(256) hon6_sa_sortpat16(const long long * __restrict__ in, long long * __restrict__ out,
        const int32_t * __restrict__ cnt, int lmax, const bool both_first) {
    const int tile = blockIdx.x, tid = threadIdx.x, n = cnt[tile];
    const long long * a = in + (int64_t) tile * lmax;
    long long * o = out + (int64_t) tile * lmax;
    __shared__ int hist[512], base[512], cntp[512];
    __shared__ short sp[256];
    hist[tid] = 0; hist[tid + 256] = 0;
    HON6_SA_LBAR();
    // both_first：两半都用到的池排最前（键 0..255），其余在后（256..511）；同键内按 8 个行组的模式
    auto pat = [both_first](long long e) { const int m = (int) (e & 0xffff); int p = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) p |= ((m >> (2 * g)) & 3) ? (1 << g) : 0;
        if (both_first && !((m & 0xff) && (m >> 8))) p += 256;
        return p; };
    for (int i = tid; i < n; i += 256) atomicAdd(&hist[pat(a[i])], 1);
    HON6_SA_LBAR();
    if (tid == 0) { int s2 = 0; for (int q = 0; q < 512; ++q) { base[q] = s2; s2 += hist[q]; } }
    HON6_SA_LBAR();
    for (int i0 = 0; i0 < n; i0 += 256) {
        const int i = i0 + tid;
        const long long e = i < n ? a[i] : 0;
        const int pe = i < n ? pat(e) : -1;
        sp[tid] = (short) pe;
        cntp[tid] = 0; cntp[tid + 256] = 0;
        HON6_SA_LBAR();
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += sp[j] == pe;
        if (i < n) { o[base[pe] + rank] = e; atomicAdd(&cntp[pe], 1); }
        HON6_SA_LBAR();
        base[tid] += cntp[tid]; base[tid + 256] += cntp[tid + 256];
        HON6_SA_LBAR();
    }
}

// 16 token 的有序并集拆成两个 8 token 块的列表（tt3 格式：池号 << 8 | 8 位掩码），保持顺序：两块的共有部分顺序相同，第二个块读时命中 L2
static __global__ void __launch_bounds__(256) hon6_sa_split16(const long long * __restrict__ in, const int32_t * __restrict__ cnt16, int lmax16,
        int32_t * __restrict__ out, int32_t * __restrict__ cnt8, int lmax8) {
    const int pr = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, n = cnt16[pr];
    const long long * a = in + (int64_t) pr * lmax16;
    int32_t * o0 = out + (int64_t) (2 * pr) * lmax8, * o1 = out + (int64_t) (2 * pr + 1) * lmax8;
    __shared__ int ws[2][8], sb[2];
    if (tid < 2) sb[tid] = 0;
    for (int i0 = 0; i0 < n; i0 += 256) {
        const int i = i0 + tid;
        const long long e = i < n ? a[i] : 0;
        const int m = (int) (e & 0xffff), p = (int) (e >> 16);
        const int f0 = i < n && (m & 0xff), f1 = i < n && (m >> 8);
        int x0 = f0, x1 = f1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y0 = __shfl_up(x0, o, 32), y1 = __shfl_up(x1, o, 32); if (lane >= o) { x0 += y0; x1 += y1; } }
        HON6_SA_LBAR();
        if (lane == 31) { ws[0][wave] = x0; ws[1][wave] = x1; }
        HON6_SA_LBAR();
        int b0 = sb[0], b1 = sb[1];
        for (int w = 0; w < wave; ++w) { b0 += ws[0][w]; b1 += ws[1][w]; }
        if (f0) o0[b0 + x0 - 1] = (p << 8) | (m & 0xff);
        if (f1) o1[b1 + x1 - 1] = (p << 8) | (m >> 8);
        HON6_SA_LBAR();
        if (tid == 0) { for (int w = 0; w < 8; ++w) { sb[0] += ws[0][w]; sb[1] += ws[1][w]; } }
    }
    HON6_SA_LBAR();
    if (tid == 0) { cnt8[2 * pr] = sb[0]; cnt8[2 * pr + 1] = sb[1]; }
}

// 512 线程 = 8 行组（16 行 = 2 token × 8 头）× 2 半。QK：每个波只算自己那半 D 的部分和（Q 半份放寄存器），经 LDS 与搭档相加；
// 之后同 tt3：每个波负责 16 个键的 softmax、DH 维的 P·V
#ifndef HON6_TT4_WPE
#define HON6_TT4_WPE 8
#endif
template <int D>
static __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(HON6_TT4_WPE)))
hon6_sparse_attn_tt4(
        const float * __restrict__ q, const half * __restrict__ k, const half * __restrict__ v,
        const long long * __restrict__ ulist, const int32_t * __restrict__ ucnt, const int lmax,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_head_kv, const int n_kv,
        const int kpool, const int n_extra,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sbl1, const int64_t sex1,
        const float scale, const bool skip_ok, const int tok_per_stream) {
#ifdef HON6_SA_WMMA
    constexpr int TT = 16, TL = 32, KP = D + 8, VP = TL + 8, DH = D / 2, KS = D / 32;   // KS：每半 D 的 16 维块数
    __shared__ _Float16 sKV[(TL * KP > D * VP) ? TL * KP : D * VP];
    __shared__ _Float16 sP[8][16 * VP];
    __shared__ float sS[8][2][8 * 32];
    __shared__ int sCell[2][TL], sMask[2][TL];
    __shared__ float sMx[8][2][16];

    const int tile = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv, t0 = tile * TT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int rg = wave & 7, dh = wave >> 3;
    const int st = t0 / tok_per_stream;
    const half * kb = k + g * sk1 + st * sk3;
    const half * vb = v + g * sv1 + st * sv3;

    // Q 半份进寄存器：行 rg*16+l16 → token t0+2rg+(l16>>3)，头 g*8+(l16&7)
    hon6_v16h qa[KS];
    {
        const int tq = t0 + 2 * rg + (l16 >> 3), hq = g * 8 + (l16 & 7);
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const float * qp = q + (int64_t) hq * sq1 + (int64_t) tq * sq2 + (dh * KS + kk) * 16;
#pragma unroll
            for (int e = 0; e < 16; e += 4) {
                const float4 x = tq < n_tok ? *(const float4 *) (qp + e) : make_float4(0.f, 0.f, 0.f, 0.f);
                qa[kk][e] = (_Float16) (x.x * scale); qa[kk][e + 1] = (_Float16) (x.y * scale);
                qa[kk][e + 2] = (_Float16) (x.z * scale); qa[kk][e + 3] = (_Float16) (x.w * scale);
            }
        }
    }
    const int n_u = ucnt[tile];
    const long long * ul = ulist + (int64_t) tile * lmax;
    const int n_pick = n_u * kpool, n_slot = n_pick + TT * n_extra;
    auto cells = [&](int c0, int b) {
        if (tid < TL) {
            const int j = c0 + tid;
            int c = -1, mk = 0;
            if (j < n_pick) {
                const long long e = ul[j / kpool];
                c = blocks[(j % kpool) + (int64_t) (e >> 16) * sbl1];
                mk = (int) (e & 0xffff);
            } else if (j < n_slot) {
                const int jj = j - n_pick, tl = jj / n_extra;
                if (t0 + tl < n_tok) { c = extra[jj % n_extra + (int64_t) (t0 + tl) * sex1]; mk = 1 << tl; }
            }
            if (c < 0 || c >= n_kv) { c = -1; mk = 0; }
            sCell[b][tid] = c; sMask[b][tid] = mk;
        }
    };
    // 每线程管 K、V 各 2 个 uint4：格子 r = tid / 16，8 维块 ch = (tid & 15) + 16 * i
    uint4 rk[2], rv[2];
    auto fetch = [&](int b) {
        const int r = tid >> 4, c = sCell[b][r];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ch = (tid & 15) + 16 * i;
            rk[i] = c >= 0 ? *(const uint4 *) (kb + (int64_t) c * sk2 + ch * 8) : make_uint4(0, 0, 0, 0);
            rv[i] = c >= 0 ? *(const uint4 *) (vb + (int64_t) c * sv2 + ch * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    cells(0, 0);
    __syncthreads();
    fetch(0);

    hon6_v8f acc[DH / 16];
#pragma unroll
    for (int i = 0; i < DH / 16; ++i) acc[i] = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], l[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m[j] = -INFINITY; l[j] = 0.f; }

    int b = 0;
    for (int c0 = 0; c0 < n_slot; c0 += TL, b ^= 1) {
        {
            const int r = tid >> 4;
#pragma unroll
            for (int i = 0; i < 2; ++i) *(uint4 *) (sKV + r * KP + ((tid & 15) + 16 * i) * 8) = rk[i];
        }
        __syncthreads();
        const bool act = !skip_ok || __ballot(((sMask[b][lane] >> (2 * rg)) & 3) != 0) != 0;
        // QK 部分和：两组 16 键，本波那半 D
        hon6_v8f s0 = hon6_v8f{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
        if (act) {
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                const int d0 = (dh * KS + kk) * 16;
                const hon6_v16h b0 = *(const hon6_v16h *) (sKV + l16 * KP + d0);
                const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (16 + l16) * KP + d0);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], b0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], b1, s1);
            }
            // 把搭档那组键的部分和交给它
            const hon6_v8f & give = dh ? s0 : s1;
#pragma unroll
            for (int j = 0; j < 8; ++j) sS[rg][1 - dh][j * 32 + lane] = give[j];
        }
        __syncthreads();
        const int mk0 = sMask[b][dh * 16 + l16];
        float xs[8];
        if (act) {
            const hon6_v8f & mine = dh ? s1 : s0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float sv = mine[j] + sS[rg][dh][j * 32 + lane];
                const int bit = 1 << (2 * rg + (j >> 2));
                xs[j] = (mk0 & bit) ? sv : -INFINITY;
                float mx = xs[j];
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                if (l16 == 0) sMx[rg][dh][2 * j + hi] = mx;
            }
        }
        __syncthreads();
        {
            const int r = tid >> 4;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch = (tid & 15) + 16 * i;
                const _Float16 * hv = (const _Float16 *) &rv[i];
#pragma unroll
                for (int e = 0; e < 8; ++e) sKV[(ch * 8 + e) * VP + r] = hv[e];
            }
        }
        if (c0 + TL < n_slot) cells(c0 + TL, b ^ 1);
        _Float16 * P = sP[rg];
        if (act)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mx = fmaxf(sMx[rg][0][2 * j + hi], sMx[rg][1][2 * j + hi]);
            const float mn = fmaxf(m[j], mx);
            const float p0 = xs[j] == -INFINITY ? 0.f : __expf(xs[j] - mn);
            const float corr = m[j] == -INFINITY ? 0.f : __expf(m[j] - mn);
            float ps = p0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) ps += __shfl_xor(ps, o, 32);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int dt = 0; dt < DH / 16; ++dt) acc[dt][j] *= corr;
            P[(2 * j + hi) * VP + dh * 16 + l16] = (_Float16) p0;
        }
        __syncthreads();
        if (c0 + TL < n_slot) fetch(b ^ 1);
        if (act) {
            const hon6_v16h pa0 = *(const hon6_v16h *) (P + l16 * VP);
            const hon6_v16h pa1 = *(const hon6_v16h *) (P + l16 * VP + 16);
#pragma unroll
            for (int dt = 0; dt < DH / 16; ++dt) {
                const int d0 = dh * DH + dt * 16;
                const hon6_v16h b0 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP);
                const hon6_v16h b1 = *(const hon6_v16h *) (sKV + (d0 + l16) * VP + 16);
                acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, b0, acc[dt]);
                acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, b1, acc[dt]);
            }
        }
        __syncthreads();
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) if (l16 == 0) sMx[rg][dh][2 * j + hi] = l[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) l[j] = sMx[rg][0][2 * j + hi] + sMx[rg][1][2 * j + hi];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi, t = t0 + 2 * rg + (r >> 3), h = g * 8 + (r & 7);
        if (t >= n_tok) continue;
        const float il = l[j] > 0.f ? 1.f / l[j] : 0.f;
#pragma unroll
        for (int dt = 0; dt < DH / 16; ++dt) dst[((int64_t) t * n_head + h) * D + dh * DH + dt * 16 + l16] = acc[dt][j] * il;
    }
#endif
}

// 合并各段：一个块 = (token, 头)，D/2 个线程
template <int D>
static __global__ void hon6_sparse_attn_combine(
        const float * __restrict__ part_o, const float2 * __restrict__ part_ml, float * __restrict__ dst,
        const int n_tok, const int n_head, const int n_split) {
    GGML_HIP_KPRO();
    const int64_t th = blockIdx.x;   // t * n_head + h
    float M = -INFINITY;
    for (int sp = 0; sp < n_split; ++sp) M = fmaxf(M, part_ml[sp * (int64_t) n_tok * n_head + th].x);
    float L = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int sp = 0; sp < n_split; ++sp) {
        const int64_t row = sp * (int64_t) n_tok * n_head + th;
        const float2 ml = part_ml[row];
        if (ml.x == -INFINITY) continue;
        const float w = __expf(ml.x - M);
        L += ml.y * w;
        const float2 po = ((const float2 *) (part_o + row * D))[threadIdx.x];
        acc.x += po.x * w; acc.y += po.y * w;
    }
    const float il = L > 0.0f ? 1.0f / L : 0.0f;
    ((float2 *) (dst + th * D))[threadIdx.x] = make_float2(acc.x * il, acc.y * il);
}

bool ggml_cuda_hon6_sparse_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (q->ne[0] != 256 || q->ne[1] / k->ne[1] != 8) return false;
    if (k->nb[0] != sizeof(half) || v->nb[0] != sizeof(half)) return false;
    if (k->nb[2] % 16 != 0 || v->nb[2] % 16 != 0 || k->nb[1] % 16 != 0 || v->nb[1] % 16 != 0) return false;
    return true;
}

void ggml_cuda_hon6_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * k      = dst->src[1];
    const ggml_tensor * v      = dst->src[2];
    const ggml_tensor * top_k  = dst->src[3];
    const ggml_tensor * score  = dst->src[4];
    const ggml_tensor * blocks = dst->src[5];
    const ggml_tensor * extra  = dst->src[6];

    constexpr int D = 256, G = 8;
    const float scale = ggml_get_op_params_f32(dst, 0);

    const int n_tok     = q->ne[2];
    const int n_head    = q->ne[1];
    const int n_head_kv = k->ne[1];
    const int n_kv      = k->ne[2];
    const int n_stream  = k->ne[3];
    const int n_top     = top_k->ne[0];
    const int kpool     = blocks->ne[0];
    const int n_pool    = blocks->ne[1];
    const int n_extra   = extra->ne[0];

    const int n_slot  = n_top * kpool + n_extra;
    const int n_tiles = (n_slot + HON6_TILE - 1) / HON6_TILE;
    const int n_blk   = n_tok * n_head_kv;
    // 生成阶段块太少就按格子拆段，目标每个计算单元 4 个块以上
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    int n_split = 1;
    if (n_blk < 4 * nsm) {
        n_split = std::min(n_tiles, (4 * nsm + n_blk - 1) / n_blk);
        n_split = std::max(n_split, 1);
    }
    if (const char * e = getenv("HON6_SA_SPLIT")) n_split = std::max(1, atoi(e));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float>  part_o(ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ml(ctx.pool());
    if (n_split > 1) {
        part_o.alloc((size_t) n_split * n_tok * n_head * D);
        part_ml.alloc((size_t) n_split * n_tok * n_head);
    }

    const size_t fs = sizeof(float), hs = sizeof(half), is = sizeof(int32_t);
    static const bool use_tt = !getenv("HON6_SA_TT") || atoi(getenv("HON6_SA_TT")) != 0;
    static const int tt_ver0 = getenv("HON6_SA_TT") ? atoi(getenv("HON6_SA_TT")) : 6;   // 12-06 v6（4 token 一块，参考 gufo）：32K +1.5%、128K +3%
    // gufo v0.40 的稀疏窗口 WMMA 注意力（HON6_SA40）：要求位置张量、单路、16×256 头 / 2 KV 头、q/k/v 行连续、格子号 = 位置
    static const bool sa40 = !getenv("HON6_SA40") || atoi(getenv("HON6_SA40")) != 0;   // 12-07 默认开：32K +6%、128K +6%
    if (sa40 && dst->src[7] && n_stream == 1 && n_head == 16 && n_head_kv == 2 && n_tok >= 4 &&
            q->nb[1] == D * fs && q->nb[2] == (size_t) n_head * D * fs &&
            k->nb[1] == D * hs && k->nb[2] == (size_t) n_head_kv * D * hs && v->nb[1] == D * hs && v->nb[2] == (size_t) n_head_kv * D * hs) {
        const int Wm = (n_kv + 3) / 4 / 32 + 2;   // 覆盖到最后一个 token 的未满块
        ggml_cuda_pool_alloc<uint32_t> bits(ctx.pool(), (size_t) n_tok * Wm);
        CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, (size_t) n_tok * Wm * sizeof(uint32_t), stream));
        hon6_sa_selbits<<<n_tok, 256, 0, stream>>>((const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data, bits.get(),
            n_top, n_pool, Wm, top_k->nb[1] / is, score->nb[1] / fs);
        const bool ok = hon6_sa40_run((const float *) q->data, (const half *) k->data, (const half *) v->data, bits.get(), (uint32_t) Wm,
            (float *) dst->data, (uint32_t) n_tok, (const int32_t *) dst->src[7]->data, stream);
        GGML_ASSERT(ok && "hon6_sa40 失败");
        return;
    }
    if (tt_ver0 == 6 && use_tt && n_split == 1 && (n_tok / n_stream) % 4 == 0 && D == 256 && n_head == n_head_kv * 8) {
        const int W = (n_pool + 31) / 32, n_tile = n_tok / 4, lmax = std::min(n_pool, 4 * n_top);
        ggml_cuda_pool_alloc<uint32_t> bits(ctx.pool(), (size_t) n_tok * W);
        ggml_cuda_pool_alloc<int32_t>  ul(ctx.pool(), (size_t) n_tile * lmax);
        ggml_cuda_pool_alloc<int32_t>  uc(ctx.pool(), n_tile);
        CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, (size_t) n_tok * W * sizeof(uint32_t), stream));
        hon6_sa_selbits<<<n_tok, 256, 0, stream>>>((const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data, bits.get(),
            n_top, n_pool, W, top_k->nb[1] / is, score->nb[1] / fs);
        hon6_sa_union<4><<<n_tile, 256, 0, stream>>>(bits.get(), ul.get(), uc.get(), n_tok, W, lmax);
        hon6_sparse_attn_t4<D><<<n_tile * n_head_kv, 256, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ul.get(), uc.get(), lmax, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale);
        if (getenv("HON6_SA_CMP")) {
            // 调试：同一批数据用 8 token 版（tt3）再算一遍，比较输出
            const int nt8 = n_tok / 8, lm8 = std::min(n_pool, 8 * n_top);
            ggml_cuda_pool_alloc<int32_t> ul8(ctx.pool(), (size_t) nt8 * lm8), uc8(ctx.pool(), nt8);
            ggml_cuda_pool_alloc<float> ref(ctx.pool(), (size_t) n_tok * n_head * D);
            hon6_sa_union<8><<<nt8, 256, 0, stream>>>(bits.get(), ul8.get(), uc8.get(), n_tok, W, lm8);
            hon6_sparse_attn_tt3<D><<<nt8 * n_head_kv, 256, 0, stream>>>(
                (const float *) q->data, (const half *) k->data, (const half *) v->data,
                ul8.get(), uc8.get(), lm8, (const int32_t *) blocks->data, (const int32_t *) extra->data,
                ref.get(), n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
                q->nb[1] / fs, q->nb[2] / fs,
                k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
                v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
                blocks->nb[1] / is, extra->nb[1] / is, scale, false, 0);
            const size_t N = (size_t) n_tok * n_head * D;
            std::vector<float> a1(N), a2(N);
            cudaStreamSynchronize(stream);
            cudaMemcpy(a1.data(), dst->data, N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(a2.data(), ref.get(), N * 4, cudaMemcpyDeviceToHost);
            double md = 0, ma = 0; size_t at = 0, nbad = 0;
            for (size_t i = 0; i < N; ++i) { const double d = fabs(a1[i] - a2[i]); ma = std::max(ma, (double) fabs(a2[i])); if (d > md) { md = d; at = i; } nbad += d > 1e-2; }
            fprintf(stderr, "sa_cmp t4 vs tt3：最大差 %.4g（位置 token %zu 头 %zu 维 %zu，值 %.4g vs %.4g），最大幅值 %.3g，差>0.01 的 %zu / %zu\n",
                md, at / (n_head * D), at / D % n_head, at % D, a1[at], a2[at], ma, nbad, N);
        }
        return;
    }
    if (tt_ver0 == 5 && use_tt && n_split == 1 && (n_tok / n_stream) % 16 == 0) {
        const int W = (n_pool + 31) / 32, n_pair = n_tok / 16, n_tile = n_pair * 2;
        const int lmax16 = std::min(n_pool, 16 * n_top), lmax8 = std::min(n_pool, 8 * n_top);
        ggml_cuda_pool_alloc<uint32_t>  bits(ctx.pool(), (size_t) n_tok * W);
        ggml_cuda_pool_alloc<long long> u16(ctx.pool(), (size_t) n_pair * lmax16);
        ggml_cuda_pool_alloc<long long> u16s(ctx.pool(), (size_t) n_pair * lmax16);
        ggml_cuda_pool_alloc<int32_t>   c16(ctx.pool(), n_pair);
        ggml_cuda_pool_alloc<int32_t>   ul(ctx.pool(), (size_t) n_tile * lmax8);
        ggml_cuda_pool_alloc<int32_t>   uc(ctx.pool(), n_tile);
        CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, (size_t) n_tok * W * sizeof(uint32_t), stream));
        hon6_sa_selbits<<<n_tok, 256, 0, stream>>>((const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data, bits.get(),
            n_top, n_pool, W, top_k->nb[1] / is, score->nb[1] / fs);
        hon6_sa_union16<<<n_pair, 256, 0, stream>>>(bits.get(), u16.get(), c16.get(), n_tok, W, lmax16);
        hon6_sa_sortpat16<<<n_pair, 256, 0, stream>>>(u16.get(), u16s.get(), c16.get(), lmax16, true);
        static const bool fake_c = getenv("HON6_SA_FAKEC") != nullptr;
        static const int sa_xm = getenv("HON6_SA_XM") ? atoi(getenv("HON6_SA_XM")) : 0;   // 消融实验位：1 QK 2 softmax 4 Vᵀ写 8 PV 16 全局读   // 实验：所有格子读同一行（测纯计算）
        hon6_sa_split16<<<n_pair, 256, 0, stream>>>(u16s.get(), c16.get(), lmax16, ul.get(), uc.get(), lmax8);
        hon6_sparse_attn_tt3<D><<<n_tile * n_head_kv, 256, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ul.get(), uc.get(), lmax8, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, fake_c ? 0 : k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, fake_c ? 0 : v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale, true, sa_xm);
        return;
    }
    if (tt_ver0 == 4 && use_tt && n_split == 1 && (n_tok / n_stream) % 16 == 0) {
        const int W = (n_pool + 31) / 32, n_tile = n_tok / 16;
        const int lmax = std::min(n_pool, 16 * n_top);
        ggml_cuda_pool_alloc<uint32_t>  bits(ctx.pool(), (size_t) n_tok * W);
        ggml_cuda_pool_alloc<long long> ul(ctx.pool(), (size_t) n_tile * lmax);
        ggml_cuda_pool_alloc<long long> ul2(ctx.pool(), (size_t) n_tile * lmax);
        ggml_cuda_pool_alloc<int32_t>   uc(ctx.pool(), n_tile);
        CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, (size_t) n_tok * W * sizeof(uint32_t), stream));
        hon6_sa_selbits<<<n_tok, 256, 0, stream>>>((const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data, bits.get(),
            n_top, n_pool, W, top_k->nb[1] / is, score->nb[1] / fs);
        hon6_sa_union16<<<n_tile, 256, 0, stream>>>(bits.get(), ul.get(), uc.get(), n_tok, W, lmax);
        static const int sa_mode4 = getenv("HON6_SA_SKIP") ? atoi(getenv("HON6_SA_SKIP")) : 1;
        const long long * ulp = ul.get();
        if (sa_mode4 == 1 || sa_mode4 == 2) {
            hon6_sa_sortpat16<<<n_tile, 256, 0, stream>>>(ul.get(), ul2.get(), uc.get(), lmax, false);
            ulp = ul2.get();
        }
        hon6_sparse_attn_tt4<D><<<n_tile * n_head_kv, 512, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ulp, uc.get(), lmax, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale, sa_mode4 == 1 || sa_mode4 == 3, n_tok / n_stream);
        return;
    }
    if (use_tt && n_split == 1 && (n_tok / n_stream) % HON6_TT == 0) {
        const int W = (n_pool + 31) / 32, n_tile = (n_tok + HON6_TT - 1) / HON6_TT;
        const int lmax = std::min(n_pool, HON6_TT * n_top);
        ggml_cuda_pool_alloc<uint32_t> bits(ctx.pool(), (size_t) n_tok * W);
        ggml_cuda_pool_alloc<int32_t>  ul(ctx.pool(), (size_t) n_tile * lmax);
        ggml_cuda_pool_alloc<int32_t>  uc(ctx.pool(), n_tile);
        CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, (size_t) n_tok * W * sizeof(uint32_t), stream));
        hon6_sa_selbits<<<n_tok, 256, 0, stream>>>((const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data, bits.get(),
            n_top, n_pool, W, top_k->nb[1] / is, score->nb[1] / fs);
        hon6_sa_union<<<n_tile, 256, 0, stream>>>(bits.get(), ul.get(), uc.get(), n_tok, W, lmax);
        if (getenv("HON6_SA_DBG")) {
            std::vector<int32_t> h(n_tile); cudaStreamSynchronize(stream);
            cudaMemcpy(h.data(), uc.get(), n_tile * 4, cudaMemcpyDeviceToHost);
            double a = 0; int mx = 0; for (int x : h) { a += x; mx = std::max(mx, x); }
            fprintf(stderr, "sa_union n_pool=%d n_top=%d 平均并集 %.0f 最大 %d（单 token 最多 %d）kpool=%d n_extra=%d head=%d/%d n_kv=%d\n", n_pool, n_top, a / n_tile, mx, std::min(n_top, n_pool), kpool, n_extra, n_head, n_head_kv, n_kv);
            if (getenv("HON6_SA_DBG2")) {
                std::vector<uint32_t> hb((size_t) n_tok * W);
                cudaMemcpy(hb.data(), bits.get(), hb.size() * 4, cudaMemcpyDeviceToHost);
                for (int G : {1, 2, 4, 8, 16, 32, 64}) {
                    double tot = 0; int ng = 0;
                    for (int t0 = 0; t0 + G <= n_tok; t0 += G, ++ng) {
                        int c = 0;
                        for (int w = 0; w < W; ++w) { uint32_t o = 0; for (int t = t0; t < t0 + G; ++t) o |= hb[(size_t) t * W + w]; c += __builtin_popcount(o); }
                        tot += c;
                    }
                    fprintf(stderr, "  %d token 并集平均 %.0f（每 token %.0f）\n", G, tot / ng, tot / ng / G);
                }
            }
        }
        static const int tt_ver = getenv("HON6_SA_TT") ? atoi(getenv("HON6_SA_TT")) : 3;
        static const int sa_mode = getenv("HON6_SA_SKIP") ? atoi(getenv("HON6_SA_SKIP")) : 1;   // 0 不排序；1 排序+跳过；2 只排序；3 不排序只跳过（池号顺序）
        const bool sa_skip = sa_mode == 1 || sa_mode == 2;
        ggml_cuda_pool_alloc<int32_t> ul2(ctx.pool());
        const int32_t * ulp = ul.get();
        if (tt_ver >= 2 && sa_skip) {
            ul2.alloc((size_t) n_tile * lmax);
            hon6_sa_sortpat<<<n_tile, 256, 0, stream>>>(ul.get(), ul2.get(), uc.get(), lmax);
            ulp = ul2.get();
        }
        if (tt_ver == 3) hon6_sparse_attn_tt3<D><<<n_tile * n_head_kv, 256, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ulp, uc.get(), lmax, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale, sa_mode == 1 || sa_mode == 3);
        else if (tt_ver == 2) hon6_sparse_attn_tt2<D><<<n_tile * n_head_kv, 256, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ulp, uc.get(), lmax, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale, sa_mode == 1 || sa_mode == 3);
        else
        hon6_sparse_attn_tt<D><<<n_tile * n_head_kv, 128, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            ul.get(), uc.get(), lmax, (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data, n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream, kpool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            blocks->nb[1] / is, extra->nb[1] / is, scale);
        return;
    }
    static const bool use_wmma = !getenv("HON6_SA_SCALAR");
    if (use_wmma && n_split == 1 && n_head == n_head_kv * 8) {
        hon6_sparse_attn_wmma<D><<<n_blk, 128, 0, stream>>>(
            (const float *) q->data, (const half *) k->data, (const half *) v->data,
            (const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data,
            (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (float *) dst->data,
            n_head, n_head_kv, n_kv, n_tok / n_stream,
            n_top, kpool, n_pool, n_extra,
            q->nb[1] / fs, q->nb[2] / fs,
            k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
            v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
            top_k->nb[1] / is, score->nb[1] / fs, blocks->nb[1] / is, extra->nb[1] / is,
            scale);
        return;
    }
    dim3 grid(n_blk, n_split, 1);
    hon6_sparse_attn_kernel<D, G><<<grid, G * 32, 0, stream>>>(
        (const float *) q->data, (const half *) k->data, (const half *) v->data,
        (const int32_t *) top_k->data, hon6_lif_ok(score) ? nullptr : (const float *) score->data,
        (const int32_t *) blocks->data, (const int32_t *) extra->data,
        (float *) dst->data, n_split > 1 ? part_o.get() : nullptr, n_split > 1 ? part_ml.get() : nullptr,
        n_tok, n_head, n_head_kv, n_kv, n_tok / n_stream,
        n_top, kpool, n_pool, n_extra, n_split,
        q->nb[1] / fs, q->nb[2] / fs,
        k->nb[1] / hs, k->nb[2] / hs, k->nb[3] / hs,
        v->nb[1] / hs, v->nb[2] / hs, v->nb[3] / hs,
        top_k->nb[1] / is, score->nb[1] / fs, blocks->nb[1] / is, extra->nb[1] / is,
        scale);
    if (n_split > 1) {
        hon6_sparse_attn_combine<D><<<n_tok * n_head, D / 2, 0, stream>>>(
            part_o.get(), part_ml.get(), (float *) dst->data, n_tok, n_head, n_split);
    }
}

// ---------- hon6 空洞因果深度卷积（PLE 用）：块 = 64 个通道 × 128 个时间步（每个 token 连续写 256B） ----------
// 读沿时间连续（长读段），写沿通道（输出 [C, T]），省掉 im2col + 矩阵乘 + 转置拷贝
#define DW_C 64
#define DW_T 128
static __device__ __forceinline__ float dw_ld(const float * p, int i) { return p[i]; }
static __device__ __forceinline__ float dw_ld(const half * p, int i) { return __half2float(p[i]); }
static __device__ __forceinline__ float dw_ld(const nv_bfloat16 * p, int i) { return __bfloat162float(p[i]); }
template <int K, typename WT>
static __global__ void __launch_bounds__(256) hon6_dwconv_kernel(const float * __restrict__ x, const WT * __restrict__ w, float * __restrict__ dst,
        const int L, const int T, const int C, const int dil, const int silu, const int64_t sx1, const int64_t sx2) {
    extern __shared__ float tile[];   // [DW_C][DW_T + hist]
    const int hist = (K - 1) * dil, TW = DW_T + hist;
    const int t0 = blockIdx.x * DW_T, c0 = blockIdx.y * DW_C, s = blockIdx.z, tid = threadIdx.x;
    const float * xs = x + s * sx2;
    for (int e = tid; e < DW_C * TW; e += 256) {
        const int c = e / TW, j = e % TW, t = t0 + j;
        tile[e] = (c0 + c < C && t < L) ? xs[(int64_t) (c0 + c) * sx1 + t] : 0.f;
    }
    __syncthreads();
    for (int e = tid; e < DW_C * DW_T; e += 256) {
        const int c = e % DW_C, j = e / DW_C, t = t0 + j;
        if (t >= T || c0 + c >= C) continue;
        float y = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) y += dw_ld(w, (c0 + c) * K + k) * tile[c * TW + j + k * dil];
        if (silu) y = y / (1.f + __expf(-y));
        dst[((int64_t) s * T + t) * C + c0 + c] = y;
    }
}

// token 布局：一线程一个 (t, c)，c 连续；τ<0 时从 state 读
template <int K, typename WT>
static __global__ void __launch_bounds__(256) hon6_dwconv_tok_kernel(const float * __restrict__ st, const float * __restrict__ x, const WT * __restrict__ w,
        float * __restrict__ dst, const int T, const int C, const int dil, const int silu,
        const int64_t ss1, const int64_t ss2, const int64_t sx1, const int64_t sx2) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, s = blockIdx.z;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int tau = t - (K - 1 - k) * dil;
        const float v = tau >= 0 ? x[s * sx2 + (int64_t) tau * sx1 + c] : st[s * ss2 + (int64_t) c * ss1 + hist + tau];
        y += dw_ld(w, c * K + k) * v;
    }
    if (silu) y = y / (1.f + expf(-y));   // 和 ssm_conv 的 silu 一致（精确 expf）
    dst[((int64_t) s * T + t) * C + c] = y;
}

// 同上，另外把前 n_norm 个通道按 128 一组做 l2 归一化（HON6_GDN_L2F=1 时用）
template <int K, typename WT, bool L2 = true>
static __global__ void __launch_bounds__(256) hon6_dwconv_tok_l2_kernel(const float * __restrict__ st, const float * __restrict__ x, const WT * __restrict__ w,
        float * __restrict__ dst, const int T, const int C, const int dil, const int silu,
        const int64_t ss1, const int64_t ss2, const int64_t sx1, const int64_t sx2, const int n_norm = 0, const float eps = 0.f) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, s = blockIdx.z;
    if (!L2 && c >= C) return;   // L2 时 C % 256 == 0，不提前返回（后面有块内同步）
    const int hist = (K - 1) * dil;
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int tau = t - (K - 1 - k) * dil;
        const float v = tau >= 0 ? x[s * sx2 + (int64_t) tau * sx1 + c] : st[s * ss2 + (int64_t) c * ss1 + hist + tau];
        y += dw_ld(w, c * K + k) * v;
    }
    if (silu) y = y / (1.f + expf(-y));   // 和 ssm_conv 的 silu 一致（精确 expf）
    if constexpr (L2) {
        // 前 n_norm 个通道：每 128 个（4 个波）一组，y ← rms_norm(y, eps/128) / √128（= build_gdn_l2_norm）
        if (blockIdx.x * 256 < n_norm) {
            __shared__ float sw[8];
            float ss = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
            if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
            __syncthreads();
            const int h4 = (threadIdx.x >> 7) * 4;
            const float tot = sw[h4] + sw[h4 + 1] + sw[h4 + 2] + sw[h4 + 3];
            const float sc = rsqrtf(tot / 128.f + eps / 128.f);
            y = (y * sc) * (1.0f / sqrtf(128.f));
        }
    }
    dst[((int64_t) s * T + t) * C + c] = y;
}

void ggml_cuda_hon6_dwconv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[2] != nullptr) {
        const ggml_tensor * st = dst->src[0], * w = dst->src[1], * x = dst->src[2];
        const int dil = ggml_get_op_params_i32(dst, 0), silu = ggml_get_op_params_i32(dst, 1);
        const int K = w->ne[0], C = x->ne[0], T = x->ne[1], S = x->ne[2];
        const dim3 grid((C + 255) / 256, T, S);
        cudaStream_t cs = ctx.stream();
        const float * sp = (const float *) st->data, * xp = (const float *) x->data; float * dp = (float *) dst->data;
        const int64_t ss1 = st->nb[1] / 4, ss2 = st->nb[2] / 4, sx1 = x->nb[1] / 4, sx2 = x->nb[2] / 4;
        const int n_norm = ggml_get_op_params_i32(dst, 2);
        const float l2eps = ggml_get_op_params_f32(dst, 3);
        auto go = [&](auto * wp) {
            if (n_norm > 0) {
                GGML_ASSERT(K == 4 && C % 256 == 0);
                hon6_dwconv_tok_l2_kernel<4, std::remove_const_t<std::remove_pointer_t<decltype(wp)>>, true><<<grid, 256, 0, cs>>>(sp, xp, wp, dp, T, C, dil, silu, ss1, ss2, sx1, sx2, n_norm, l2eps);
                return;
            }
            switch (K) {
                case 4: hon6_dwconv_tok_kernel<4><<<grid, 256, 0, cs>>>(sp, xp, wp, dp, T, C, dil, silu, ss1, ss2, sx1, sx2); break;
                case 3: hon6_dwconv_tok_kernel<3><<<grid, 256, 0, cs>>>(sp, xp, wp, dp, T, C, dil, silu, ss1, ss2, sx1, sx2); break;
                case 2: hon6_dwconv_tok_kernel<2><<<grid, 256, 0, cs>>>(sp, xp, wp, dp, T, C, dil, silu, ss1, ss2, sx1, sx2); break;
                default: GGML_ABORT("hon6_dwconv_tok: 不支持的卷积核 %d", K);
            }
        };
        if (w->type == GGML_TYPE_F16) go((const half *) w->data);
        else if (w->type == GGML_TYPE_BF16) go((const nv_bfloat16 *) w->data);
        else go((const float *) w->data);
        return;
    }
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int dil = ggml_get_op_params_i32(dst, 0), silu = ggml_get_op_params_i32(dst, 1);
    const int K = w->ne[0], C = x->ne[1], S = x->ne[2], L = x->ne[0], T = dst->ne[1];
    const dim3 grid((T + DW_T - 1) / DW_T, (C + DW_C - 1) / DW_C, S);
    if (getenv("HON6_DW_DBG")) fprintf(stderr, "hon6_dwconv 通道布局: %s ← %s(%s) K=%d C=%d S=%d L=%d T=%d dil=%d sx1=%lld\n", dst->name, x->name, ggml_op_desc(x), K, C, S, L, T, dil, (long long) (x->nb[1] / 4));
    const size_t lds = (size_t) DW_C * (DW_T + (K - 1) * dil) * sizeof(float);
    cudaStream_t st = ctx.stream();
    const float * xp = (const float *) x->data; float * dp = (float *) dst->data;
    const int64_t sx1 = x->nb[1] / 4, sx2 = x->nb[2] / 4;
    auto go = [&](auto * wp) {
        switch (K) {
            case 4: hon6_dwconv_kernel<4><<<grid, 256, lds, st>>>(xp, wp, dp, L, T, C, dil, silu, sx1, sx2); break;
            case 3: hon6_dwconv_kernel<3><<<grid, 256, lds, st>>>(xp, wp, dp, L, T, C, dil, silu, sx1, sx2); break;
            case 2: hon6_dwconv_kernel<2><<<grid, 256, lds, st>>>(xp, wp, dp, L, T, C, dil, silu, sx1, sx2); break;
            default: GGML_ABORT("hon6_dwconv: 不支持的卷积核 %d", K);
        }
    };
    if (w->type == GGML_TYPE_F16) go((const half *) w->data);
    else if (w->type == GGML_TYPE_BF16) go((const nv_bfloat16 *) w->data);
    else go((const float *) w->data);
}

// ---------- hon6 超连接合并 + 分组 RMSNorm：一块一行（一个 token 的一条流），float4 ----------
template <int NPT, bool QX = false>   // 每线程 float4 个数；QX：顺带写 xn 的 int8 副本（每 256 个一组缩放，片段布局）
static __global__ void __launch_bounds__(256) hon6_hc_post_norm_kernel(
        const float * __restrict__ x, const float * __restrict__ res, const float * __restrict__ inj, const float * __restrict__ wn,
        float * __restrict__ out_r, float * __restrict__ out_n, const int E, const int hc,
        const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t si0, const int64_t si1, const float eps,
        int8_t * __restrict__ xq = nullptr, float * __restrict__ xs = nullptr, const bool rbf = false,
        const float * __restrict__ xp = nullptr, const float * __restrict__ injp = nullptr, const int64_t sxp1 = 0, const bool wr = true,
        const half * __restrict__ myh = nullptr, const float * __restrict__ mw = nullptr, const float * __restrict__ msh = nullptr,
        const float * __restrict__ msg = nullptr) {
    const int s = blockIdx.x % hc, t = blockIdx.x / hc, tid = threadIdx.x;
    const float g = 2.f / (1.f + __expf(-inj[s * si0 + t * si1]));
    // 延迟合并（参考 gufo HcCombine 的 prior）：先加上一次（注意力）的输出，再加本次，运算顺序与两步合并相同
    const float gp = xp ? 2.f / (1.f + __expf(-injp[s * si0 + t * si1])) : 0.f;
    const float4 * xr = (const float4 *) (x + t * sx1);
    const float4 * xpr = xp ? (const float4 *) (xp + t * sxp1) : nullptr;
    const float4 * rr = (const float4 *) (res + s * sr1 + t * sr2);
    float4 v[NPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int c = tid + i * 256;
        if (c * 4 < E) {
            float4 a = rr[c];
            float4 b;
            if (myh) {
                // MoE 收尾（与 hon6_moe_wsum_h 同式同序）：Σ_e w_e·专家行 + sigmoid(sg)·共享专家
                b = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float we = mw[t * 8 + e];
                    const uint2 raw = *(const uint2 *) (myh + ((int64_t) t * 8 + e) * E + c * 4);
                    const half2 h0 = *(const half2 *) &raw.x, h1 = *(const half2 *) &raw.y;
                    b.x += __low2float(h0) * we; b.y += __high2float(h0) * we; b.z += __low2float(h1) * we; b.w += __high2float(h1) * we;
                }
                if (msh) {
                    const float gs = 1.f / (1.f + expf(-msg[t]));
                    const float4 v = *(const float4 *) (msh + (int64_t) t * E + c * 4);
                    b.x += v.x * gs; b.y += v.y * gs; b.z += v.z * gs; b.w += v.w * gs;
                }
            } else {
                b = xr[c];
            }
            if (xpr) {
                const float4 bp = xpr[c];
                a = make_float4(a.x + bp.x * gp, a.y + bp.y * gp, a.z + bp.z * gp, a.w + bp.w * gp);
                asm volatile("" : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w));   // 保留两步合并的 f32 舍入边界
            }
            v[i] = make_float4(a.x + b.x * g, a.y + b.y * g, a.z + b.z * g, a.w + b.w * g);
            ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = ss;
    __syncthreads();
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += sw[i];
    const float sc = rsqrtf(ss / E + eps);
    const int64_t row = (int64_t) blockIdx.x * E;
    float4 * orr = (float4 *) (out_r + row), * onn = (float4 *) (out_n ? out_n + row : nullptr);
    const float4 * w4 = (const float4 *) (wn + (int64_t) s * E);
    float4 nv[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int c = tid + i * 256;
        if (c * 4 < E) {
            if (rbf) {   // 实验：残差舍入到 bf16 精度（就近偶数）
                auto rb = [](float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return __uint_as_float(u & 0xffff0000u); };
                v[i] = make_float4(rb(v[i].x), rb(v[i].y), rb(v[i].z), rb(v[i].w));
            }
            if (wr) orr[c] = v[i];
            const float4 w = w4[c];
            nv[i] = make_float4(v[i].x * sc * w.x, v[i].y * sc * w.y, v[i].z * sc * w.z, v[i].w * sc * w.w);
            if (out_n) onn[c] = nv[i];
        }
    }
    if constexpr (QX) {
        // 每 64 个线程（2 个波）管一组 256 个值；E == NPT*1024
        __shared__ float sm[NPT][8];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            float m = fmaxf(fmaxf(fabsf(nv[i].x), fabsf(nv[i].y)), fmaxf(fabsf(nv[i].z), fabsf(nv[i].w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if ((tid & 31) == 0) sm[i][tid >> 5] = m;
        }
        __syncthreads();
        const int K = E * hc, KB = K / 32, G = K / 256;
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int wv = tid >> 5, gl = wv >> 1;
            const float m = fmaxf(sm[i][gl * 2], sm[i][gl * 2 + 1]);
            const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            const int e = (tid + i * 256) * 4, k = s * E + e;
            const uint32_t q = (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].x * id) | (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].y * id) << 8 |
                               (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].z * id) << 16 | (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].w * id) << 24;
            *(uint32_t *) (xq + hon6_i8_off(t, k, KB)) = q;
            if ((tid & 63) == 0) xs[(int64_t) t * G + k / 256] = d;
        }
    }
}

// MoE 收尾融合版：一块一个 token，MoE 求和只算一次，再依次处理 hc 路（每路代码同 hon6_hc_post_norm_kernel）
template <int NPT, bool QX = false>
static __global__ void __launch_bounds__(256) hon6_hc_post_moe_kernel(
        const float * __restrict__ x, const float * __restrict__ res, const float * __restrict__ inj, const float * __restrict__ wn,
        float * __restrict__ out_r, float * __restrict__ out_n, const int E, const int hc,
        const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t si0, const int64_t si1, const float eps,
        int8_t * __restrict__ xq = nullptr, float * __restrict__ xs = nullptr, const bool rbf = false,
        const float * __restrict__ xp = nullptr, const float * __restrict__ injp = nullptr, const int64_t sxp1 = 0, const bool wr = true,
        const half * __restrict__ myh = nullptr, const float * __restrict__ mw = nullptr, const float * __restrict__ msh = nullptr,
        const float * __restrict__ msg = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float4 bm[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int c = tid + i * 256;
        bm[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c * 4 < E) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float we = mw[t * 8 + e];
                const uint2 raw = *(const uint2 *) (myh + ((int64_t) t * 8 + e) * E + c * 4);
                const half2 h0 = *(const half2 *) &raw.x, h1 = *(const half2 *) &raw.y;
                bm[i].x += __low2float(h0) * we; bm[i].y += __high2float(h0) * we; bm[i].z += __low2float(h1) * we; bm[i].w += __high2float(h1) * we;
            }
            if (msh) {
                const float gs = 1.f / (1.f + expf(-msg[t]));
                const float4 u = *(const float4 *) (msh + (int64_t) t * E + c * 4);
                bm[i].x += u.x * gs; bm[i].y += u.y * gs; bm[i].z += u.z * gs; bm[i].w += u.w * gs;
            }
        }
    }
    for (int s = 0; s < hc; ++s) {
    __syncthreads();
    const float g = 2.f / (1.f + __expf(-inj[s * si0 + t * si1]));
    // 延迟合并（参考 gufo HcCombine 的 prior）：先加上一次（注意力）的输出，再加本次，运算顺序与两步合并相同
    const float gp = xp ? 2.f / (1.f + __expf(-injp[s * si0 + t * si1])) : 0.f;
    const float4 * xr = (const float4 *) (x + t * sx1);
    const float4 * xpr = xp ? (const float4 *) (xp + t * sxp1) : nullptr;
    const float4 * rr = (const float4 *) (res + s * sr1 + t * sr2);
    float4 v[NPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int c = tid + i * 256;
        if (c * 4 < E) {
            float4 a = rr[c];
            const float4 b = bm[i];
            if (xpr) {
                const float4 bp = xpr[c];
                a = make_float4(a.x + bp.x * gp, a.y + bp.y * gp, a.z + bp.z * gp, a.w + bp.w * gp);
                asm volatile("" : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w));   // 保留两步合并的 f32 舍入边界
            }
            v[i] = make_float4(a.x + b.x * g, a.y + b.y * g, a.z + b.z * g, a.w + b.w * g);
            ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = ss;
    __syncthreads();
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += sw[i];
    const float sc = rsqrtf(ss / E + eps);
    const int64_t row = ((int64_t) t * hc + s) * E;
    float4 * orr = (float4 *) (out_r + row), * onn = (float4 *) (out_n ? out_n + row : nullptr);
    const float4 * w4 = (const float4 *) (wn + (int64_t) s * E);
    float4 nv[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int c = tid + i * 256;
        if (c * 4 < E) {
            if (rbf) {   // 实验：残差舍入到 bf16 精度（就近偶数）
                auto rb = [](float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return __uint_as_float(u & 0xffff0000u); };
                v[i] = make_float4(rb(v[i].x), rb(v[i].y), rb(v[i].z), rb(v[i].w));
            }
            if (wr) orr[c] = v[i];
            const float4 w = w4[c];
            nv[i] = make_float4(v[i].x * sc * w.x, v[i].y * sc * w.y, v[i].z * sc * w.z, v[i].w * sc * w.w);
            if (out_n) onn[c] = nv[i];
        }
    }
    if constexpr (QX) {
        // 每 64 个线程（2 个波）管一组 256 个值；E == NPT*1024
        __shared__ float sm[NPT][8];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            float m = fmaxf(fmaxf(fabsf(nv[i].x), fabsf(nv[i].y)), fmaxf(fabsf(nv[i].z), fabsf(nv[i].w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if ((tid & 31) == 0) sm[i][tid >> 5] = m;
        }
        __syncthreads();
        const int K = E * hc, KB = K / 32, G = K / 256;
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int wv = tid >> 5, gl = wv >> 1;
            const float m = fmaxf(sm[i][gl * 2], sm[i][gl * 2 + 1]);
            const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            const int e = (tid + i * 256) * 4, k = s * E + e;
            const uint32_t q = (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].x * id) | (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].y * id) << 8 |
                               (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].z * id) << 16 | (uint32_t) (uint8_t) (int8_t) __float2int_rn(nv[i].w * id) << 24;
            *(uint32_t *) (xq + hon6_i8_off(t, k, KB)) = q;
            if ((tid & 63) == 0) xs[(int64_t) t * G + k / 256] = d;
        }
    }
    }
}

void ggml_cuda_hon6_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * res = dst->src[1], * inj = dst->src[2], * wn = dst->src[3];
    const int E = res->ne[0], hc = res->ne[1], T = res->ne[2];
    GGML_ASSERT(E % 4 == 0 && E <= 256 * 4 * 4 && res->nb[0] == 4 && x->nb[0] == 4 && ggml_is_contiguous(wn));
    const float eps = ggml_get_op_params_f32(dst, 0);
    float * o = (float *) dst->data;
    const int64_t sx1 = (x->ne[1] == T ? x->nb[1] : x->nb[2]) / 4;
    const int64_t half = (int64_t) E * hc * T;
    int8_t * xq = nullptr; float * xs = nullptr;
    const bool qx = (E == 1024 || E == 2048 || E == 4096) && hon6_i8_xq_prepare(ctx.stream(), o + half, T, (int64_t) E * hc, &xq, &xs);
    static const bool rbf = getenv("HON6_RES_BF16SIM") && atoi(getenv("HON6_RES_BF16SIM")) != 0;
    const ggml_tensor * xpt = dst->src[4], * injp = dst->src[5];
    const bool wr = ggml_get_op_params_i32(dst, 2) == 0;
    const float * xpd = xpt ? (const float *) xpt->data : nullptr;
    const float * ipd = injp ? (const float *) injp->data : nullptr;
    const int64_t sxp1 = xpt ? (xpt->ne[1] == T ? xpt->nb[1] : xpt->nb[2]) / 4 : 0;
    if (injp) GGML_ASSERT(injp->nb[0] == inj->nb[0] && injp->nb[1] == inj->nb[1]);
    const hon6_moe_raw_t * mr = x->op == GGML_OP_HON6_MOE_DOWN ? hon6_moe_raw_find(x->data) : nullptr;
    if (mr) GGML_ASSERT(mr->T == T && mr->H == E);
    const __half * myh = mr ? (const __half *) mr->yh : nullptr; const float * mw = mr ? mr->w : nullptr, * msh = mr ? mr->sh : nullptr, * msg = mr ? mr->sg : nullptr;
    if (mr) hon6_moe_raw_clear();
    if (mr && getenv("HON6_MOEFUSE_DBG2")) {
        std::vector<float> xv((size_t) T * E), w8((size_t) T * 8), shv((size_t) T * E), sgv(T); std::vector<__half> y((size_t) T * 8 * E);
        cudaStreamSynchronize(ctx.stream());
        cudaMemcpy(xv.data(), x->data, xv.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), mr->yh, y.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(w8.data(), mr->w, w8.size() * 4, cudaMemcpyDeviceToHost);
        if (mr->sh) { cudaMemcpy(shv.data(), mr->sh, shv.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(sgv.data(), mr->sg, T * 4, cudaMemcpyDeviceToHost); }
        double md = 0; size_t at = 0;
        for (int t = 0; t < T; t += 97) for (int c = 0; c < E; ++c) {
            float b = 0; for (int e = 0; e < 8; ++e) b += __half2float(y[((size_t) t * 8 + e) * E + c]) * w8[t * 8 + e];
            if (mr->sh) b += shv[(size_t) t * E + c] * (1.f / (1.f + expf(-sgv[t])));
            const double d = fabs(b - xv[(size_t) t * E + c]); if (d > md) { md = d; at = (size_t) t * E + c; }
        }
        fprintf(stderr, "moefuse_dbg2 x 行距 sx1=%lld E=%d：重算与加权求和最大差 %.3g（位置 %zu，%g vs %g）\n", (long long) sx1, E, md, at, 0.0, xv[at]);
    }
    auto go = [&](auto npt) {
        if (qx && E == decltype(npt)::value * 1024) {
            const bool nof32 = ggml_get_op_params_i32(dst, 1) != 0;
            if (myh) hon6_hc_post_moe_kernel<decltype(npt)::value, true><<<T, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) res->data,
                (const float *) inj->data, (const float *) wn->data, o, nof32 ? nullptr : o + half, E, hc, sx1, res->nb[1] / 4, res->nb[2] / 4, inj->nb[0] / 4, inj->nb[1] / 4, eps, xq, xs, rbf, xpd, ipd, sxp1, wr, myh, mw, msh, msg);
            else
            hon6_hc_post_norm_kernel<decltype(npt)::value, true><<<T * hc, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) res->data,
                (const float *) inj->data, (const float *) wn->data, o, nof32 ? nullptr : o + half, E, hc, sx1, res->nb[1] / 4, res->nb[2] / 4, inj->nb[0] / 4, inj->nb[1] / 4, eps, xq, xs, rbf, xpd, ipd, sxp1, wr, myh, mw, msh, msg);
            if (nof32) hon6_i8_xq_set_nof32(o + half);
            return;
        }
        if (myh) hon6_hc_post_moe_kernel<decltype(npt)::value><<<T, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) res->data,
            (const float *) inj->data, (const float *) wn->data, o, o + half, E, hc, sx1, res->nb[1] / 4, res->nb[2] / 4, inj->nb[0] / 4, inj->nb[1] / 4, eps, nullptr, nullptr, rbf, xpd, ipd, sxp1, wr, myh, mw, msh, msg);
        else
        hon6_hc_post_norm_kernel<decltype(npt)::value><<<T * hc, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) res->data,
            (const float *) inj->data, (const float *) wn->data, o, o + half, E, hc, sx1, res->nb[1] / 4, res->nb[2] / 4, inj->nb[0] / 4, inj->nb[1] / 4, eps, nullptr, nullptr, rbf, xpd, ipd, sxp1, wr, myh, mw, msh, msg);
    };
    if (E <= 1024) go(std::integral_constant<int, 1>{});
    else if (E <= 2048) go(std::integral_constant<int, 2>{});
    else go(std::integral_constant<int, 4>{});
}

// ---------- hon6：rms_norm(x) * w * sigmoid(z)，一个波一行（D = 128 时每 lane 一个 float4） ----------
template <int D, bool QX = false>
static __global__ void __launch_bounds__(256) hon6_norm_siggate_kernel(const char * __restrict__ x, const float * __restrict__ w, const char * __restrict__ z,
        float * __restrict__ dst, const int n1, const int64_t nrows, const int64_t xb1, const int64_t xb2, const int64_t zb1, const int64_t zb2, const float eps,
        int8_t * __restrict__ xq = nullptr, float * __restrict__ xs = nullptr) {
    constexpr int NV = D / 128;   // 每 lane 的 float4 数
    const int64_t row = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const int lane = threadIdx.x & 31;
    const int64_t i1 = row % n1, i2 = row / n1;
    const float4 * xr = (const float4 *) (x + i1 * xb1 + i2 * xb2);
    const float4 * zr = (const float4 *) (z + i1 * zb1 + i2 * zb2);
    float4 v[NV]; float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) { v[i] = xr[lane + 32 * i]; ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    const float sc = rsqrtf(ss / D + eps);
    float4 * dr = (float4 *) (dst + row * D);
    const float4 * w4 = (const float4 *) w;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const float4 g = zr[lane + 32 * i], ww = w4[lane + 32 * i];
        const float4 o = make_float4(v[i].x * sc * ww.x / (1.f + __expf(-g.x)), v[i].y * sc * ww.y / (1.f + __expf(-g.y)),
                                     v[i].z * sc * ww.z / (1.f + __expf(-g.z)), v[i].w * sc * ww.w / (1.f + __expf(-g.w)));
        dr[lane + 32 * i] = o;
        if constexpr (QX) v[i] = o;
    }
    if constexpr (QX) {
        // 顺带写 int8 副本（256 一组 = 相邻两个头 = 相邻两个波），供下一个矩阵乘直接用
        static_assert(D == 128, "QX 只支持 D=128");
        __shared__ float sm[8];
        float m = fmaxf(fmaxf(fabsf(v[0].x), fabsf(v[0].y)), fmaxf(fabsf(v[0].z), fabsf(v[0].w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        const int wv = threadIdx.x >> 5;
        if (lane == 0) sm[wv] = m;
        __syncthreads();
        m = fmaxf(sm[wv & ~1], sm[wv | 1]);
        const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        const int64_t K = (int64_t) n1 * D, KB = K / 32;
        const int k = (int) i1 * D + lane * 4;
        const uint32_t q = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[0].x * id) | (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[0].y * id) << 8 |
                           (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[0].z * id) << 16 | (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[0].w * id) << 24;
        *(uint32_t *) (xq + hon6_i8_off(i2, k, KB)) = q;
        if (lane == 0 && (wv & 1) == 0) xs[i2 * (K / 256) + k / 256] = d;
    }
}

static __global__ void hon6_nsg_ref(const char * x, const float * w, const char * z, const float * out, int n1, int64_t nrows,
        int64_t xb1, int64_t xb2, int64_t zb1, int64_t zb2, float eps, unsigned * maxd) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) return;
    const int64_t i1 = row % n1, i2 = row / n1;
    const float * xr = (const float *) (x + i1 * xb1 + i2 * xb2); const float * zr = (const float *) (z + i1 * zb1 + i2 * zb2);
    double ss = 0; for (int d = 0; d < 128; ++d) ss += (double) xr[d] * xr[d];
    const double sc = 1.0 / sqrt(ss / 128 + eps);
    float md = 0;
    for (int d = 0; d < 128; ++d) {
        const double r = xr[d] * sc * w[d] / (1.0 + exp(-(double) zr[d]));
        md = fmaxf(md, (float) (fabs(r - out[row * 128 + d]) / (fabs(r) + 1e-3)));
    }
    atomicMax(maxd, __float_as_uint(md));
}

void ggml_cuda_hon6_norm_siggate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * w = dst->src[1], * z = dst->src[2];
    const int64_t nrows = ggml_nrows(x);
    const float eps = ggml_get_op_params_f32(dst, 0);
    GGML_ASSERT(x->ne[0] == 128 && x->ne[3] == 1);
    {
        // 输出是下一个矩阵乘（ssm_out）的输入：顺带写 int8 副本进激活量化缓存
        const int64_t n1 = x->ne[1], T = x->ne[2], K = 128 * n1;
        int8_t * q; float * sc; int slot;
        if (n1 % 2 == 0 && nrows % 8 == 0 && K % 256 == 0 && ggml_is_contiguous(dst) && hon6_i8_aq_reserve(ctx.stream(), T, K, &q, &sc, &slot)) {
            hon6_norm_siggate_kernel<128, true><<<nrows / 8, 256, 0, ctx.stream()>>>((const char *) x->data, (const float *) w->data, (const char *) z->data,
                (float *) dst->data, (int) n1, nrows, x->nb[1], x->nb[2], z->nb[1], z->nb[2], eps, q, sc);
            hon6_i8_aq_commit(slot, dst->data, T, K, K);
            return;
        }
    }
    hon6_norm_siggate_kernel<128><<<(nrows + 7) / 8, 256, 0, ctx.stream()>>>((const char *) x->data, (const float *) w->data, (const char *) z->data,
        (float *) dst->data, (int) x->ne[1], nrows, x->nb[1], x->nb[2], z->nb[1], z->nb[2], eps);
    if (getenv("HON6_NSG_REF")) {
        unsigned * md; cudaMalloc(&md, 4); cudaMemsetAsync(md, 0, 4, ctx.stream());
        hon6_nsg_ref<<<(nrows + 255) / 256, 256, 0, ctx.stream()>>>((const char *) x->data, (const float *) w->data, (const char *) z->data,
            (const float *) dst->data, (int) x->ne[1], nrows, x->nb[1], x->nb[2], z->nb[1], z->nb[2], eps, md);
        unsigned h; cudaMemcpy(&h, md, 4, cudaMemcpyDeviceToHost); cudaFree(md);
        float f; memcpy(&f, &h, 4);
        fprintf(stderr, "nsg 校验：最大相对误差 %.3g  形状 %ld,%ld,%ld 步长 x %zu,%zu z %zu,%zu eps %g\n", f, (long) x->ne[0], (long) x->ne[1], (long) x->ne[2], x->nb[1], x->nb[2], z->nb[1], z->nb[2], eps);
    }
}
