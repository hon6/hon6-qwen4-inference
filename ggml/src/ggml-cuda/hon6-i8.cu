#include <vector>
// hon6：读入阶段稠密矩阵乘的 int8 WMMA GEMM（粗粒度缩放）
// 权重首次使用时从 K 系列量化反量化，再按每行每 256 个 K 一个缩放量化成 int8，存成 WMMA 片段布局；
// 激活每 token 每 256 个 K 一个缩放。主循环里整数累加 256 个 K 才做一次浮点缩放（gufo 是每 32 个一次）。
#include "hon6-moe40.h"
#include "common.cuh"
#include "convert.cuh"
#include "hon6-i8.cuh"
#include <mutex>
#include <unordered_map>

typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));

#ifndef HON6_I8_GS
#define HON6_I8_GS 256
#endif
#ifndef HON6_I8_ATTR
#define HON6_I8_ATTR
#endif
#ifndef HON6_I8_LB
#define HON6_I8_LB 2
#endif
static constexpr int I8_GS = HON6_I8_GS;   // 缩放分组
static constexpr int I8_BM = 128, I8_BN = 128, I8_BK = 4, I8_WM = 4, I8_WN = 2;

// 布局：[行块(16 行)][K 块(32)][32 lane][16B]；lane<16 存第 lane 行的 k0..15，lane>=16 存第 lane-16 行的 k16..31
static __device__ __forceinline__ int64_t i8_off(int64_t r, int64_t k, int64_t KB) {
    const int64_t kb = k >> 5, kk = k & 31;
    return ((((r >> 4) * KB + kb) * 32 + (r & 15) + (kk & 16)) << 4) + (kk & 15);
}

// 每组 GS 个值由 GS/8 个 lane 处理，每 lane 8 个值
static __global__ void __launch_bounds__(256) hon6_i8_quant(const float * __restrict__ x, int64_t sx, int64_t rows, int64_t rows_pad, int64_t K,
        int8_t * __restrict__ q, float * __restrict__ s, int64_t r0, int64_t perm_e = 0, bool rowmajor = false) {
    constexpr int LPG = I8_GS / 8;
    const int64_t G = K / I8_GS;
    const int64_t w = ((int64_t) blockIdx.x * 256 + threadIdx.x) / LPG;
    const int lane = threadIdx.x % LPG;
    if (w >= rows_pad * G) return;
    const int64_t r = w / G, g = w % G;
    float v[8];
    if (r < rows) {
        const float4 a = *(const float4 *) (x + r * sx + g * I8_GS + lane * 8);
        const float4 b = *(const float4 *) (x + r * sx + g * I8_GS + lane * 8 + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int o = LPG / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, LPG));
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) lo |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[i] * id) << (8 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) hi |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[4 + i] * id) << (8 * i);
    int64_t rr = r0 + r;
    if (perm_e > 0) rr = (rr % perm_e) * 4 + rr / perm_e;   // m = ih*E + i0 → m' = i0*4 + ih
    else if (perm_e < 0) {   // gate/up 交错：-perm_e = 2F | up 位（最低位）；每 16 个特征 = 16 行 gate + 16 行 up
        const int64_t F2 = (-perm_e) >> 1, F = F2 / 2, up = (-perm_e) & 1;
        if (r >= rows) return;
        rr = (rr / F) * F2 + ((rr % F) / 16) * 32 + up * 16 + rr % 16;
    }
    *(uint2 *) (q + (rowmajor ? rr * K + g * I8_GS + lane * 8 : i8_off(rr, g * I8_GS + lane * 8, K / 32))) = make_uint2(lo, hi);
    if (lane == 0) s[rr * G + g] = d;
}

// EPI=1：hc_up + hc_pre 融合。权重行已重排为 m' = i0*4 + ih，输出 out[t][i0] = scale * Σ_ih xn[t][ih][i0] * sigmoid(gate)
struct hon6_i8_epi { const float * xn; int64_t xn_t, xn_h; float * out; int64_t out_t; float scale; const int8_t * xq = nullptr; const float * xs = nullptr; int xkb = 0;
    const int32_t * tiles = nullptr; const int32_t * rows = nullptr; int64_t w_es = 0, s_es = 0; half * yh = nullptr; };

template <int BM, int BN, int BK, int WM, int WN, int EPI = 0, bool SW = false>
static __global__ void __launch_bounds__(256) HON6_I8_ATTR hon6_i8_gemm(const v4i * __restrict__ Wt, const float * __restrict__ sw,
        const v4i * __restrict__ Xt, const float * __restrict__ sx, float * __restrict__ Y, int M, int N, int K, hon6_i8_epi ep = {}) {
    constexpr int RT = BM / 16, TT = BN / 16, WRT = RT / WM, WTT = TT / WN;
    constexpr int PA = BK * RT * 32 / 256, PB = BK * TT * 32 / 256;
    constexpr int FL = I8_GS / 32;
    constexpr int LA = BK * RT * 32 * 16, LB = BK * TT * 32 * 16, LO = 8 * 16 * 33 * 4;
    __shared__ __attribute__((aligned(16))) uint8_t lds[(LA + LB) > LO ? (LA + LB) : LO];
    auto sA = reinterpret_cast<v4i (*)[RT][32]>(lds);
    auto sB = reinterpret_cast<v4i (*)[TT][32]>(lds + LA);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wr = wave / WN, wt = wave % WN;
    // EPI=1 或 SW 时行块走 x：同时运行的块读写同一批 token 的相邻列（DRAM 页连续），输出维度大时更快
    int rt0 = (EPI >= 1 || SW ? blockIdx.x : blockIdx.y) * RT, tt0 = (EPI >= 1 || SW ? blockIdx.y : blockIdx.x) * TT;
    if constexpr (EPI == 2 || EPI == 3) {
        // MoE 路由：块表项 = 专家 | (压缩后的 token 块号 << 16)，-1 为空
        const int32_t te = ep.tiles[blockIdx.y];
        if (te < 0) return;
        Wt += (int64_t) (te & 0xFFFF) * ep.w_es;
        sw += (int64_t) (te & 0xFFFF) * ep.s_es;
        tt0 = (te >> 16) * TT;
    }
    const int KB = K / 32, G = K / I8_GS;
    v8i c[WRT][WTT];
    float acc[WRT][WTT][8];
#pragma unroll
    for (int i = 0; i < WRT; ++i)
#pragma unroll
        for (int j = 0; j < WTT; ++j) {
            c[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
        }
    v4i ra[PA], rb[PB];
    // EPI=3：B 按路由聚集 token（压缩行 → 槽 → token = 槽 / U），x 按 token 量化一次
    int gtok = 0, gtokj[WTT], gtokp[PB];
    if constexpr (EPI == 3) {
        (void) gtok;
#pragma unroll
        for (int p = 0; p < PB; ++p) { const int sl = ep.rows[tt0 * 16 + (p * 256 + tid) / 8]; gtokp[p] = sl >= 0 ? sl / ep.xkb : 0; }
#pragma unroll
        for (int j = 0; j < WTT; ++j) { const int sj = ep.rows[(tt0 + wt * WTT + j) * 16 + l16]; gtokj[j] = sj >= 0 ? sj / ep.xkb : 0; }
    }
    auto fetch = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < PA; ++p) {
            const int idx = p * 256 + tid, kk = idx / (RT * 32), r = (idx / 32) % RT, l = idx % 32;
            ra[p] = Wt[((int64_t) (rt0 + r) * KB + kb0 + kk) * 32 + l];
        }
#pragma unroll
        for (int p = 0; p < PB; ++p) {
            const int idx = p * 256 + tid, kk = idx / (TT * 32), r = (idx / 32) % TT, l = idx % 32;
            if constexpr (EPI == 3) rb[p] = Xt[(int64_t) gtokp[p] * (KB * 2) + (kb0 + (tid & 7) / 2) * 2 + (tid & 1)];   // 行优先：token 行 KB*32 字节
            else rb[p] = Xt[((int64_t) (tt0 + r) * KB + kb0 + kk) * 32 + l];
        }
    };
    auto commit = [&] {
#pragma unroll
        for (int p = 0; p < PA; ++p) (&sA[0][0][0])[p * 256 + tid] = ra[p];
#pragma unroll
        for (int p = 0; p < PB; ++p) {
            if constexpr (EPI == 3) {
                const int tl = (p * 256 + tid) / 8, part = tid & 7;
                sB[part / 2][tl / 16][(part & 1) * 16 + (tl & 15)] = rb[p];
            } else (&sB[0][0][0])[p * 256 + tid] = rb[p];
        }
    };
    fetch(0);
    for (int kb0 = 0; kb0 < KB; kb0 += BK) {
        commit();
        __syncthreads();
        if (kb0 + BK < KB) fetch(kb0 + BK);
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            v4i a0[WRT], a1[WRT];
#pragma unroll
            for (int i = 0; i < WRT; ++i) { a0[i] = sA[kb][wr * WRT + i][l16]; a1[i] = sA[kb][wr * WRT + i][16 + l16]; }
#pragma unroll
            for (int j = 0; j < WTT; ++j) {
                const v4i b0 = sB[kb][wt * WTT + j][l16], b1 = sB[kb][wt * WTT + j][16 + l16];
#pragma unroll
                for (int i = 0; i < WRT; ++i) {
                    c[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[i], true, b0, c[i][j], false);
                    c[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[i], true, b1, c[i][j], false);
                }
            }
            if ((kb0 + kb + 1) % FL == 0) {
                const int g = (kb0 + kb + 1) / FL - 1;
#pragma unroll
                for (int j = 0; j < WTT; ++j) {
                    const float xs = sx[(int64_t) (EPI == 3 ? gtokj[j] : (tt0 + wt * WTT + j) * 16 + l16) * G + g];
#pragma unroll
                    for (int i = 0; i < WRT; ++i)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float ws = sw[(int64_t) ((rt0 + wr * WRT + i) * 16 + 2 * e + hi) * G + g];
                            acc[i][j][e] += (float) c[i][j][e] * (ws * xs);
                            c[i][j][e] = 0;
                        }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (EPI == 1) {
        // 每轮处理每个 wt 的第 jj 个 token 块（共 WN*16 个 token），xn 和输出都经 LDS，整行 128B 读写
        static_assert(BM == 128 && WM * WRT * 4 == 32, "EPI1 需要块内 32 个 i0");
        constexpr int TK = WN * 16, XP = 36;
        float * sxn = (float *) lds;                 // [TK][4][XP]
        float * sou = sxn + TK * 4 * XP;             // [TK][33]
        static_assert((TK * 4 * XP + TK * 33) * 4 <= (int) sizeof(lds), "lds");
        const int i0b = rt0 * 4;                     // 块内第一个 i0
#pragma unroll
        for (int jj = 0; jj < WTT; ++jj) {
            __syncthreads();
            if (ep.xq) {
                // int8 副本：每个 (token, 流) 的 32 个值 = 一个 K 块的两段 16B
                for (int idx = tid; idx < TK * 4 * 2; idx += 256) {
                    const int tl = idx / 8, ih = (idx / 2) % 4, hf = idx % 2;
                    const int t = (tt0 + (tl / 16) * WTT + jj) * 16 + (tl % 16);
                    const int k = ih * (int) ep.xn_h + i0b + hf * 16;
                    const int4 qv = *(const int4 *) (ep.xq + i8_off(t, k, ep.xkb));
                    const float d = ep.xs[(int64_t) t * (ep.xkb / 8) + k / I8_GS];
                    const int qq[4] = {qv.x, qv.y, qv.z, qv.w};
                    float * dstp = sxn + (tl * 4 + ih) * XP + hf * 16;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        *(float4 *) (dstp + u * 4) = make_float4(d * (float) (int8_t) (qq[u]), d * (float) (int8_t) (qq[u] >> 8), d * (float) (int8_t) (qq[u] >> 16), d * (float) (int8_t) (qq[u] >> 24));
                }
            } else {
            for (int idx = tid; idx < TK * 4 * 8; idx += 256) {
                const int tl = idx / 32, ih = (idx / 8) % 4, f4 = idx % 8;
                const int t = (tt0 + (tl / 16) * WTT + jj) * 16 + (tl % 16);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < N) v = *(const float4 *) (ep.xn + (int64_t) t * ep.xn_t + (int64_t) ih * ep.xn_h + i0b + f4 * 4);
                *(float4 *) (sxn + (tl * 4 + ih) * XP + f4 * 4) = v;
            }
            }
            __syncthreads();
            const int tl = wt * 16 + l16;
#pragma unroll
            for (int i = 0; i < WRT; ++i) {
                const int il = (wr * WRT + i) * 4;
                const float4 xa = *(const float4 *) (sxn + (tl * 4 + hi) * XP + il);
                const float4 xb = *(const float4 *) (sxn + (tl * 4 + 2 + hi) * XP + il);
                const float xav[4] = {xa.x, xa.y, xa.z, xa.w}, xbv[4] = {xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float p = xav[q] / (1.f + __expf(-acc[i][jj][2 * q])) + xbv[q] / (1.f + __expf(-acc[i][jj][2 * q + 1]));
                    p += __shfl_xor(p, 16, 32);
                    if (hi == 0) sou[tl * 33 + il + q] = ep.scale * p;
                }
            }
            __syncthreads();
            {
                const int tl2 = tid / 8, f4 = tid % 8;
                if (tl2 < TK) {
                    const int t = (tt0 + (tl2 / 16) * WTT + jj) * 16 + (tl2 % 16);
                    if (t < N) *(float4 *) (ep.out + (int64_t) t * ep.out_t + i0b + f4 * 4) =
                        make_float4(sou[tl2 * 33 + f4 * 4], sou[tl2 * 33 + f4 * 4 + 1], sou[tl2 * 33 + f4 * 4 + 2], sou[tl2 * 33 + f4 * 4 + 3]);
                }
            }
        }
        return;
    }
    __syncthreads();   // EPI=2 的 tile 判断可能让块提前返回，这里所有块都已走完主循环
    // 经 LDS 转置：每波每次 2 个行块 × 1 个 token 块，每个 token 写连续 32 行
    float * so = (float *) lds + wave * 16 * 33;
#pragma unroll
    for (int j = 0; j < WTT; ++j)
#pragma unroll
        for (int i = 0; i < WRT; i += 2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { so[l16 * 33 + 2 * e + hi] = acc[i][j][e]; so[l16 * 33 + 16 + 2 * e + hi] = acc[i + 1][j][e]; }
            __builtin_amdgcn_s_waitcnt(0);
            const int r = (rt0 + wr * WRT + i) * 16 + lane;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int t = (tt0 + wt * WTT + j) * 16 + q;
                if constexpr (EPI == 3) {
                    // 行块 i = gate，i+1 = up（同一组 16 个特征）
                    const int slot = ep.rows[t];
                    if (slot >= 0 && lane < 16) {
                        const float gv = so[q * 33 + lane], uv = so[q * 33 + 16 + lane];
                        const int f = ((rt0 + wr * WRT + i) / 2) * 16 + lane;
                        Y[(int64_t) slot * (M / 2) + f] = gv / (1.f + expf(-gv)) * uv;
                    }
                } else if constexpr (EPI == 2) {
                    const int slot = ep.rows[t];
                    if (slot >= 0 && r < M) {
                        if (ep.yh) ep.yh[(int64_t) slot * M + r] = __float2half(so[q * 33 + lane]);
                        else Y[(int64_t) slot * M + r] = so[q * 33 + lane];
                    }
                } else {
                    if (t < N && r < M) Y[(int64_t) t * M + r] = so[q * 33 + lane];
                }
            }
            __builtin_amdgcn_s_waitcnt(0);
        }
}

struct hon6_i8_w { int8_t * q; float * s; int64_t m_pad; };
static std::unordered_map<const void *, hon6_i8_w> g_i8w;
static std::mutex g_i8m;
static size_t g_i8_bytes = 0;

static bool hon6_i8_get_w(const ggml_tensor * src0, hon6_i8_w & out, cudaStream_t st, int64_t perm_e = 0) {
    std::lock_guard<std::mutex> lk(g_i8m);
    const void * key = (const char *) src0->data + (perm_e ? 1 : 0);
    auto it = g_i8w.find(key);
    if (it != g_i8w.end()) { out = it->second; return true; }
    hipStreamCaptureStatus cs;
    if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], Mp = (M + I8_BM - 1) / I8_BM * I8_BM;
    const bool is_f32 = src0->type == GGML_TYPE_F32;
    to_fp32_cuda_t to_f32 = is_f32 ? nullptr : ggml_get_to_fp32_cuda(src0->type);
    if (!is_f32 && !to_f32) return false;
    hon6_i8_w w;
    const size_t qb = (size_t) Mp * K, sb = (size_t) Mp * (K / I8_GS) * sizeof(float);
    if (cudaMalloc(&w.q, qb) != cudaSuccess) return false;
    if (cudaMalloc(&w.s, sb) != cudaSuccess) { cudaFree(w.q); return false; }
    w.m_pad = Mp;
    const int64_t CH = 1024;   // 每次反量化 1024 行，临时 f32
    float * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, (size_t) CH * K * sizeof(float)));
    for (int64_t r0 = 0; r0 < Mp; r0 += CH) {
        const int64_t nr = std::min<int64_t>(CH, M - r0), nrp = std::min<int64_t>(CH, Mp - r0);
        if (nr > 0) {
            if (is_f32) CUDA_CHECK(cudaMemcpyAsync(tmp, (const char *) src0->data + r0 * src0->nb[1], nr * K * sizeof(float), cudaMemcpyDeviceToDevice, st));
            else to_f32((const char *) src0->data + r0 * src0->nb[1], tmp, nr * K, st);
        }
        const int64_t waves = nrp * (K / I8_GS);
        hon6_i8_quant<<<(waves * (I8_GS / 8) + 255) / 256, 256, 0, st>>>(tmp, K, std::max<int64_t>(nr, 0), nrp, K, w.q, w.s, r0, perm_e);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(tmp));
    g_i8_bytes += qb + sb;
    if (getenv("HON6_I8_DBG")) fprintf(stderr, "hon6_i8: %s %lldx%lld %s转 int8，累计 %.1f MiB\n", src0->name, (long long) M, (long long) K, perm_e ? "重排 " : "", g_i8_bytes / 1048576.0);
    g_i8w[key] = w;
    out = w;
    return true;
}


// ---- xn 的 int8 副本登记：hc_post_norm 顺带写出，后面的 hc_down 矩阵乘和 hc_up+hc_pre 融合直接用 ----
struct hon6_xq_reg { const void * key = nullptr; int8_t * q = nullptr; float * s = nullptr; int64_t N = 0, K = 0; size_t cap_q = 0, cap_s = 0; bool nof32 = false; };
static hon6_xq_reg g_xq;

bool hon6_i8_xq_prepare(cudaStream_t st, const void * key, int64_t N, int64_t K, int8_t ** q, float ** sc) {
    static const bool en = (!getenv("HON6_I8") || atoi(getenv("HON6_I8")) != 0) && (!getenv("HON6_I8_XQ") || atoi(getenv("HON6_I8_XQ")) != 0);
    static const int minn = getenv("HON6_I8_MIN") ? atoi(getenv("HON6_I8_MIN")) : 128;
    g_xq.key = nullptr;
    if (!en || N < minn || K % I8_GS != 0) return false;
    const int64_t Np = (N + I8_BN - 1) / I8_BN * I8_BN;
    const size_t nq = (size_t) Np * K, ns = (size_t) Np * (K / I8_GS) * sizeof(float);
    if (nq > g_xq.cap_q || ns > g_xq.cap_s) {
        // 扩容只在非捕获时做；旧缓冲区不释放（已捕获的图可能还引用它）
        hipStreamCaptureStatus cs;
        if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) return false;
        CUDA_CHECK(cudaMalloc(&g_xq.q, nq)); CUDA_CHECK(cudaMalloc(&g_xq.s, ns));
        g_xq.cap_q = nq; g_xq.cap_s = ns;
    }
    if (N != Np) { CUDA_CHECK(cudaMemsetAsync(g_xq.q, 0, nq, st)); CUDA_CHECK(cudaMemsetAsync(g_xq.s, 0, ns, st)); }
    g_xq.key = key; g_xq.N = N; g_xq.K = K; g_xq.nof32 = false;
    *q = g_xq.q; *sc = g_xq.s;
    return true;
}

void hon6_i8_xq_set_nof32(const void * key) { if (g_xq.key == key) g_xq.nof32 = true; }
bool hon6_i8_xq_is_nof32(const void * key) { return g_xq.nof32 && g_xq.key == key; }
// 有节点写进 xn 所在内存 → xn 已死（分配器复用），清掉标志，避免还原内核覆盖新数据
void hon6_i8_xq_note_write(const void * p, size_t n) {
    if (!g_xq.nof32) return;
    const char * a = (const char *) g_xq.key, * b = a + g_xq.N * g_xq.K * 4;
    if ((const char *) p < b && (const char *) p + n > a) g_xq.nof32 = false;
}

static __global__ void hon6_i8_dequant_rows(const int8_t * __restrict__ q, const float * __restrict__ s, float * __restrict__ y, int64_t N, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * K) return;
    const int64_t r = i / K, k = i % K;
    y[i] = (float) q[i8_off(r, k, K / 32)] * s[r * (K / I8_GS) + k / I8_GS];
}

// f32 xn 没写时，任何要读 f32 的退路先调这个
void hon6_i8_xq_materialize(const void * key, cudaStream_t st) {
    if (g_xq.key != key || !g_xq.nof32) return;
    const int64_t n = g_xq.N * g_xq.K;
    hon6_i8_dequant_rows<<<(n + 255) / 256, 256, 0, st>>>(g_xq.q, g_xq.s, (float *) key, g_xq.N, g_xq.K);
    g_xq.nof32 = false;
    if (getenv("HON6_I8_DBG")) fprintf(stderr, "hon6_i8: xn 退路还原 f32\n");
}

// ---- 激活量化缓存（两槽）：同一输入被多个矩阵乘消费时只量化一次（HON6_I8_AQ=0 关）----
struct hon6_aq_slot { const void * key = nullptr; int64_t N = 0, K = 0, sx = 0, bytes = 0; int8_t * q = nullptr; float * s = nullptr; size_t cq = 0, cs = 0; int64_t used = 0; };
static hon6_aq_slot g_aq[2];
static int64_t g_aq_tick = 0;
static bool hon6_aq_enabled() { static const int en = getenv("HON6_I8_AQ") ? atoi(getenv("HON6_I8_AQ")) : 1; return en != 0 && (!getenv("HON6_I8") || atoi(getenv("HON6_I8")) != 0); }
// 生产者直接写 int8 副本：先预留一个槽（不登记），内核写完后 commit 登记
bool hon6_i8_aq_reserve(cudaStream_t st, int64_t N, int64_t K, int8_t ** q, float ** sc, int * slot) {
    if (!hon6_aq_enabled() || K % I8_GS != 0 || N < 128) return false;
    const int64_t Np = (N + I8_BN - 1) / I8_BN * I8_BN;
    const int si = g_aq[0].used <= g_aq[1].used ? 0 : 1;
    hon6_aq_slot & e = g_aq[si];
    const size_t nq = (size_t) Np * K, ns = (size_t) Np * (K / I8_GS) * sizeof(float);
    if (nq > e.cq || ns > e.cs) {
        hipStreamCaptureStatus cs;
        if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) return false;
        CUDA_CHECK(cudaMalloc(&e.q, nq)); CUDA_CHECK(cudaMalloc(&e.s, ns));
        e.cq = nq; e.cs = ns;
    }
    if (N != Np) { CUDA_CHECK(cudaMemsetAsync(e.q, 0, nq, st)); CUDA_CHECK(cudaMemsetAsync(e.s, 0, ns, st)); }
    e.key = nullptr; e.used = ++g_aq_tick;
    *q = e.q; *sc = e.s; *slot = si;
    return true;
}
void hon6_i8_aq_commit(int slot, const void * key, int64_t N, int64_t K, int64_t sx) {
    hon6_aq_slot & e = g_aq[slot];
    e.key = key; e.N = N; e.K = K; e.sx = sx; e.bytes = (int64_t) ((N - 1) * sx + K) * (int64_t) sizeof(float);
}
void hon6_i8_aq_reset() { for (auto & e : g_aq) e.key = nullptr; }
void hon6_i8_aq_note_write(const void * p, size_t n) {
    for (auto & e : g_aq) {
        if (!e.key) continue;
        const char * a = (const char *) e.key, * b = a + e.bytes;
        if ((const char *) p < b && (const char *) p + n > a) e.key = nullptr;
    }
}
static bool hon6_xq_find(const void * key, int64_t N, int64_t K, int8_t ** q, float ** sc) {
    if (g_xq.key == nullptr || g_xq.key != key || g_xq.N != N || g_xq.K != K) return false;
    *q = g_xq.q; *sc = g_xq.s;
    return true;
}

static bool hon6_i8_mul_mat_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// ---- 行数刚超过 128 的倍数（如超连接降维 260 = 256 + 4 行注入）：主体 GEMM 只算整块，尾部几行单独算 ----
// 尾行权重反量化成 f32 缓存（几行 × K），激活用已有的 int8 片段副本
static std::unordered_map<const void *, float *> g_i8_tail;
static __global__ void __launch_bounds__(256) hon6_i8_tail(const float * __restrict__ wt, int R, const int8_t * __restrict__ xq, const float * __restrict__ xs,
        float * __restrict__ dst, int M, int m0, int K) {
    const int t = blockIdx.x, tid = threadIdx.x, KB = K / 32, G = K / I8_GS;
    __shared__ float red[16][8];
    float acc[16];
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int g = 0; g < G; ++g) {
        const float sc = xs[(int64_t) t * G + g];
        // 每线程管一个元素（I8_GS == 256 == blockDim）
        const int k = g * I8_GS + tid;
        const float xv = (float) xq[hon6_i8_off(t, k, KB)] * sc;
        for (int r = 0; r < R; ++r) acc[r] += wt[(int64_t) r * K + k] * xv;
    }
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if ((tid & 31) == 0) red[r][tid >> 5] = v;
    }
    __syncthreads();
    if (tid < R) { float v = 0.f; for (int i = 0; i < 8; ++i) v += red[tid][i]; dst[(int64_t) t * M + m0 + tid] = v; }
}

bool hon6_i8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (hon6_i8_mul_mat_impl(ctx, src0, src1, dst)) return true;
    hon6_i8_xq_materialize(src1->data, ctx.stream());
    return false;
}
static bool hon6_i8_mul_mat_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int en = getenv("HON6_I8") ? atoi(getenv("HON6_I8")) : 1;
    static const int minn = getenv("HON6_I8_MIN") ? atoi(getenv("HON6_I8_MIN")) : 128;
    if (!en) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    static const int f16w = getenv("HON6_I8_F16") ? atoi(getenv("HON6_I8_F16")) : 1;   // 实验：f16/bf16 权重（如路由）也转 int8
    // 非量化权重（f32/f16/bf16，如 MoE 路由）只在确实是模型权重缓冲区时转（转换结果按地址缓存，图里的临时张量地址会复用）
    const bool fok = f16w && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                     src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && src0->view_src == nullptr && src0->ne[1] >= 128;
    if (getenv("HON6_I8_QDBG") && fok) fprintf(stderr, "hon6_i8 非量化权重: %s %s M=%lld\n", src0->name, ggml_type_name(src0->type), (long long) src0->ne[1]);
    if (!(ggml_is_quantized(src0->type) || fok) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (N < minn || K % I8_GS != 0 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 || !ggml_is_contiguous(dst)) return false;
    if (M > (1 << 20) || N > 65535 * I8_BN) return false;
    if (M >= 100000 && en != 2) return false;   // 词表输出层默认不转（读入只算最后一个 token）
    cudaStream_t st = ctx.stream();
    hon6_i8_w w;
    if (!hon6_i8_get_w(src0, w, st)) return false;
    const int64_t Np = (N + I8_BN - 1) / I8_BN * I8_BN, G = K / I8_GS;
    int8_t * xqp; float * xsp;
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool());
    ggml_cuda_pool_alloc<float>  xs(ctx.pool());
    static const int aq_en = getenv("HON6_I8_AQ") ? atoi(getenv("HON6_I8_AQ")) : 1;
    const int64_t sx1 = src1->nb[1] / sizeof(float);
    hon6_aq_slot * aq = nullptr;
    bool aq_hit = false;
    if (aq_en && !(src1->nb[1] == (size_t) K * sizeof(float) && hon6_xq_find(src1->data, N, K, &xqp, &xsp))) {
        for (auto & e : g_aq) if (e.key == src1->data && e.N == N && e.K == K && e.sx == sx1) { aq = &e; aq_hit = true; break; }
        if (!aq) {
            aq = g_aq[0].used <= g_aq[1].used ? &g_aq[0] : &g_aq[1];
            const size_t nq = (size_t) Np * K, ns = (size_t) Np * G * sizeof(float);
            if (nq > aq->cq || ns > aq->cs) {
                hipStreamCaptureStatus cs;
                if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) aq = nullptr;   // 捕获中不能扩容，走临时缓冲
                else {   // 旧缓冲区不释放（已捕获的图可能还引用它）
                    CUDA_CHECK(cudaMalloc(&aq->q, nq)); CUDA_CHECK(cudaMalloc(&aq->s, ns));
                    aq->cq = nq; aq->cs = ns;
                }
            }
        }
        if (aq) { xqp = aq->q; xsp = aq->s; aq->used = ++g_aq_tick; }
    }
    if (aq_hit) {
        // 命中：直接用缓存的 int8 副本
    } else if (aq) {
        aq->key = nullptr;
        if (getenv("HON6_I8_QDBG")) fprintf(stderr, "hon6_i8 量化: %s ← %s(%s) K=%lld N=%lld\n", src0->name, src1->name, ggml_op_desc(src1), (long long) K, (long long) N);
        const int64_t waves = Np * G;
        hon6_i8_quant<<<(waves * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const float *) src1->data, sx1, N, Np, K, xqp, xsp, 0);
        aq->key = src1->data; aq->N = N; aq->K = K; aq->sx = sx1; aq->bytes = (int64_t) (src1->nb[1] * (N - 1) + K * sizeof(float));
    } else if (!(src1->nb[1] == (size_t) K * sizeof(float) && hon6_xq_find(src1->data, N, K, &xqp, &xsp))) {
        xqp = xq.alloc((size_t) Np * K); xsp = xs.alloc((size_t) Np * G);
        if (getenv("HON6_I8_QDBG")) fprintf(stderr, "hon6_i8 量化: %s ← %s(%s) K=%lld N=%lld\n", src0->name, src1->name, ggml_op_desc(src1), (long long) K, (long long) N);
        const int64_t waves = Np * G;
        hon6_i8_quant<<<(waves * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const float *) src1->data, src1->nb[1] / sizeof(float), N, Np, K, xqp, xsp, 0);
    }
    static const int swm = getenv("HON6_I8_SWM") ? atoi(getenv("HON6_I8_SWM")) : 0;   // 12-07：全部按行块优先排网格，大批读入不掉速（32K ub8192 3113→3247）
    // 尾行拆分：M = 整块 + 不超过 16 行（HON6_I8_TAIL=0 关）
    static const bool tail_on = getenv("HON6_I8_TAIL") && atoi(getenv("HON6_I8_TAIL")) != 0;   // 默认关：尾行内核太慢，整体 -3.5%
    const int tail = (int) (M % I8_BM);
    float * wtail = nullptr;
    if (tail_on && M > I8_BM && tail > 0 && tail <= 16 && I8_GS == 256 && M < swm && ggml_is_quantized(src0->type)) {
        auto it = g_i8_tail.find(src0->data);
        if (it != g_i8_tail.end()) wtail = it->second;
        else {
            hipStreamCaptureStatus cs;
            to_fp32_cuda_t cv = ggml_get_to_fp32_cuda(src0->type);
            if (cv && hipStreamIsCapturing(st, &cs) == hipSuccess && cs == hipStreamCaptureStatusNone) {
                CUDA_CHECK(cudaMalloc(&wtail, (size_t) tail * K * sizeof(float)));
                cv((const char *) src0->data + (M - tail) * src0->nb[1], wtail, (int64_t) tail * K, st);
                g_i8_tail[src0->data] = wtail;
            }
        }
    }
    if (wtail) {
        const dim3 grid((unsigned) (Np / I8_BN), (unsigned) ((M - tail) / I8_BM));
        hon6_i8_gemm<I8_BM, I8_BN, I8_BK, I8_WM, I8_WN><<<grid, 256, 0, st>>>((const v4i *) w.q, w.s, (const v4i *) xqp, xsp,
            (float *) dst->data, (int) M, (int) N, (int) K);
        hon6_i8_tail<<<(unsigned) N, 256, 0, st>>>(wtail, tail, xqp, xsp, (float *) dst->data, (int) M, (int) (M - tail), (int) K);
        return true;
    }
    if (M >= swm) {
        const dim3 grid((unsigned) (w.m_pad / I8_BM), (unsigned) (Np / I8_BN));
        hon6_i8_gemm<I8_BM, I8_BN, I8_BK, I8_WM, I8_WN, 0, true><<<grid, 256, 0, st>>>((const v4i *) w.q, w.s, (const v4i *) xqp, xsp,
            (float *) dst->data, (int) M, (int) N, (int) K);
    } else {
        const dim3 grid((unsigned) (Np / I8_BN), (unsigned) (w.m_pad / I8_BM));
        hon6_i8_gemm<I8_BM, I8_BN, I8_BK, I8_WM, I8_WN><<<grid, 256, 0, st>>>((const v4i *) w.q, w.s, (const v4i *) xqp, xsp,
            (float *) dst->data, (int) M, (int) N, (int) K);
    }
    return true;
}

static bool hon6_i8_hc_up_pre_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, float scale);
bool hon6_i8_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, float scale) {
    if (hon6_i8_hc_up_pre_impl(ctx, w_up, lo, xn, dst, scale)) return true;
    hon6_i8_xq_materialize(xn->data, ctx.stream());
    return false;
}
static bool hon6_i8_hc_up_pre_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, float scale) {
    static const int en = getenv("HON6_I8_HCPRE") ? atoi(getenv("HON6_I8_HCPRE")) : 1;
    static const int minn = getenv("HON6_I8_MIN") ? atoi(getenv("HON6_I8_MIN")) : 128;
    static const bool i8 = !getenv("HON6_I8") || atoi(getenv("HON6_I8")) != 0;
    if (!en || !i8) return false;
    const int64_t K = w_up->ne[0], M = w_up->ne[1], N = lo->ne[1], E = xn->ne[0];
    if (!ggml_is_quantized(w_up->type) || lo->type != GGML_TYPE_F32 || xn->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (N < minn || K % I8_GS != 0 || xn->ne[1] != 4 || M != 4 * E || M % I8_BM != 0 || E % 4 != 0 || xn->ne[2] != N || dst->ne[0] != E || dst->ne[1] != N) return false;
    if (!ggml_is_contiguous(w_up) || lo->nb[0] != 4 || lo->nb[1] % 16 != 0 || lo->ne[2] != 1 || lo->ne[3] != 1) return false;
    if (xn->nb[0] != 4 || xn->nb[1] % 16 != 0 || xn->nb[2] % 16 != 0 || dst->nb[0] != 4 || dst->nb[1] % 16 != 0) return false;
    cudaStream_t st = ctx.stream();
    hon6_i8_w w;
    if (!hon6_i8_get_w(w_up, w, st, E)) return false;
    const int64_t Np = (N + I8_BN - 1) / I8_BN * I8_BN, G = K / I8_GS;
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), (size_t) Np * K);
    ggml_cuda_pool_alloc<float>  xs(ctx.pool(), (size_t) Np * G);
    hon6_i8_quant<<<(Np * G * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const float *) lo->data, lo->nb[1] / sizeof(float), N, Np, K, xq.get(), xs.get(), 0);
    hon6_i8_epi ep { (const float *) xn->data, (int64_t) (xn->nb[2] / 4), (int64_t) (xn->nb[1] / 4), (float *) dst->data, (int64_t) (dst->nb[1] / 4), scale };
    {
        int8_t * q; float * sc;
        static const bool use_xq = !getenv("HON6_I8_XQE") || atoi(getenv("HON6_I8_XQE")) != 0;
        if (use_xq && xn->nb[1] == (size_t) E * 4 && xn->nb[2] == (size_t) 4 * E * 4 && hon6_xq_find(xn->data, N, 4 * E, &q, &sc)) {
            ep.xq = q; ep.xs = sc; ep.xkb = (int) (4 * E / 32);
        } else {
            hon6_i8_xq_materialize(xn->data, st);
        }
    }
    const dim3 grid((unsigned) (w.m_pad / I8_BM), (unsigned) (Np / I8_BN));
    hon6_i8_gemm<I8_BM, I8_BN, I8_BK, I8_WM, I8_WN, 1><<<grid, 256, 0, st>>>((const v4i *) w.q, w.s, (const v4i *) xq.get(), xs.get(),
        nullptr, (int) M, (int) N, (int) K, ep);
    return true;
}

// ---------------- MoE down：专家权重转 int8，按专家压缩 token 后走 int8 GEMM ----------------
#ifndef HON6_MI_BN
#define HON6_MI_BN 32
#endif
static constexpr int MI_BN = HON6_MI_BN;
static __global__ void mi_count(const int32_t * __restrict__ ids, int64_t si, int U, int T, uint32_t * __restrict__ counts, int32_t * __restrict__ idc) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= T * U) return;
    const int e = ids[(s / U) * si + s % U];
    idc[s] = e;
    atomicAdd(counts + e, 1u);
}
static __global__ void mi_bounds(const uint32_t * __restrict__ counts, int32_t * __restrict__ bounds, int32_t * __restrict__ cursors,
                                 int32_t * __restrict__ tiles, int E, int cap) {
    __shared__ int base[1025];
    if (threadIdx.x == 0) {
        int o = 0;
        for (int e = 0; e < E; ++e) { base[e] = o; o += (counts[e] + MI_BN - 1) / MI_BN; }
        base[E] = o;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        bounds[e] = base[e] * MI_BN; cursors[e] = 0;
        for (int j = base[e]; j < base[e + 1]; ++j) tiles[j] = e | (j << 16);
    }
    for (int i = base[E] + threadIdx.x; i < cap; i += blockDim.x) tiles[i] = -1;
}
static __global__ void mi_scatter(const int32_t * __restrict__ idc, const int32_t * __restrict__ bounds, int32_t * __restrict__ cursors,
                                  int32_t * __restrict__ rows, int n) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const int e = idc[s];
    rows[bounds[e] + atomicAdd(cursors + e, 1)] = s;
}
// 按压缩行聚集激活并量化（每组 GS 个值 GS/8 个 lane）；rows[r] < 0 的行写 0
template <typename TX = float>
static __global__ void __launch_bounds__(256) mi_quant(const TX * __restrict__ x, const int32_t * __restrict__ rows, int64_t nrows, int64_t K,
        int8_t * __restrict__ q, float * __restrict__ s) {
    constexpr int LPG = I8_GS / 8;
    const int64_t G = K / I8_GS;
    const int64_t w = ((int64_t) blockIdx.x * 256 + threadIdx.x) / LPG;
    const int lane = threadIdx.x % LPG;
    if (w >= nrows * G) return;
    const int64_t r = w / G, g = w % G;
    const int src = rows[r];
    float v[8];
    if (src >= 0) {
        if constexpr (std::is_same_v<TX, half>) {
            const uint4 r = *(const uint4 *) (x + (int64_t) src * K + g * I8_GS + lane * 8);
            const half2 h0 = *(const half2 *) &r.x, h1 = *(const half2 *) &r.y, h2 = *(const half2 *) &r.z, h3 = *(const half2 *) &r.w;
            v[0] = __low2float(h0); v[1] = __high2float(h0); v[2] = __low2float(h1); v[3] = __high2float(h1);
            v[4] = __low2float(h2); v[5] = __high2float(h2); v[6] = __low2float(h3); v[7] = __high2float(h3);
        } else {
            const float4 a = *(const float4 *) (x + (int64_t) src * K + g * I8_GS + lane * 8);
            const float4 b = *(const float4 *) (x + (int64_t) src * K + g * I8_GS + lane * 8 + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int o = LPG / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, LPG));
    const float d = m / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) lo |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[i] * id) << (8 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) hi |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[4 + i] * id) << (8 * i);
    *(uint2 *) (q + i8_off(r, g * I8_GS + lane * 8, K / 32)) = make_uint2(lo, hi);
    if (lane == 0) s[r * G + g] = d;
}

// 加权求和：每块一个 token，读 U 个 f16 专家输出
template <int NE>
static __global__ void __launch_bounds__(256) hon6_moe_wsum_h(const half * __restrict__ ex, const float * __restrict__ w, float * __restrict__ dst, const int H,
        const float * __restrict__ sh = nullptr, const float * __restrict__ sg = nullptr) {
    const int64_t t = blockIdx.x;
    float wv[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) wv[e] = w[t * NE + e];
    for (int c = threadIdx.x * 4; c < H; c += 1024) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const uint2 raw = *(const uint2 *) (ex + (t * NE + e) * H + c);
            const half2 a = *(const half2 *) &raw.x, b = *(const half2 *) &raw.y;
            s.x += __low2float(a) * wv[e]; s.y += __high2float(a) * wv[e]; s.z += __low2float(b) * wv[e]; s.w += __high2float(b) * wv[e];
        }
        if (sh) {
            const float g = 1.f / (1.f + expf(-sg[t]));
            const float4 v = *(const float4 *) (sh + t * H + c);
            s.x += v.x * g; s.y += v.y * g; s.z += v.z * g; s.w += v.w * g;
        }
        *(float4 *) (dst + t * H + c) = s;
    }
}

// MOE_GU→MOE_DOWN 的 f16 中间结果：两边用同一个门槛判断（T ≥ HON6_I8_MOEMIN）
static int64_t hon6_moe_min_t() { static const int m = getenv("HON6_I8_MOEMIN") ? atoi(getenv("HON6_I8_MOEMIN")) : 512; return m; }
bool hon6_moe_out_h16(const ggml_tensor * gu) { return ggml_get_op_params_i32(gu, 0) == 1 && gu->src[1]->ne[1] >= hon6_moe_min_t(); }
bool hon6_moe_in_h16(const ggml_tensor * down) { return ggml_get_op_params_i32(down, 2) == 1 && down->src[1]->ne[1] >= hon6_moe_min_t(); }
static __global__ void hon6_h2f(const half * __restrict__ a, float * __restrict__ d, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __half2float(a[i]);
}
void hon6_moe_h16_to_f32(ggml_backend_cuda_context & ctx, const void * src, float * dst, int64_t n) {
    hon6_h2f<<<(n + 255) / 256, 256, 0, ctx.stream()>>>((const half *) src, dst, n);
}

bool hon6_i8_moe_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int en = getenv("HON6_I8_MOE") ? atoi(getenv("HON6_I8_MOE")) : 1;
    static const bool i8 = !getenv("HON6_I8") || atoi(getenv("HON6_I8")) != 0;
    static const int minn = getenv("HON6_I8_MOEMIN") ? atoi(getenv("HON6_I8_MOEMIN")) : 512;
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1], * w = dst->src[2];
    const int64_t T = ids->ne[1], U = ids->ne[0], E = w->ne[2], H = w->ne[1], F = w->ne[0];
    if (!en || !i8 || T < minn || F % I8_GS != 0 || H % I8_BM != 0 || E > 1024 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x)) return false;
    cudaStream_t st = ctx.stream();
    // 专家权重当作 E*H 行的大矩阵转换（每个专家 H 行连续）
    ggml_tensor wv = *w;
    wv.ne[1] = H * E; wv.ne[2] = 1; wv.nb[2] = wv.nb[3] = wv.nb[1] * H * E;
    hon6_i8_w wq;
    if (!hon6_i8_get_w(&wv, wq, st)) return false;
    const int n = (int) (T * U);
    const int64_t cap_tiles = (n + MI_BN - 1) / MI_BN + E, cap_rows = cap_tiles * MI_BN, G = F / I8_GS;
    ggml_cuda_pool_alloc<uint32_t> counts(ctx.pool(), E);
    ggml_cuda_pool_alloc<int32_t> idc(ctx.pool(), n), bounds(ctx.pool(), E), cursors(ctx.pool(), E), rows(ctx.pool(), cap_rows), tiles(ctx.pool(), cap_tiles);
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), (size_t) cap_rows * F);
    ggml_cuda_pool_alloc<float> xs(ctx.pool(), (size_t) cap_rows * G);
    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, E * 4, st));
    CUDA_CHECK(cudaMemsetAsync(rows.get(), 0xff, cap_rows * 4, st));
    mi_count<<<(n + 255) / 256, 256, 0, st>>>((const int32_t *) ids->data, ids->nb[1] / 4, (int) U, (int) T, counts.get(), idc.get());
    mi_bounds<<<1, 256, 0, st>>>(counts.get(), bounds.get(), cursors.get(), tiles.get(), (int) E, (int) cap_tiles);
    mi_scatter<<<(n + 255) / 256, 256, 0, st>>>(idc.get(), bounds.get(), cursors.get(), rows.get(), n);
    if (hon6_moe_in_h16(dst)) mi_quant<half><<<(cap_rows * G * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const half *) x->data, rows.get(), cap_rows, F, xq.get(), xs.get());
    else mi_quant<<<(cap_rows * G * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const float *) x->data, rows.get(), cap_rows, F, xq.get(), xs.get());
    hon6_i8_epi ep {};
    ep.tiles = tiles.get(); ep.rows = rows.get(); ep.w_es = H * F / 16; ep.s_es = H * G;
    const bool wsum = ggml_get_op_params_i32(dst, 0) == 1;
    ggml_cuda_pool_alloc<half> yh(ctx.pool());
    if (wsum) { yh.alloc((size_t) n * H); ep.yh = yh.get(); }
    static const int mbm = getenv("HON6_MI_BM") ? atoi(getenv("HON6_MI_BM")) : 128;
    if (mbm == 256 && H % 256 == 0) {
        // 256 行 × MI_BN token：8 个波竖排，每波 32 行 × 全部 token（每轮 WMMA 更多、权重块更大）
        const dim3 grid((unsigned) (H / 256), (unsigned) cap_tiles);
        hon6_i8_gemm<256, MI_BN, I8_BK, 8, 1, 2><<<grid, 256, 0, st>>>((const v4i *) wq.q, wq.s, (const v4i *) xq.get(), xs.get(),
            (float *) dst->data, (int) H, (int) cap_rows, (int) F, ep);
    } else {
        const dim3 grid((unsigned) (H / I8_BM), (unsigned) cap_tiles);
        hon6_i8_gemm<I8_BM, MI_BN, I8_BK, 4, 2, 2><<<grid, 256, 0, st>>>((const v4i *) wq.q, wq.s, (const v4i *) xq.get(), xs.get(),
            (float *) dst->data, (int) H, (int) cap_rows, (int) F, ep);
    }
    if (wsum) {
        GGML_ASSERT(U == 8 && H % 4 == 0);
        const bool shx = ggml_get_op_params_i32(dst, 1) == 1;
        hon6_moe_wsum_h<8><<<T, 256, 0, st>>>(yh.get(), (const float *) dst->src[3]->data, (float *) dst->data, (int) H,
            shx ? (const float *) dst->src[4]->data : nullptr, shx ? (const float *) dst->src[5]->data : nullptr);
    }
    return true;
}

// MoE 收尾并进 FFN 之后的超连接合并（参考 gufo HcCombineMoeF16）：MOE_DOWN 原样输出（op 参数 3=1）时把 f16 专家行
// 写进常驻缓冲区，登记在这里，紧接着的 hc_post_norm 按 dst 地址认领
static half * g_moe_raw = nullptr;
static size_t g_moe_raw_n = 0;
static hon6_moe_raw_t g_moe_pend {};
const hon6_moe_raw_t * hon6_moe_raw_find(const void * dst) { return g_moe_pend.dst == dst ? &g_moe_pend : nullptr; }
void hon6_moe_raw_clear() { g_moe_pend.dst = nullptr; }

// hon6-moe40 用：f16 专家输出 → 加权求和（+共享专家）
bool hon6_moe40_down_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on = !getenv("HON6_MOE40") || atoi(getenv("HON6_MOE40")) != 0;
    static const int minn = getenv("HON6_I8_MOEMIN") ? atoi(getenv("HON6_I8_MOEMIN")) : 512;
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1], * w = dst->src[2];
    const int64_t T = ids->ne[1], U = ids->ne[0], E = w->ne[2], H = w->ne[1], F = w->ne[0];
    if (!on || T < minn || U != 8 || ggml_get_op_params_i32(dst, 0) != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x)) return false;
    cudaStream_t st = ctx.stream();
    ggml_cuda_pool_alloc<char> scr(ctx.pool(), hon6_moe40_scratch(T, U, E, H, F));
    const bool shx = ggml_get_op_params_i32(dst, 1) == 1;
    const bool raw = ggml_get_op_params_i32(dst, 3) == 1 && !(shx && (dst->src[4]->nb[1] != (size_t) H * 4));
    if (raw) {
        const size_t n = (size_t) T * U * H;
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        (void) hipStreamIsCapturing(st, &cs);
        if (n > g_moe_raw_n && cs == hipStreamCaptureStatusNone) {
            if (g_moe_raw) { CUDA_CHECK(cudaStreamSynchronize(st)); CUDA_CHECK(cudaFree(g_moe_raw)); }
            CUDA_CHECK(cudaMalloc(&g_moe_raw, n * sizeof(half))); g_moe_raw_n = n;
        }
        if (n <= g_moe_raw_n) {
            if (!hon6_moe40_down((int) w->type, w->data, x->data, hon6_moe_in_h16(dst), (const int32_t *) ids->data, ids->nb[1] / 4, g_moe_raw,
                                 T, U, E, H, F, scr.get(), st)) return false;
            g_moe_pend = hon6_moe_raw_t { dst->data, g_moe_raw, (const float *) dst->src[3]->data,
                shx ? (const float *) dst->src[4]->data : nullptr, shx ? (const float *) dst->src[5]->data : nullptr, (int) T, (int) H };
            if (getenv("HON6_MOEFUSE_DBG")) {
                // 调试：照常把加权求和写进 dst，再用合并内核同式从专家行重算，比较
                hon6_moe_wsum_h<8><<<T, 256, 0, st>>>(g_moe_raw, (const float *) dst->src[3]->data, (float *) dst->data, (int) H,
                    shx ? (const float *) dst->src[4]->data : nullptr, shx ? (const float *) dst->src[5]->data : nullptr);
                std::vector<float> a1((size_t) T * H); std::vector<half> y((size_t) T * 8 * H); std::vector<float> w8((size_t) T * 8), shv, sgv;
                CUDA_CHECK(cudaStreamSynchronize(st));
                cudaMemcpy(a1.data(), dst->data, a1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(y.data(), g_moe_raw, y.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(w8.data(), dst->src[3]->data, w8.size() * 4, cudaMemcpyDeviceToHost);
                fprintf(stderr, "moefuse_dbg T=%lld H=%lld w nb1=%zu sh=%d sg ne0=%lld nb1=%zu dst[0]=%g y[0]=%g\n", (long long) T, (long long) H,
                    dst->src[3]->nb[1], shx, shx ? (long long) dst->src[5]->ne[0] : -1LL, shx ? dst->src[5]->nb[1] : 0, a1[0], __half2float(y[0]));
                if (!getenv("HON6_MOEFUSE_DBG2")) g_moe_pend.dst = nullptr;   // 不走融合（DBG2 时保留，让合并内核比较）
            }
            return true;
        }
    }
    ggml_cuda_pool_alloc<half> yh(ctx.pool(), (size_t) T * U * H);
    if (!hon6_moe40_down((int) w->type, w->data, x->data, hon6_moe_in_h16(dst), (const int32_t *) ids->data, ids->nb[1] / 4, yh.get(),
                         T, U, E, H, F, scr.get(), st)) return false;
    hon6_moe_wsum_h<8><<<T, 256, 0, st>>>(yh.get(), (const float *) dst->src[3]->data, (float *) dst->data, (int) H,
        shx ? (const float *) dst->src[4]->data : nullptr, shx ? (const float *) dst->src[5]->data : nullptr);
    return true;
}

// ---------- MoE gate/up int8（EPI=3）----------
static bool hon6_i8_get_gu(const ggml_tensor * g, const ggml_tensor * u, hon6_i8_w & out, cudaStream_t st) {
    std::lock_guard<std::mutex> lk(g_i8m);
    const void * key = (const char *) g->data + 2;
    auto it = g_i8w.find(key);
    if (it != g_i8w.end()) { out = it->second; return true; }
    hipStreamCaptureStatus cs;
    if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) return false;
    const int64_t K = g->ne[0], F = g->ne[1], E = g->ne[2], M = E * F;
    to_fp32_cuda_t tg = ggml_get_to_fp32_cuda(g->type), tu = ggml_get_to_fp32_cuda(u->type);
    if (!tg || !tu) return false;
    hon6_i8_w w;
    const size_t qb = (size_t) 2 * M * K, sb = (size_t) 2 * M * (K / I8_GS) * sizeof(float);
    if (cudaMalloc(&w.q, qb) != cudaSuccess) return false;
    if (cudaMalloc(&w.s, sb) != cudaSuccess) { cudaFree(w.q); return false; }
    w.m_pad = 2 * M;
    const int64_t CH = 1024;
    float * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, (size_t) CH * K * sizeof(float)));
    for (int up = 0; up < 2; ++up) {
        const ggml_tensor * t = up ? u : g;
        to_fp32_cuda_t tf = up ? tu : tg;
        for (int64_t r0 = 0; r0 < M; r0 += CH) {
            const int64_t nr = std::min<int64_t>(CH, M - r0);
            tf((const char *) t->data + r0 * t->nb[1], tmp, nr * K, st);
            const int64_t waves = nr * (K / I8_GS);
            hon6_i8_quant<<<(waves * (I8_GS / 8) + 255) / 256, 256, 0, st>>>(tmp, K, nr, nr, K, w.q, w.s, r0, -((2 * F) << 1 | up));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(tmp));
    g_i8_bytes += qb + sb;
    if (getenv("HON6_I8_DBG")) fprintf(stderr, "hon6_i8: %s gate/up %lldx%lldx%lld 转 int8，累计 %.1f MiB\n", g->name, (long long) E, (long long) F, (long long) K, g_i8_bytes / 1048576.0);
    g_i8w[key] = w;
    out = w;
    return true;
}

bool hon6_i8_moe_gu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int en = getenv("HON6_I8_GU") ? atoi(getenv("HON6_I8_GU")) : 0;   // 默认关：2K 批时 MoE 受权重带宽限制，int8 比 Q5_K 读得多，反而慢
    static const bool i8 = !getenv("HON6_I8") || atoi(getenv("HON6_I8")) != 0;
    static const int minn = getenv("HON6_I8_MOEMIN") ? atoi(getenv("HON6_I8_MOEMIN")) : 512;
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1], * g = dst->src[2], * u = dst->src[3];
    const int64_t T = ids->ne[1], U = ids->ne[0], E = g->ne[2], H = g->ne[0], F = g->ne[1];
    if (I8_BK != 4 || MI_BN != 64) return false;   // EPI3 取数映射假设 BK=4、64 token
    if (!en || !i8 || T < minn || H % I8_GS != 0 || (2 * F) % I8_BM != 0 || F % 16 != 0 || E > 1024 || !ggml_is_contiguous(g) || !ggml_is_contiguous(u)) return false;
    const int64_t sx = T > 1 ? (x->ne[1] == T ? x->nb[1] : x->nb[2]) / 4 : H;
    if (x->nb[0] != 4 || sx % 4 != 0) return false;
    cudaStream_t st = ctx.stream();
    hon6_i8_w wq;
    if (!hon6_i8_get_gu(g, u, wq, st)) return false;
    const int n = (int) (T * U);
    const int64_t cap_tiles = (n + MI_BN - 1) / MI_BN + E, cap_rows = cap_tiles * MI_BN, G = H / I8_GS, Tp = (T + 15) / 16 * 16;
    ggml_cuda_pool_alloc<uint32_t> counts(ctx.pool(), E);
    ggml_cuda_pool_alloc<int32_t> idc(ctx.pool(), n), bounds(ctx.pool(), E), cursors(ctx.pool(), E), rows(ctx.pool(), cap_rows), tiles(ctx.pool(), cap_tiles);
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), (size_t) Tp * H);
    ggml_cuda_pool_alloc<float> xs(ctx.pool(), (size_t) Tp * G);
    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, E * 4, st));
    CUDA_CHECK(cudaMemsetAsync(rows.get(), 0xff, cap_rows * 4, st));
    hon6_i8_quant<<<(Tp * G * (I8_GS / 8) + 255) / 256, 256, 0, st>>>((const float *) x->data, sx, T, Tp, H, xq.get(), xs.get(), 0, 0, true);
    mi_count<<<(n + 255) / 256, 256, 0, st>>>((const int32_t *) ids->data, ids->nb[1] / 4, (int) U, (int) T, counts.get(), idc.get());
    mi_bounds<<<1, 256, 0, st>>>(counts.get(), bounds.get(), cursors.get(), tiles.get(), (int) E, (int) cap_tiles);
    mi_scatter<<<(n + 255) / 256, 256, 0, st>>>(idc.get(), bounds.get(), cursors.get(), rows.get(), n);
    hon6_i8_epi ep {};
    ep.tiles = tiles.get(); ep.rows = rows.get(); ep.w_es = 2 * F * H / 16; ep.s_es = 2 * F * G; ep.xkb = (int) U;
    const dim3 grid((unsigned) (2 * F / I8_BM), (unsigned) cap_tiles);
    hon6_i8_gemm<I8_BM, MI_BN, I8_BK, 4, 2, 3><<<grid, 256, 0, st>>>((const v4i *) wq.q, wq.s, (const v4i *) xq.get(), xs.get(),
        (float *) dst->data, (int) (2 * F), (int) cap_rows, (int) H, ep);
    return true;
}

// 兜底路径：dst += sh * sigmoid(sg)（每 token 一个门）
static __global__ void hon6_shx_add(float * __restrict__ dst, const float * __restrict__ sh, const float * __restrict__ sg, const int64_t H, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += sh[i] * (1.f / (1.f + expf(-sg[i / H])));
}
void hon6_moe_shx_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 1) != 1) return;
    const int64_t n = ggml_nelements(dst), H = dst->ne[0];
    hon6_shx_add<<<(n + 255) / 256, 256, 0, ctx.stream()>>>((float *) dst->data, (const float *) dst->src[4]->data, (const float *) dst->src[5]->data, H, n);
}
