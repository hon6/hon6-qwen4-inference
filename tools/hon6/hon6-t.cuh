// hon6：多 token（T ≤ 4）前向内核 —— 投机解码验证、MTP、分块读入共用
// 权重读一次，与 T 份输入分别点积；DeltaNet 每个 token 后都留状态快照，便于按接受长度回滚
#pragma once
#include "hon6-fused2.cuh"

namespace hon6 {

constexpr int TMAX = 16;
#ifndef HON6_DBG_MDOLD
#define HON6_DBG_MDOLD 0
#endif
#ifndef HC_RPW
#define HC_RPW 1   // hc_down 每波行数（2、4 实测在波动内）
#endif
#ifndef HON6_HCX
#define HON6_HCX 0   // 消融：1 跳过 hc_down 点积，2 跳过 up_mix 点积
#endif
constexpr int LOS = 260;   // lo 每 token 的步长（256 低秩 + 4 inject）

// ---------- 超连接：分路 RMSNorm → xn16（f16），rms ----------
__global__ void __launch_bounds__(256) k3_hc_prep(const float * __restrict__ res, const float * __restrict__ w_norm,
        _Float16 * __restrict__ xn16, float * __restrict__ rms, float eps) {
    const int t = blockIdx.x;
    const float * r = res + (int64_t) t * HD;
    __shared__ float red[8], rr[HC];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = wave >> 1;
    float ss = 0.f;
    for (int i = (wave & 1) * 32 + lane; i < NE; i += 64) { const float v = r[s * NE + i]; ss += v * v; }
    ss = wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (threadIdx.x < HC) rr[threadIdx.x] = rsqrtf((red[2 * threadIdx.x] + red[2 * threadIdx.x + 1]) / NE + eps);
    __syncthreads();
    for (int i = threadIdx.x * 4; i < HD; i += 1024) {
        const float4 a = *(const float4 *) (r + i), w = *(const float4 *) (w_norm + i);
        const float k = rr[i / NE];
        _Float16 h[4] = {(_Float16) (a.x * k * w.x), (_Float16) (a.y * k * w.y), (_Float16) (a.z * k * w.z), (_Float16) (a.w * k * w.w)};
        *(uint2 *) (xn16 + (int64_t) t * HD + i) = *(const uint2 *) h;
    }
    if (threadIdx.x < HC) rms[t * HC + threadIdx.x] = rr[threadIdx.x];
}

// 预取：本 lane 按 128B 一条读一个字，把一段权重提前拉进 L2；返回值留到内核最后再用，避免编译器等它
__device__ __forceinline__ uint32_t pf_span(const uint8_t * p, int bytes) {
    uint32_t v = 0;
    for (int o = (threadIdx.x & 31) * 128; o < bytes; o += 32 * 128) v ^= *(const uint32_t *) (p + o);
    return v;
}
__device__ __forceinline__ void pf_sink(uint32_t v) { if (v == 0x9E3779B9u && threadIdx.x == 1023) asm volatile("" :: "v"(v)); }

// ---------- 超连接降维：lo[t][r] = W_r·xn16[t] / HC ----------
template <int T>
__global__ void __launch_bounds__(256) k3_hc_down(const _Float16 * __restrict__ xn16, const uint8_t * __restrict__ Wt, int64_t rbytes, int nlo, float * __restrict__ lo) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 8 + wave; r < nlo; r += gridDim.x * 8) {
        float acc[T];
        wave_row_dot_tx<T>(Wt + (int64_t) r * rbytes, HD / 256, (int) (rbytes / (HD / 256)), (const uint4 *) xn16, HD / 8, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) { const float v = wave_sum(acc[t]); if (lane == 0) lo[t * LOS + r] = v / HC; }
    }
}


// ---------- 超连接降维（含 RMSNorm，T ≤ 2）：块内算每路 rms，xn 转 f16 放 LDS ----------
template <int T>
__global__ void __launch_bounds__(256) k4_hc_down(const float * __restrict__ res, const float * __restrict__ w_norm,
        const uint8_t * __restrict__ Wt, int64_t rbytes, int nlo, float * __restrict__ lo, float * __restrict__ rms_out, float eps) {
    __shared__ uint4 xh[T * HD / 8];
    __shared__ float red[8], rr[T][HC];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int t = 0; t < T; ++t) {
        const float * r = res + (int64_t) t * HD;
        const int s = wave >> 1;
        float ss = 0.f;
        for (int i = (wave & 1) * 32 + lane; i < NE; i += 64) { const float v = r[s * NE + i]; ss += v * v; }
        ss = wave_sum(ss);
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        if (threadIdx.x < HC) rr[t][threadIdx.x] = rsqrtf((red[2 * threadIdx.x] + red[2 * threadIdx.x + 1]) / NE + eps);
        __syncthreads();
    }
    _Float16 * xs = (_Float16 *) xh;
    for (int i = threadIdx.x * 4; i < T * HD; i += 1024) {
        const int t = i / HD, c = i % HD;
        const float4 a = *(const float4 *) (res + i), w = *(const float4 *) (w_norm + c);
        const float k = rr[t][c / NE];
        _Float16 h[4] = {(_Float16) (a.x * k * w.x), (_Float16) (a.y * k * w.y), (_Float16) (a.z * k * w.z), (_Float16) (a.w * k * w.w)};
        *(uint2 *) (xs + i) = *(const uint2 *) h;
    }
    if (blockIdx.x == 0 && threadIdx.x < T * HC) rms_out[threadIdx.x] = rr[threadIdx.x / HC][threadIdx.x % HC];
    __syncthreads();
    for (int r = blockIdx.x * 8 + wave; r < nlo; r += gridDim.x * 8) {
        float acc[T];
        wave_row_dot_tx<T>(Wt + (int64_t) r * rbytes, HD / 256, (int) (rbytes / (HD / 256)), xh, HD / 8, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) { const float v = wave_sum(acc[t]); if (lane == 0) lo[t * LOS + r] = v / HC; }
    }
}


// ---------- 超连接降维（按路拆 K）：块 (行组, s) 只读第 s 路残差，部分和写 lo4[s][t*LOS+r]，由 up_mix 汇总 ----------
template <int T, int RPW = HC_RPW>
__device__ __forceinline__ void k5_hc_down_body(const float * __restrict__ res, const float * __restrict__ w_norm,
        const uint8_t * __restrict__ Wt, int64_t rbytes, int nlo, float * __restrict__ lo4, float * __restrict__ rms_out, float eps, const int bx, const int by) {
    __shared__ uint4 xh[T * NE / 8];
    __shared__ float red[T][8], rr[T];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = by;
    static const bool pfz = true;
    uint32_t pfv = 0;
    { const int r = (bx * 8 + wave) * RPW; const int bpsb = (int) (rbytes / (HD / 256));
      if (pfz && r < nlo) pfv = pf_span(Wt + (int64_t) r * rbytes + (int64_t) s * (NE / 256) * bpsb, (NE / 256) * bpsb); }
    _Float16 * xs = (_Float16 *) xh;
    float4 a[T][2];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * r = res + (int64_t) t * HD + s * NE;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (HON6_HCX & 4) a[t][j] = make_float4(1.f, 1.f, 1.f, 1.f); else
            a[t][j] = *(const float4 *) (r + (threadIdx.x + j * 256) * 4);
            ss += a[t][j].x * a[t][j].x + a[t][j].y * a[t][j].y + a[t][j].z * a[t][j].z + a[t][j].w * a[t][j].w;
        }
        ss = wave_sum(ss);
        if (lane == 0) red[t][wave] = ss;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
        for (int w = 0; w < 8; ++w) v += red[threadIdx.x][w];
        rr[threadIdx.x] = rsqrtf(v / NE + eps);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float k = rr[t];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = (threadIdx.x + j * 256) * 4;
            const float4 w = *(const float4 *) (w_norm + s * NE + c);
            _Float16 h[4] = {(_Float16) (a[t][j].x * k * w.x), (_Float16) (a[t][j].y * k * w.y), (_Float16) (a[t][j].z * k * w.z), (_Float16) (a[t][j].w * k * w.w)};
            if (!(HON6_HCX & 8)) *(uint2 *) (xs + t * NE + c) = *(const uint2 *) h;
        }
    }
    if (bx == 0 && threadIdx.x < T) rms_out[threadIdx.x * HC + s] = rr[threadIdx.x];
    __syncthreads();
    for (int k = 0; k < RPW; ++k) {   // 每波 RPW 行：块数少、前段（RMS、转 f16）摊薄
    const int r = (bx * 8 + wave) * RPW + k;
    if (r < nlo) {
        float acc[T];
        { const int bpsb = (int) (rbytes / (HD / 256));
        if (HON6_HCX & 1) { for (int t = 0; t < T; ++t) acc[t] = 0.f; } else
        wave_row_dot_tx<T>(Wt + (int64_t) r * rbytes + (int64_t) s * (NE / 256) * bpsb, NE / 256, bpsb, xh, NE / 8, acc); }
#pragma unroll
        for (int t = 0; t < T; ++t) { const float v = wave_sum(acc[t]); if (lane == 0) lo4[s * TMAX * LOS + t * LOS + r] = v / HC; }
    }
    }
    pf_sink(pfv);
}
template <int T, int RPW = HC_RPW>
__global__ void __launch_bounds__(256) k5_hc_down(const float * __restrict__ res, const float * __restrict__ w_norm,
        const uint8_t * __restrict__ Wt, int64_t rbytes, int nlo, float * __restrict__ lo4, float * __restrict__ rms_out, float eps) {
    k5_hc_down_body<T, RPW>(res, w_norm, Wt, rbytes, nlo, lo4, rms_out, eps, blockIdx.x, blockIdx.y);
}

// ---------- 超连接升维 + 混合 ----------
template <int T>
__device__ __forceinline__ void k3_hc_up_mix_body(const float * __restrict__ lo, const uint8_t * __restrict__ Wt, int64_t rbytes,
        const float * __restrict__ res, const float * __restrict__ rms, const float * __restrict__ w_norm,
        float * __restrict__ mixed, _Float16 * __restrict__ mixed16, const float * __restrict__ lo4, float * __restrict__ lo_out, int nlo, const int bx, const int gx) {
    __shared__ uint4 xh[T * 32];
    _Float16 * xs = (_Float16 *) xh;
    uint32_t pfv = 0;
    { const int w = threadIdx.x >> 5, d = bx * 8 + w, l = threadIdx.x & 31;
      if (d < NE && l < 4) pfv = *(const uint32_t *) (Wt + (int64_t) (l * NE + d) * rbytes); }
    if (lo4) {
        for (int i = threadIdx.x; i < T * 256; i += 256) {
            const int o = (i / 256) * LOS + (i % 256);
            xs[i] = (_Float16) siluf(lo4[o] + lo4[TMAX * LOS + o] + lo4[2 * TMAX * LOS + o] + lo4[3 * TMAX * LOS + o]);
        }
        if (bx == 0 && threadIdx.x < T * (nlo - 256)) {
            const int o = (threadIdx.x / (nlo - 256)) * LOS + 256 + threadIdx.x % (nlo - 256);
            lo_out[o] = lo4[o] + lo4[TMAX * LOS + o] + lo4[2 * TMAX * LOS + o] + lo4[3 * TMAX * LOS + o];
        }
    } else
    for (int i = threadIdx.x; i < T * 256; i += 256) xs[i] = (_Float16) siluf(lo[(i / 256) * LOS + (i % 256)]);
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, s = lane >> 3;
    q2_dispatch((int) rbytes, [&](auto Q) {
    using QW = decltype(Q);
    for (int d = bx * 8 + wave; d < NE; d += gx * 8) {
        const auto p = QW::load(Wt + (int64_t) (s * NE + d) * rbytes, l8);
        const float wn = w_norm[s * NE + d];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float g = (HON6_HCX & 2) ? 0.f : group8_sum(QW::dot(p, l8, XSb{xh + t * 32, nullptr}));
            float m = res[(int64_t) t * HD + s * NE + d] * rms[t * HC + s] * wn * sigmoidf(g);
            m += __shfl_xor(m, 8, 32);
            m += __shfl_xor(m, 16, 32);
            if (lane == 0) { mixed[t * NE + d] = m / HC; mixed16[t * NE + d] = (_Float16) (m / HC); }
        }
    }
    });
    pf_sink(pfv);
}
template <int T>
__global__ void __launch_bounds__(256) k3_hc_up_mix(const float * __restrict__ lo, const uint8_t * __restrict__ Wt, int64_t rbytes,
        const float * __restrict__ res, const float * __restrict__ rms, const float * __restrict__ w_norm,
        float * __restrict__ mixed, _Float16 * __restrict__ mixed16, const float * __restrict__ lo4 = nullptr, float * __restrict__ lo_out = nullptr, int nlo = 0) {
    k3_hc_up_mix_body<T>(lo, Wt, rbytes, res, rms, w_norm, mixed, mixed16, lo4, lo_out, nlo, blockIdx.x, gridDim.x);
}

// ---------- f16 权重 × f16 输入（T 个 token 共用一次读取）----------
__global__ void k_f32_to_f16(const float * __restrict__ a, _Float16 * __restrict__ b, int64_t n) {
    for (int64_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) b[i] = (_Float16) a[i];
}
__global__ void k_bf16_to_f16(const uint16_t * __restrict__ a, _Float16 * __restrict__ b, int64_t n) {
    for (int64_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) b[i] = (_Float16) __uint_as_float((uint32_t) a[i] << 16);
}
template <int T>
__device__ __forceinline__ void wave_row_dot_h_t(const uint8_t * row, int K, const float * __restrict__ x, float * acc) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    const uint4 * w8 = (const uint4 *) row;
    for (int i0 = lane; i0 < K / 8; i0 += 256) {
        uint4 a[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) a[u] = i0 + 32 * u < K / 8 ? ldw16((const uint8_t *) (w8 + i0 + 32 * u)) : uint4{0, 0, 0, 0};
#pragma unroll
        for (int u = 0; u < 8; ++u) if (i0 + 32 * u < K / 8) {
            const int i = i0 + 32 * u;
            const _Float16 * h = (const _Float16 *) &a[u];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 b0 = ((const float4 *) (x + (int64_t) t * K))[2 * i], b1 = ((const float4 *) (x + (int64_t) t * K))[2 * i + 1];
                acc[t] += (float) h[0] * b0.x + (float) h[1] * b0.y + (float) h[2] * b0.z + (float) h[3] * b0.w
                        + (float) h[4] * b1.x + (float) h[5] * b1.y + (float) h[6] * b1.z + (float) h[7] * b1.w;
            }
        }
    }
}


// ---------- 注意力层：T 个 token 批量（blockIdx.y = t）----------
struct AttnB {
    const float * qfull; const float * qnw; float * qn;          // q：[t][2*qd]（含 gate），归一化后 [t][qd]
    const float * kv_k; const float * knw; float * kn; __half * kc;
    const float * kv_v; __half * vc;
    const float * iq; const float * iqnw; float * iqn;
    const float * ikraw; float * idx_raw; float * idx_pool; const float * iknw;
    const int32_t * pos;
    int n_head, n_kv, hd, n_rot, idx_heads, idx_dim, kp;
    float base, eps;
    _Float16 * idx_pool16 = nullptr;   // v8：索引池键的 f16 副本（生成打分用）
};
__global__ void __launch_bounds__(256) k7_attn_prep(AttnB a) {
    const int t = blockIdx.y, b = blockIdx.x;
    const int qd = a.n_head * a.hd, kvd = a.n_kv * a.hd, iqd = a.idx_heads * a.idx_dim;
    const int32_t * dp = a.pos + t;
    if (b < a.n_head) norm_rope_body(a.qfull + t * 2 * qd, 2 * a.hd, a.qnw, a.qn + t * qd, a.hd, a.n_rot, dp, a.base, a.eps, b);
    else if (b < a.n_head + a.n_kv) norm_rope_body(a.kv_k + t * kvd, a.hd, a.knw, a.kn + t * kvd, a.hd, a.n_rot, dp, a.base, a.eps, b - a.n_head, a.kc, kvd);
    else if (b == a.n_head + a.n_kv) { for (int i = threadIdx.x; i < kvd; i += 256) a.vc[(int64_t) dp[0] * kvd + i] = __float2half(a.kv_v[t * kvd + i]); }
    else if (b < a.n_head + a.n_kv + 1 + a.idx_heads)
        norm_rope_body(a.iq + t * iqd, a.idx_dim, a.iqnw, a.iqn + t * iqd, a.idx_dim, a.n_rot, dp, a.base, a.eps, b - a.n_head - a.n_kv - 1);
    else idx_store_body(a.ikraw + t * a.idx_dim, a.idx_raw, a.idx_pool, a.iknw, dp, a.idx_dim, a.kp, a.n_rot, a.base, a.eps, t, a.idx_pool16);
}
__global__ void __launch_bounds__(256) k7_idx_score(const float * __restrict__ q, const float * __restrict__ pooled, float * __restrict__ score, int64_t sstride,
        const int32_t * __restrict__ pos, int kp, int n_h, int D, float scale) {
    const int t = blockIdx.y;
    idx_score_body(q + t * n_h * D, pooled, score + t * sstride, pos + t, kp, n_h, D, scale);
}
__global__ void __launch_bounds__(256) k7_topk(const float * __restrict__ score, int64_t sstride, const int32_t * __restrict__ pos, int kp, int k, int32_t * __restrict__ sel) {
    const int t = blockIdx.x;
    topk_body(score + t * sstride, (pos[t] + 1) / kp, k, sel + t * k);
}
__global__ void k7_attn(const float * __restrict__ qn, const __half * __restrict__ kc, const __half * __restrict__ vc, const int32_t * __restrict__ sel, int top_pool, int kp,
        const int32_t * __restrict__ pos, const float * __restrict__ qfull, float * __restrict__ out, _Float16 * __restrict__ out16, int n_head, int n_kv, int D, float scale) {
    const int t = blockIdx.y, qd = n_head * D;
    attn_decode_body(qn + t * qd, kc, vc, sel + t * top_pool, -top_pool, kp, pos + t, qfull + t * 2 * qd + D, 2 * D, out + t * qd, n_head, n_kv, D, scale, out16 + t * qd);
}

// ---------- 生成用索引打分（v8，D=128、4 头，f16 键）：8 个 lane 合作一池，每波每轮 4 池；TT 个 token 共用一次读 ----------
template <int TT>
__global__ void __launch_bounds__(256) k8_idx_score(const float * __restrict__ q_all, const _Float16 * __restrict__ pooled, float * __restrict__ score_all, int64_t sstride,
        const int32_t * __restrict__ pos, int T, int kp, float scale) {
    constexpr int D = 128, NH = 4;
    const int t0 = blockIdx.y * TT, lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3;
    int np[TT], n_max = 0;
    float4 qr[TT][NH][4];
#pragma unroll
    for (int u = 0; u < TT; ++u) {
        const int t = min(t0 + u, T - 1);
        np[u] = t0 + u < T ? (pos[t] + 1) / kp : 0;
        n_max = max(n_max, np[u]);
#pragma unroll
        for (int h = 0; h < NH; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) qr[u][h][j] = *(const float4 *) (q_all + (t * NH + h) * D + j * 32 + part * 4);
    }
    const int wave_g = blockIdx.x * 8 + (threadIdx.x >> 5), n_wave = gridDim.x * 8;
    for (int p0 = wave_g * 4; p0 < n_max; p0 += n_wave * 4) {
        const int p = p0 + sub;
        const int pc = min(p, n_max - 1);
        const _Float16 * kr = pooled + (int64_t) pc * D + part * 4;
        float4 kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 w = *(const uint2 *) (kr + j * 32);
            const float2 a = __half22float2(*(const __half2 *) &w.x), b = __half22float2(*(const __half2 *) &w.y);
            kv[j] = make_float4(a.x, a.y, b.x, b.y);
        }
#pragma unroll
        for (int u = 0; u < TT; ++u) {
            float sc = 0.f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) a += qr[u][h][j].x * kv[j].x + qr[u][h][j].y * kv[j].y + qr[u][h][j].z * kv[j].z + qr[u][h][j].w * kv[j].w;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) a += __shfl_xor(a, o, 32);
                sc += fmaxf(a, 0.f);
            }
            if (part == 0 && p < np[u]) score_all[(t0 + u) * sstride + p] = sc * scale;
        }
    }
}

// ---------- 生成用选前 k（v8）：基数选择，11/11/10 位三轮直方图 + 一轮输出；1024 线程一块一个 token ----------
__device__ __forceinline__ uint32_t k8_key(float f) { const uint32_t b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__global__ void __launch_bounds__(1024) k8_topk(const float * __restrict__ score_all, int64_t sstride, const int32_t * __restrict__ pos, int kp, int k, int32_t * __restrict__ sel_all) {
    const int t = blockIdx.x;
    const float * score = score_all + t * sstride;
    int32_t * sel = sel_all + t * k;
    const int n = (pos[t] + 1) / kp;
    if (n <= k) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) sel[i] = i < n ? i : -1;
        return;
    }
    __shared__ int hist[2048];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_need, s_wr, s_eq;
    if (threadIdx.x == 0) { s_prefix = 0; s_mask = 0; s_need = k; }
    const int shifts[3] = {21, 10, 0}, nbits[3] = {11, 11, 10};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass], nb = 1 << nbits[pass];
        for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t u = k8_key(score[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        // 波 0 从高位桶往低找：累计 ≥ need 的桶
        if (threadIdx.x < 32) {
            const int lane = threadIdx.x, per = nb / 32;
            const int hi_bin = nb - 1 - lane * per;       // 本 lane 管 [hi_bin-per+1, hi_bin]
            int sum = 0;
            for (int j = 0; j < per; ++j) sum += hist[hi_bin - j];
            int incl = sum;   // 前缀（从 lane 0 开始）
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up(incl, o, 32); if (lane >= o) incl += v; }
            const int excl = incl - sum, need = s_need;
            if (excl < need && incl >= need) {
                int acc = excl, b = hi_bin;
                for (int j = 0; j < per; ++j, --b) { if (acc + hist[b] >= need) break; acc += hist[b]; }
                s_prefix = prefix | ((uint32_t) b << sh);
                s_mask = mask | ((uint32_t) (nb - 1) << sh);
                s_need = need - acc;
            }
        }
        __syncthreads();
    }
    // s_prefix = 第 k 大的键；大于它的全选，等于它的选 s_need 个
    if (threadIdx.x == 0) { s_wr = 0; s_eq = 0; }
    __syncthreads();
    const uint32_t thr = s_prefix; const int need_eq = s_need;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t u = k8_key(score[i]);
        if (u > thr) sel[atomicAdd(&s_wr, 1)] = i;
        else if (u == thr) { const int e = atomicAdd(&s_eq, 1); if (e < need_eq) sel[k - need_eq + e] = i; }
    }
}

// ---------- 生成用注意力（v8）：块 = (32 格一段, kv 头, token)，8 个波 = 同组 8 个 q 头；之后合并各段 ----------
constexpr int K8_SEG = 32, K8_MAXSEG = 72;
__global__ void __launch_bounds__(256) k8_attn_seg(const float * __restrict__ qn, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int32_t * __restrict__ sel_all, int top_pool, int kp, const int32_t * __restrict__ pos_p,
        float * __restrict__ part, float2 * __restrict__ pml, int n_head, int n_kv, float scale) {
    constexpr int D = 256, KR = D / 2 + 1;     // K 行按 32 位存，补 1 个字错开 bank
    const int seg = blockIdx.x, g = blockIdx.y, t = blockIdx.z, nseg = gridDim.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, h = g * 8 + wave;
    const int pos = pos_p[t];
    const int32_t * sel = sel_all + t * top_pool;
    const int n_sel = min((pos + 1) / kp, top_pool);
    const int tail0 = (pos / kp) * kp, n_tail = pos % kp == kp - 1 ? 0 : pos - tail0 + 1;
    const int n_cells = n_sel * kp + n_tail, c0 = seg * K8_SEG;
    const int64_t pidx = ((int64_t) t * n_head + h) * nseg + seg;
    if (c0 >= n_cells) {
        if (lane == 0) pml[pidx] = make_float2(-1e30f, 0.f);
        return;
    }
    __shared__ uint32_t sK[K8_SEG * KR];
    __shared__ _Float16 sV[K8_SEG * (D + 8)];
    __shared__ float sQ[8][D];
    __shared__ int sCell[K8_SEG];
    if (threadIdx.x < K8_SEG) {
        const int ci = c0 + threadIdx.x;
        int cell = -1;
        if (ci < n_cells) {
            if (ci < n_sel * kp) { const int p = sel[ci / kp]; cell = p >= 0 ? p * kp + ci % kp : -1; }
            else cell = tail0 + (ci - n_sel * kp);
        }
        sCell[threadIdx.x] = cell;
    }
    for (int i = threadIdx.x; i < 8 * D; i += 256) sQ[i / D][i % D] = qn[((int64_t) t * n_head + g * 8) * D + i] * scale;
    __syncthreads();
    // 读 K/V：32 格 × 256 维，每格 32 个 uint4
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = threadIdx.x + 256 * i, r = idx >> 5, c = idx & 31;
        const int cell = sCell[r];
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (cell >= 0) {
            kv = *(const uint4 *) (kc + ((int64_t) cell * n_kv + g) * D + c * 8);
            vv = *(const uint4 *) (vc + ((int64_t) cell * n_kv + g) * D + c * 8);
        }
        uint32_t * kr = sK + r * KR + c * 4;
        kr[0] = kv.x; kr[1] = kv.y; kr[2] = kv.z; kr[3] = kv.w;
        *(uint4 *) (sV + r * (D + 8) + c * 8) = vv;
    }
    __syncthreads();
    // 分数：lane = 格
    float s = -1e30f;
    if (sCell[lane] >= 0) {
        float d = 0.f;
        const uint32_t * kr = sK + lane * KR;
#pragma unroll 8
        for (int i = 0; i < D / 2; ++i) {
            const uint32_t w = kr[i];
            const __half2 hk = *(const __half2 *) &w;
            const float2 f = __half22float2(hk);
            d += f.x * sQ[wave][2 * i] + f.y * sQ[wave][2 * i + 1];
        }
        s = d;
    }
    float mx = s;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    const float p = s > -1e29f ? __expf(s - mx) : 0.f;
    float l = p;
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor(l, o, 32);
    // P·V：lane 管 8 维
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < K8_SEG; ++c) {
        const float pc = __shfl(p, c, 32);
        const uint4 vv = *(const uint4 *) (sV + c * (D + 8) + lane * 8);
        const _Float16 * hv = (const _Float16 *) &vv;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += pc * (float) hv[e];
    }
    float * po = part + pidx * D + lane * 8;
    *(float4 *) po = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4 *) (po + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) pml[pidx] = make_float2(mx, l);
}
// v8b：不暂存 K/V，直接读全局（同块 8 个波读同样的行，走 L1）；LDS 只放 q
__global__ void __launch_bounds__(256) k8_attn_seg2(const float * __restrict__ qn, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int32_t * __restrict__ sel_all, int top_pool, int kp, const int32_t * __restrict__ pos_p,
        float * __restrict__ part, float2 * __restrict__ pml, int n_head, int n_kv, float scale) {
    constexpr int D = 256;
    const int seg = blockIdx.x, g = blockIdx.y, t = blockIdx.z, nseg = gridDim.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, h = g * 8 + wave;
    const int pos = pos_p[t];
    const int32_t * sel = sel_all + t * top_pool;
    const int n_sel = min((pos + 1) / kp, top_pool);
    const int tail0 = (pos / kp) * kp, n_tail = pos % kp == kp - 1 ? 0 : pos - tail0 + 1;
    const int n_cells = n_sel * kp + n_tail, c0 = seg * K8_SEG;
    const int64_t pidx = ((int64_t) t * n_head + h) * nseg + seg;
    if (c0 >= n_cells) {
        if (lane == 0) pml[pidx] = make_float2(-1e30f, 0.f);
        return;
    }
    __shared__ float sQ[8][D];
    for (int i = threadIdx.x; i < 8 * D; i += 256) sQ[i / D][i % D] = qn[((int64_t) t * n_head + g * 8) * D + i] * scale;
    int cell = -1;
    {
        const int ci = c0 + lane;
        if (ci < n_cells) {
            if (ci < n_sel * kp) { const int p = sel[ci / kp]; cell = p >= 0 ? p * kp + ci % kp : -1; }
            else cell = tail0 + (ci - n_sel * kp);
        }
    }
    __syncthreads();
    float s = -1e30f;
    if (cell >= 0) {
        const uint4 * kr = (const uint4 *) (kc + ((int64_t) cell * n_kv + g) * D);
        float d = 0.f;
#pragma unroll 8
        for (int i = 0; i < D / 8; ++i) {
            const uint4 w = kr[i];
            const __half2 * hh = (const __half2 *) &w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hh[e]);
                d += f.x * sQ[wave][i * 8 + 2 * e] + f.y * sQ[wave][i * 8 + 2 * e + 1];
            }
        }
        s = d;
    }
    float mx = s;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    const float p = s > -1e29f ? __expf(s - mx) : 0.f;
    float l = p;
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor(l, o, 32);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // V：每 8 格先把读取全部发出再算（p=0 的格子读到的值乘 0）
#pragma unroll
    for (int c8 = 0; c8 < K8_SEG; c8 += 8) {
        uint4 vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int cc = __shfl(cell, c8 + u, 32);
            vv[u] = cc >= 0 ? *(const uint4 *) (vc + ((int64_t) cc * n_kv + g) * D + lane * 8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float pc = __shfl(p, c8 + u, 32);
            const _Float16 * hv = (const _Float16 *) &vv[u];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += pc * (float) hv[e];
        }
    }
    float * po = part + pidx * D + lane * 8;
    *(float4 *) po = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4 *) (po + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) pml[pidx] = make_float2(mx, l);
}
// v8b：不暂存 K/V，直接读全局（同块 8 个波读同样的行，走 L1）；LDS 只放 q
__global__ void __launch_bounds__(256) k8_attn_fused(const float * __restrict__ qn, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int32_t * __restrict__ sel_all, int top_pool, int kp, const int32_t * __restrict__ pos_p,
        float * __restrict__ part, float2 * __restrict__ pml, int n_head, int n_kv, float scale,
        unsigned * __restrict__ cnt, const float * __restrict__ qfull, float * __restrict__ out, _Float16 * __restrict__ out16) {
    constexpr int D = 256;
    const int seg = blockIdx.x, g = blockIdx.y, t = blockIdx.z, nseg = gridDim.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, h = g * 8 + wave;
    const int pos = pos_p[t];
    const int32_t * sel = sel_all + t * top_pool;
    const int n_sel = min((pos + 1) / kp, top_pool);
    const int tail0 = (pos / kp) * kp, n_tail = pos % kp == kp - 1 ? 0 : pos - tail0 + 1;
    const int n_cells = n_sel * kp + n_tail, c0 = seg * K8_SEG;
    const int64_t pidx = ((int64_t) t * n_head + h) * nseg + seg;
    __shared__ float sQ[8][D];
    __shared__ unsigned s_last;
    if (c0 < n_cells) {
    for (int i = threadIdx.x; i < 8 * D; i += 256) sQ[i / D][i % D] = qn[((int64_t) t * n_head + g * 8) * D + i] * scale;
    int cell = -1;
    {
        const int ci = c0 + lane;
        if (ci < n_cells) {
            if (ci < n_sel * kp) { const int p = sel[ci / kp]; cell = p >= 0 ? p * kp + ci % kp : -1; }
            else cell = tail0 + (ci - n_sel * kp);
        }
    }
    __syncthreads();
    float s = -1e30f;
    if (cell >= 0) {
        const uint4 * kr = (const uint4 *) (kc + ((int64_t) cell * n_kv + g) * D);
        float d = 0.f;
#pragma unroll 8
        for (int i = 0; i < D / 8; ++i) {
            const uint4 w = kr[i];
            const __half2 * hh = (const __half2 *) &w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hh[e]);
                d += f.x * sQ[wave][i * 8 + 2 * e] + f.y * sQ[wave][i * 8 + 2 * e + 1];
            }
        }
        s = d;
    }
    float mx = s;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    const float p = s > -1e29f ? __expf(s - mx) : 0.f;
    float l = p;
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor(l, o, 32);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // V：每 8 格先把读取全部发出再算（p=0 的格子读到的值乘 0）
#pragma unroll
    for (int c8 = 0; c8 < K8_SEG; c8 += 8) {
        uint4 vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int cc = __shfl(cell, c8 + u, 32);
            vv[u] = cc >= 0 ? *(const uint4 *) (vc + ((int64_t) cc * n_kv + g) * D + lane * 8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float pc = __shfl(p, c8 + u, 32);
            const _Float16 * hv = (const _Float16 *) &vv[u];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += pc * (float) hv[e];
        }
    }
    float * po = part + pidx * D + lane * 8;
    *(float4 *) po = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4 *) (po + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) pml[pidx] = make_float2(mx, l);
    } else if (lane == 0) pml[pidx] = make_float2(-1e30f, 0.f);
    // 最后完成的块负责合并本 (token, kv 头) 的 8 个头
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned o = atomicAdd(cnt + t * n_kv + g, 1u);
        s_last = o == (unsigned) nseg - 1;
        if (s_last) cnt[t * n_kv + g] = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    {
        const int64_t base = ((int64_t) t * n_head + h) * nseg;
        float M = -1e30f;
        for (int q = 0; q < nseg; ++q) M = fmaxf(M, __builtin_nontemporal_load(&pml[base + q].x));
        float L = 0.f, o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int q = 0; q < nseg; ++q) {
            const float mq = __builtin_nontemporal_load(&pml[base + q].x), lq = __builtin_nontemporal_load(&pml[base + q].y);
            if (lq == 0.f) continue;
            const float w = __expf(mq - M);
            L += w * lq;
            const float * pp = part + (base + q) * D + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) o8[e] += w * __builtin_nontemporal_load(pp + e);
        }
        const int qd = n_head * D;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane * 8 + e;
            const float ov = (L > 0.f ? o8[e] / L : 0.f) * sigmoidf(qfull[t * 2 * qd + D + h * 2 * D + d]);
            out[t * qd + h * D + d] = ov;
            out16[t * qd + h * D + d] = (_Float16) ov;
        }
    }
}
// 合并：块 = (头, token)，线程 = 维；乘 sigmoid(门)
__global__ void __launch_bounds__(256) k8_attn_merge(const float * __restrict__ part, const float2 * __restrict__ pml, int nseg,
        const float * __restrict__ qfull, float * __restrict__ out, _Float16 * __restrict__ out16, int n_head) {
    constexpr int D = 256;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, qd = n_head * D;
    const int64_t base = ((int64_t) t * n_head + h) * nseg;
    float M = -1e30f;
    for (int s = 0; s < nseg; ++s) M = fmaxf(M, pml[base + s].x);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nseg; ++s) {
        const float2 ml = pml[base + s];
        if (ml.y == 0.f) continue;
        const float w = __expf(ml.x - M);
        L += w * ml.y; o += w * part[(base + s) * D + d];
    }
    o = L > 0.f ? o / L : 0.f;
    const float ov = o * sigmoidf(qfull[t * 2 * qd + D + h * 2 * D + d]);
    out[t * qd + h * D + d] = ov;
    out16[t * qd + h * D + d] = (_Float16) ov;
}

// ---------- 多段合并矩阵乘（T 个 token）----------
constexpr int MVR = 4;   // 多 token 时每波同时算的行数
struct Mv3Seg { const uint8_t * w; int64_t rbytes; int nrows; int type; int epi; float * y; int ldy; float scale; int rpw; };
struct Mv3Group {
    Mv3Seg s[6]; int n; int blk_start[7];
    float * res; const float * inj;               // EPI_HCPOST：res[t*HD + s*NE + row]，inj[t*LOS + s]
    unsigned long long * amax;                    // EPI_ARGMAX：amax[t]
};

typedef _Float16 wmv_v16h __attribute__((ext_vector_type(16)));
typedef float    wmv_v8f  __attribute__((ext_vector_type(8)));
// 多 token 稠密矩阵乘（q4_K，WMMA）：一个块算 16 行 × 最多 16 个 token，8 个波按超级块分摊 K，LDS 归约。
// 权重在寄存器里反量化成 f16 后喂 WMMA，T 个 token 共用一次反量化（逐 token 点积版 T 大时寄存器溢出）。
// 返回本线程负责的 (行 m = tid/16, token n = tid%16) 的结果
template <int T>
__device__ __forceinline__ float wmv_q4k_block(const uint8_t * __restrict__ W, int64_t rb, int row0, int nrows, int K, const _Float16 * __restrict__ x16) {
    __shared__ uint4 wl[8][16 * 9 + 1];   // 每波一份：16 行 × 一个超级块（9 个 16B）；算完复用作归约区
    float (*red)[16][17] = (float (*)[16][17]) &wl[0][0];
    static_assert(sizeof(wl) >= sizeof(float) * 8 * 16 * 17, "归约区放得下");
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, l16 = lane & 15, hi = lane >> 4;
    const int nsb = K / 256, iters = (nsb + 7) / 8;
    const bool tok_ok = l16 < T;
    const _Float16 * xr = x16 + (int64_t) (tok_ok ? l16 : 0) * K;
    wmv_v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
    const h2_t off = {(_Float16) 1024, (_Float16) 1024};
    uint4 * my = wl[wave];
    for (int it = 0; it < iters; ++it) {
        const int sb = it * 8 + wave;
        if (sb < nsb) {
            // 合并读：9 个 lane 读一行连续的 144B
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int idx = lane + 32 * k;
                if (idx < 144) {
                    const int rr = idx / 9, part = idx % 9;
                    my[idx] = ldw16(W + (int64_t) min(row0 + rr, nrows - 1) * rb + (int64_t) sb * 144 + part * 16);
                }
            }
        }
        __syncthreads();
        if (sb < nsb) {
        const uint4 * rowp = my + l16 * 9;
        const uint4 hd = rowp[0];
        const h2_t dd = as_h2(hd.x);
        const float d = (float) dd.x, dm = (float) dd.y;
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            int s1, m1, s2, m2; k_sm_bits(hd.y, hd.z, hd.w, 2 * j2, s1, m1); k_sm_bits(hd.y, hd.z, hd.w, 2 * j2 + 1, s2, m2);
            // 放大 2^10 再转 f16：小权重不落进次正规数（否则 PPL +0.5%），结果最后乘回
            constexpr float SC = 1024.f;
            const _Float16 a1 = (_Float16) (SC * d * s1), b1 = (_Float16) (-SC * dm * m1), a2 = (_Float16) (SC * d * s2), b2 = (_Float16) (-SC * dm * m2);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint4 q = rowp[1 + 2 * j2 + hf];
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                uint32_t al[8], ah[8];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    b4_deq(qw[m] & 0x0F0F0F0Fu, off, h2_t{a1, a1}, h2_t{b1, b1}, al[2 * m], al[2 * m + 1]);
                    b4_deq((qw[m] >> 4) & 0x0F0F0F0Fu, off, h2_t{a2, a2}, h2_t{b2, b2}, ah[2 * m], ah[2 * m + 1]);
                }
                const int k_lo = sb * 256 + 64 * j2 + 16 * hf, k_hi = k_lo + 32;
                uint4 x0 = {0, 0, 0, 0}, x1 = {0, 0, 0, 0}, x2 = {0, 0, 0, 0}, x3 = {0, 0, 0, 0};
                if (tok_ok) { x0 = *(const uint4 *) (xr + k_lo); x1 = *(const uint4 *) (xr + k_lo + 8); x2 = *(const uint4 *) (xr + k_hi); x3 = *(const uint4 *) (xr + k_hi + 8); }
                wmv_v16h A, B;
                __builtin_memcpy(&A, al, 32);
                { uint4 xx[2] = {x0, x1}; __builtin_memcpy(&B, xx, 32); }
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, c);
                __builtin_memcpy(&A, ah, 32);
                { uint4 xx[2] = {x2, x3}; __builtin_memcpy(&B, xx, 32); }
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, c);
            }
        }
        }
        __syncthreads();
    }
    // c[i]：行 2i+hi，token l16
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][2 * i + hi][l16] = c[i];
    __syncthreads();
    const int m = threadIdx.x >> 4, n = threadIdx.x & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w][m][n];
    __syncthreads();
    return v * (1.f / 1024.f);
}

template <int T, int WF = 0>   // WF：整组同一种 k 量化格式时编译期固定（只生成一条路径，省寄存器）；0 为通用
__device__ __forceinline__ void mv_group_body(const Mv3Group & g, const float * __restrict__ x, const _Float16 * __restrict__ x16, int K, const int vblk) {
    __shared__ unsigned long long sbest[8][T];
    int si = 0;
    while (si + 1 < g.n && vblk >= g.blk_start[si + 1]) ++si;
    const Mv3Seg sg = g.s[si];
    const int lblk = vblk - g.blk_start[si];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nsb = K / 256;
    unsigned long long best[T];
#pragma unroll
    for (int t = 0; t < T; ++t) best[t] = 0;
    auto epi = [&](int row, float v, int t) {
        if (sg.epi == EPI_HCPOST) {
#pragma unroll
            for (int s = 0; s < HC; ++s) g.res[(int64_t) t * HD + s * NE + row] += 2.f * sigmoidf(g.inj[t * LOS + s]) * v;
        } else {
            sg.y[(int64_t) t * sg.ldy + row] = v * sg.scale;
            if (sg.epi == EPI_ARGMAX) { const unsigned long long kk = amax_key(v, row); best[t] = kk > best[t] ? kk : best[t]; }
        }
    };
    // 多 token：一个波同时算 MVR 行（主机已把 rpw 设成 MVR），x 读一次给多行用
    if (T > 1 && sg.rpw == MVR && (sg.type == 12 || sg.type == 13 || sg.type == 14 || sg.type == 8)) {
        const uint8_t * rows[MVR]; bool ok[MVR]; int rid[MVR];
#pragma unroll
        for (int k = 0; k < MVR; ++k) { rid[k] = (lblk * MVR + k) * 8 + wave; ok[k] = rid[k] < sg.nrows; rows[k] = sg.w + (int64_t) (ok[k] ? rid[k] : 0) * sg.rbytes; }
        float acc[MVR][T];
        const int bpsb = sg.type == 12 ? 144 : sg.type == 13 ? 176 : sg.type == 8 ? 272 : 210;
        wave_rows_dot_tx<T, MVR>(rows, ok, nsb, bpsb, (const uint4 *) x16, K / 8, acc);
#pragma unroll
        for (int k = 0; k < MVR; ++k)
#pragma unroll
            for (int t = 0; t < T; ++t) { const float v = wave_sum(acc[k][t]); if (lane == 0 && ok[k]) epi(rid[k], v, t); }
    } else
    for (int k = 0; k < sg.rpw; ++k) {
        const int row = (lblk * sg.rpw + k) * 8 + wave;
        if (row >= sg.nrows) break;
        const uint8_t * wr = sg.w + (int64_t) row * sg.rbytes;
        float acc[T];
        if constexpr (WF != 0) wave_row_dot_t<WF, T>(wr, nsb, (const uint4 *) x16, K / 8, acc);
        else
        switch (sg.type) {
            case 12: wave_row_dot_t<12, T>(wr, nsb, (const uint4 *) x16, K / 8, acc); break;
            case 13: wave_row_dot_t<13, T>(wr, nsb, (const uint4 *) x16, K / 8, acc); break;
            case 14: wave_row_dot_t<14, T>(wr, nsb, (const uint4 *) x16, K / 8, acc); break;
            case 8:  wave_row_dot_t<8, T>(wr, nsb, (const uint4 *) x16, K / 8, acc); break;
            case 1: wave_row_dot_h_t<T>(wr, K, x, acc); break;
            default:
#pragma unroll
                for (int t = 0; t < T; ++t) acc[t] = wave_row_dot_f(wr, sg.type, K, x + (int64_t) t * K);
                break;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(acc[t]);
            if (lane == 0) {
                if (sg.epi == EPI_HCPOST) {
#pragma unroll
                    for (int s = 0; s < HC; ++s) g.res[(int64_t) t * HD + s * NE + row] += 2.f * sigmoidf(g.inj[t * LOS + s]) * v;
                } else {
                    sg.y[(int64_t) t * sg.ldy + row] = v * sg.scale;
                    if (sg.epi == EPI_ARGMAX) { const unsigned long long kk = amax_key(v, row); best[t] = kk > best[t] ? kk : best[t]; }
                }
            }
        }
    }
    if (sg.epi == EPI_ARGMAX) {
        if (lane == 0) for (int t = 0; t < T; ++t) sbest[wave][t] = best[t];
        __syncthreads();
        if (threadIdx.x < T) {
            unsigned long long b = 0;
            for (int i = 0; i < 8; ++i) b = sbest[i][threadIdx.x] > b ? sbest[i][threadIdx.x] : b;
            atomicMax(g.amax + threadIdx.x, b);
        }
        __syncthreads();   // 跨步循环里下一轮还要写 sbest
    }
}
// WMMA 专用内核（只含 WMMA 路径，寄存器不被逐 token 点积路径拖高）
template <int T>
__global__ void __launch_bounds__(256) k_wmv(Mv3Group g, const _Float16 * __restrict__ x16, int K) {
    __shared__ unsigned long long kk[16][16];
    int si = 0;
    const int vblk = blockIdx.x;
    while (si + 1 < g.n && vblk >= g.blk_start[si + 1]) ++si;
    const Mv3Seg sg = g.s[si];
    const int row0 = (vblk - g.blk_start[si]) * 16;
    const float v = wmv_q4k_block<T>(sg.w, sg.rbytes, row0, sg.nrows, K, x16);
    const int m = threadIdx.x >> 4, n = threadIdx.x & 15, row = row0 + m;
    const bool ok = n < T && row < sg.nrows;
    if (sg.epi == EPI_ARGMAX) {
        kk[m][n] = ok ? amax_key(v, row) : 0ull;
        if (ok) sg.y[(int64_t) n * sg.ldy + row] = v * sg.scale;
        __syncthreads();
        if (threadIdx.x < T) { unsigned long long b = 0; for (int i = 0; i < 16; ++i) b = kk[i][threadIdx.x] > b ? kk[i][threadIdx.x] : b; atomicMax(g.amax + threadIdx.x, b); }
    } else if (ok) {
        if (sg.epi == EPI_HCPOST) {
#pragma unroll
            for (int s = 0; s < HC; ++s) g.res[(int64_t) n * HD + s * NE + row] += 2.f * sigmoidf(g.inj[n * LOS + s]) * v;
        } else sg.y[(int64_t) n * sg.ldy + row] = v * sg.scale;
    }
}

template <int T, int WF = 0>
__global__ void __launch_bounds__(256) k3_mv_group(Mv3Group g, const float * __restrict__ x, const _Float16 * __restrict__ x16, int K) {
    mv_group_body<T, WF>(g, x, x16, K, blockIdx.x);
}
// 多 token 版：T 份 f16 输入先装进 LDS（动态 T*K*2 字节），块按虚拟块跨步循环，摊薄装载
template <int T>
__global__ void __launch_bounds__(256) k3_mv_group_s(Mv3Group g, const float * __restrict__ x, const _Float16 * __restrict__ x16, int K, int nblk) {
    extern __shared__ uint4 xs_dyn[];
    const uint4 * src = (const uint4 *) x16;
    for (int i = threadIdx.x; i < T * K / 8; i += 256) xs_dyn[i] = src[i];
    __syncthreads();
    for (int vb = blockIdx.x; vb < nblk; vb += gridDim.x) mv_group_body<T>(g, x, (const _Float16 *) xs_dyn, K, vb);
}
__global__ void k3_amax_reset(unsigned long long * a, int T) { if (threadIdx.x < T) a[threadIdx.x] = 0ull; }
__global__ void k3_amax_read(const unsigned long long * a, int32_t * out, int T) {
    if (threadIdx.x < T) out[threadIdx.x] = (int32_t) (0xFFFFFFFFu - (uint32_t) (a[threadIdx.x] & 0xFFFFFFFFu));
}

// ---------- DeltaNet：T 个 token 连续更新，每个 token 后写状态/卷积快照 ----------
struct GdnT {
    const float * qkvz; int qs;          // [T][qs]：conv 通道 + z
    const float * ba; int bs;            // [T][bs]：beta | alpha
    const float * conv_w;
    float * conv_base[TMAX + 1];                     // 槽：[3][conv_ch]，最近 3 步输入（旧→新）
    const float * dt_bias; const float * ssm_a; const float * norm_w;
    float * s_base[TMAX + 1];                        // 槽：[n_v][128][128]，s[h][j][i] = S[i][j]
    const int32_t * slot;                            // 输入槽号（显存）；token t 的结果写到 (slot+1+t)%(TMAX+1)
    float * out; _Float16 * out16;                     // [T][n_v*128]
    int n_k, n_v, conv_ch, T;
    float eps;
    float * S; float * pend;                         // 延迟提交（k4_gdn）：已提交状态一份；待补记录 [TMAX][n_v][257] = k[128] | δ[128] | decay
};

// 一个块 = 一个 v 头，512 线程：线程 (j = tid/4, r = tid%4) 管状态第 j 列的第 r*32..r*32+31 行
__global__ void __launch_bounds__(512) k3_gdn(GdnT a) {
    constexpr int D = 128, RP = 32;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int j = tid >> 2, r = tid & 3, lane = tid & 31, w = tid >> 5;
    const int hk = h % a.n_k;
    const int s0 = *a.slot;
    const float * conv_in = a.conv_base[s0];
    __shared__ float sq[D], sk[D], red[16], red2[16];
    // 卷积：线程 0..383 各管一个通道（q 0..127，k 128..255，v 256..383）
    const int kind = tid >> 7, ci = tid & 127;
    const int cch = kind == 0 ? hk * D + ci : kind == 1 ? a.n_k * D + hk * D + ci : 2 * a.n_k * D + h * D + ci;
    float wc[4] = {0, 0, 0, 0}, win[3] = {0, 0, 0};
    if (kind < 3) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wc[k] = a.conv_w[(int64_t) cch * 4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = conv_in[(int64_t) k * a.conv_ch + cch];
    }
    const bool own = kind == 2 || (kind < 2 && h < a.n_k);
    __shared__ float sv[D];

    const float * Sin = a.s_base[s0] + (int64_t) h * D * D + (int64_t) j * D + r * RP;
    float col[RP];
#pragma unroll
    for (int i = 0; i < RP; i += 4) { const float4 v = *(const float4 *) (Sin + i); col[i] = v.x; col[i + 1] = v.y; col[i + 2] = v.z; col[i + 3] = v.w; }

    for (int t = 0; t < a.T; ++t) {
        const float * qkv = a.qkvz + (int64_t) t * a.qs;
        float xv = 0.f;
        if (kind < 3) {
            const float x = qkv[cch];
            float y = wc[3] * x + wc[0] * win[0] + wc[1] * win[1] + wc[2] * win[2];
            xv = siluf(y);
            win[0] = win[1]; win[1] = win[2]; win[2] = x;
            if (own) {
#pragma unroll
                for (int k = 0; k < 3; ++k) a.conv_base[(s0 + 1 + t) % (TMAX + 1)][(int64_t) k * a.conv_ch + cch] = win[k];
            }
        }
        // q、k 的 L2 范数（波 0..3 是 q，4..7 是 k）
        const float sqv = wave_sum(xv * xv);
        if (lane == 0) red[w] = sqv;
        __syncthreads();
        if (kind == 0) sq[ci] = xv * rsqrtf(red[0] + red[1] + red[2] + red[3] + a.eps);
        else if (kind == 1) sk[ci] = xv * rsqrtf(red[4] + red[5] + red[6] + red[7] + a.eps);
        else if (kind == 2) sv[ci] = xv;
        __syncthreads();
        const float * bat = a.ba + (int64_t) t * a.bs;
        const float beta = sigmoidf(bat[h]);
        const float decay = __expf(softplusf(bat[a.n_v + h] + a.dt_bias[h]) * a.ssm_a[h]);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] *= decay; dot += col[i] * sk[r * RP + i]; }
        dot += __shfl_xor(dot, 1, 32); dot += __shfl_xor(dot, 2, 32);
        const float delta = (sv[j] - dot) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] += sk[r * RP + i] * delta; o += col[i] * sq[r * RP + i]; }
        float * So = a.s_base[(s0 + 1 + t) % (TMAX + 1)] + (int64_t) h * D * D + (int64_t) j * D + r * RP;
#pragma unroll
        for (int i = 0; i < RP; i += 4) *(float4 *) (So + i) = float4{col[i], col[i + 1], col[i + 2], col[i + 3]};
        o += __shfl_xor(o, 1, 32); o += __shfl_xor(o, 2, 32);
        o *= rsqrtf((float) D);
        // 门控 RMSNorm（128 个输出，每 4 个线程同一个值，只算 r==0 的）
        const float oo = wave_sum(r == 0 ? o * o : 0.f);
        if (lane == 0) red2[w] = oo;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += red2[i];
        if (r == 0) {
            const float ov = o * rsqrtf(tot / D + a.eps) * a.norm_w[j] * sigmoidf(qkv[a.conv_ch + h * D + j]);
            a.out[(int64_t) t * a.n_v * D + h * D + j] = ov;
            a.out16[(int64_t) t * a.n_v * D + h * D + j] = (_Float16) ov;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512) k4_gdn(GdnT a) {
    constexpr int D = 128, RP = 32;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int j = tid >> 2, r = tid & 3, lane = tid & 31, w = tid >> 5;
    const int hk = h % a.n_k;
    const int s0 = *a.slot;
    const float * conv_in = a.conv_base[s0];
    __shared__ float sq[D], sk[D], red[16], red2[16];
    // 卷积：线程 0..383 各管一个通道（q 0..127，k 128..255，v 256..383）
    const int kind = tid >> 7, ci = tid & 127;
    const int cch = kind == 0 ? hk * D + ci : kind == 1 ? a.n_k * D + hk * D + ci : 2 * a.n_k * D + h * D + ci;
    float wc[4] = {0, 0, 0, 0}, win[3] = {0, 0, 0};
    if (kind < 3) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wc[k] = a.conv_w[(int64_t) cch * 4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = conv_in[(int64_t) k * a.conv_ch + cch];
    }
    const bool own = kind == 2 || (kind < 2 && h < a.n_k);
    __shared__ float sv[D];

    float * Sc = a.S + (int64_t) h * D * D + (int64_t) j * D + r * RP;
    float col[RP];
#pragma unroll
    for (int i = 0; i < RP; i += 4) { const float4 v = *(const float4 *) (Sc + i); col[i] = v.x; col[i + 1] = v.y; col[i + 2] = v.z; col[i + 3] = v.w; }
    // 先补上一步被接受的 token：S ← decay·S + k⊗δ（运算顺序与逐 token 更新一致，结果逐位相同）
    const int np = a.slot[1];
    for (int p = 0; p < np; ++p) {
        const float * P = a.pend + ((int64_t) p * a.n_v + h) * 257;
        const float dec = P[256], dj = P[128 + j];
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] = __fmul_rn(col[i], dec); col[i] = __fmaf_rn(P[r * RP + i], dj, col[i]); }
    }
    if (np > 0) {
#pragma unroll
        for (int i = 0; i < RP; i += 4) *(float4 *) (Sc + i) = float4{col[i], col[i + 1], col[i + 2], col[i + 3]};
    }
    __syncthreads();   // 本块读完旧记录再覆盖

    for (int t = 0; t < a.T; ++t) {
        const float * qkv = a.qkvz + (int64_t) t * a.qs;
        float xv = 0.f;
        if (kind < 3) {
            const float x = qkv[cch];
            float y = wc[3] * x + wc[0] * win[0] + wc[1] * win[1] + wc[2] * win[2];
            xv = siluf(y);
            win[0] = win[1]; win[1] = win[2]; win[2] = x;
            if (own) {
#pragma unroll
                for (int k = 0; k < 3; ++k) a.conv_base[(s0 + 1 + t) % (TMAX + 1)][(int64_t) k * a.conv_ch + cch] = win[k];
            }
        }
        // q、k 的 L2 范数（波 0..3 是 q，4..7 是 k）
        const float sqv = wave_sum(xv * xv);
        if (lane == 0) red[w] = sqv;
        __syncthreads();
        if (kind == 0) sq[ci] = xv * rsqrtf(red[0] + red[1] + red[2] + red[3] + a.eps);
        else if (kind == 1) sk[ci] = xv * rsqrtf(red[4] + red[5] + red[6] + red[7] + a.eps);
        else if (kind == 2) sv[ci] = xv;
        __syncthreads();
        const float * bat = a.ba + (int64_t) t * a.bs;
        const float beta = sigmoidf(bat[h]);
        const float decay = __expf(softplusf(bat[a.n_v + h] + a.dt_bias[h]) * a.ssm_a[h]);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] *= decay; dot += col[i] * sk[r * RP + i]; }
        dot += __shfl_xor(dot, 1, 32); dot += __shfl_xor(dot, 2, 32);
        const float delta = (sv[j] - dot) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] += sk[r * RP + i] * delta; o += col[i] * sq[r * RP + i]; }
        {   // 记下本 token 的 k、δ、decay，留待提交时补到状态上
            float * P = a.pend + ((int64_t) t * a.n_v + h) * 257;
            if (kind == 1) P[ci] = sk[ci];
            if (r == 0) P[128 + j] = delta;
            if (tid == 0) P[256] = decay;
        }
        o += __shfl_xor(o, 1, 32); o += __shfl_xor(o, 2, 32);
        o *= rsqrtf((float) D);
        // 门控 RMSNorm（128 个输出，每 4 个线程同一个值，只算 r==0 的）
        const float oo = wave_sum(r == 0 ? o * o : 0.f);
        if (lane == 0) red2[w] = oo;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += red2[i];
        if (r == 0) {
            const float ov = o * rsqrtf(tot / D + a.eps) * a.norm_w[j] * sigmoidf(qkv[a.conv_ch + h * D + j]);
            a.out[(int64_t) t * a.n_v * D + h * D + j] = ov;
            a.out16[(int64_t) t * a.n_v * D + h * D + j] = (_Float16) ov;
        }
        __syncthreads();
    }
}


// v8：NR 个线程分一列（NR=8 → 1024 线程，每线程 16 行），提高访存并行度
template <int NR>
__global__ void __launch_bounds__(128 * NR) k8_gdn(GdnT a) {
    constexpr int D = 128, RP = D / NR, NW = 4 * NR;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int j = tid / NR, r = tid % NR, lane = tid & 31, w = tid >> 5;
    const int hk = h % a.n_k;
    const int s0 = *a.slot;
    const float * conv_in = a.conv_base[s0];
    __shared__ float sq[D], sk[D], red[NW], red2[NW];
    // 卷积：线程 0..383 各管一个通道（q 0..127，k 128..255，v 256..383）
    const int kind = tid >> 7, ci = tid & 127;
    const int cch = kind == 0 ? hk * D + ci : kind == 1 ? a.n_k * D + hk * D + ci : 2 * a.n_k * D + h * D + ci;
    float wc[4] = {0, 0, 0, 0}, win[3] = {0, 0, 0};
    if (kind < 3) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wc[k] = a.conv_w[(int64_t) cch * 4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = conv_in[(int64_t) k * a.conv_ch + cch];
    }
    const bool own = kind < 3 && (kind == 2 || (kind < 2 && h < a.n_k));
    __shared__ float sv[D];

    const float * Sin = a.s_base[s0] + (int64_t) h * D * D + (int64_t) j * D + r * RP;
    float col[RP];
#pragma unroll
    for (int i = 0; i < RP; i += 4) { const float4 v = *(const float4 *) (Sin + i); col[i] = v.x; col[i + 1] = v.y; col[i + 2] = v.z; col[i + 3] = v.w; }

    for (int t = 0; t < a.T; ++t) {
        const float * qkv = a.qkvz + (int64_t) t * a.qs;
        float xv = 0.f;
        if (kind < 3) {
            const float x = qkv[cch];
            float y = wc[3] * x + wc[0] * win[0] + wc[1] * win[1] + wc[2] * win[2];
            xv = siluf(y);
            win[0] = win[1]; win[1] = win[2]; win[2] = x;
            if (own) {
#pragma unroll
                for (int k = 0; k < 3; ++k) a.conv_base[(s0 + 1 + t) % (TMAX + 1)][(int64_t) k * a.conv_ch + cch] = win[k];
            }
        }
        // q、k 的 L2 范数（波 0..3 是 q，4..7 是 k）
        const float sqv = wave_sum(xv * xv);
        if (lane == 0) red[w] = sqv;
        __syncthreads();
        if (kind == 0) sq[ci] = xv * rsqrtf(red[0] + red[1] + red[2] + red[3] + a.eps);
        else if (kind == 1) sk[ci] = xv * rsqrtf(red[4] + red[5] + red[6] + red[7] + a.eps);
        else if (kind == 2) sv[ci] = xv;
        __syncthreads();
        const float * bat = a.ba + (int64_t) t * a.bs;
        const float beta = sigmoidf(bat[h]);
        const float decay = __expf(softplusf(bat[a.n_v + h] + a.dt_bias[h]) * a.ssm_a[h]);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] *= decay; dot += col[i] * sk[r * RP + i]; }
        for (int o_ = 1; o_ < NR; o_ <<= 1) dot += __shfl_xor(dot, o_, 32);
        const float delta = (sv[j] - dot) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) { col[i] += sk[r * RP + i] * delta; o += col[i] * sq[r * RP + i]; }
        float * So = a.s_base[(s0 + 1 + t) % (TMAX + 1)] + (int64_t) h * D * D + (int64_t) j * D + r * RP;
#pragma unroll
        for (int i = 0; i < RP; i += 4) *(float4 *) (So + i) = float4{col[i], col[i + 1], col[i + 2], col[i + 3]};
        for (int o_ = 1; o_ < NR; o_ <<= 1) o += __shfl_xor(o, o_, 32);
        o *= rsqrtf((float) D);
        // 门控 RMSNorm（128 个输出，每 4 个线程同一个值，只算 r==0 的）
        const float oo = wave_sum(r == 0 ? o * o : 0.f);
        if (lane == 0) red2[w] = oo;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i) tot += red2[i];
        if (r == 0) {
            const float ov = o * rsqrtf(tot / D + a.eps) * a.norm_w[j] * sigmoidf(qkv[a.conv_ch + h * D + j]);
            a.out[(int64_t) t * a.n_v * D + h * D + j] = ov;
            a.out16[(int64_t) t * a.n_v * D + h * D + j] = (_Float16) ov;
        }
        __syncthreads();
    }
}

// ---------- MoE：T 个 token 的路由 + 专家并集（256 线程全并行）----------
// logits 非空时：softmax → 排名 < 8 的入选 → 归一化；否则直接用 ids_in。
// 输出：ids[t][k]、wts[t][k]、并集 uexp[nu]、uslot[u][t]（专家 u 在 token t 前 8 里的序号，没有为 -1）
template <int T>
__device__ __forceinline__ int route_union(const float * __restrict__ logits, const int32_t * __restrict__ ids_in,
        int32_t (*ids)[8], float (*wts)[8], int * uexp, int8_t (*uslot)[T]) {
    __shared__ int mask[256];
    __shared__ int8_t slotof[T][256];
    __shared__ float pv[256];
    __shared__ float red[8];
    __shared__ int wtot[8];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    mask[e] = 0;
#pragma unroll
    for (int t = 0; t < T; ++t) slotof[t][e] = -1;
    for (int t = 0; t < T; ++t) {
        if (logits) {
            const float v = logits[t * 256 + e];
            float mx = v;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            if (lane == 0) red[w] = mx;
            __syncthreads();
            mx = red[0]; for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
            __syncthreads();
            const float ex = __expf(v - mx);
            float s = ex;
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
            if (lane == 0) red[w] = s;
            __syncthreads();
            s = 0.f; for (int i = 0; i < 8; ++i) s += red[i];
            const float p = ex / s;
            pv[e] = p;
            __syncthreads();
            int rank = 0;
            for (int j = 0; j < 256; ++j) { const float q = pv[j]; rank += (q > p) || (q == p && j < e); }
            if (rank < 8) { ids[t][rank] = e; wts[t][rank] = p; }
            __syncthreads();
            if (e == 0) {
                float sum = 0.f; for (int k = 0; k < 8; ++k) sum += wts[t][k];
                sum = fmaxf(sum, 6.103515625e-5f);
                for (int k = 0; k < 8; ++k) wts[t][k] /= sum;
            }
        } else if (e < 8) {
            ids[t][e] = ids_in[t * 8 + e];
        }
        __syncthreads();
        if (e < 8) { const int ex = ids[t][e]; atomicOr(&mask[ex], 1 << t); slotof[t][ex] = (int8_t) e; }
    }
    __syncthreads();
    const bool has = mask[e] != 0;
    const uint32_t bal = (uint32_t) __ballot(has);
    const int before = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wtot[w] = __popc(bal);
    __syncthreads();
    int off = 0, nu = 0;
    for (int i = 0; i < 8; ++i) { if (i < w) off += wtot[i]; nu += wtot[i]; }
    if (has) {
        const int u = off + before;
        uexp[u] = e;
#pragma unroll
        for (int t = 0; t < T; ++t) uslot[u][t] = slotof[t][e];
    }
    __syncthreads();
    return nu;
}


// 路由结果（显存）：ids[T][8]、wts[T][8]、并集 uexp[32]、uslot[32][TMAX]、nu
struct MoeRoute { int32_t ids[TMAX][8]; float wts[TMAX][8]; int32_t uexp[8 * TMAX]; int8_t uslot[8 * TMAX][TMAX]; int32_t nu; };
template <int T>
__device__ __forceinline__ void k3_route_body(const float * __restrict__ logits, MoeRoute * __restrict__ out,
        const float * __restrict__ gs, const float * __restrict__ us, const float * __restrict__ sg, _Float16 * __restrict__ h16, int ff, const int bx) {
    __shared__ int32_t ids[T][8];
    __shared__ int mask[256];
    __shared__ int8_t slotof[T][256];
    __shared__ int wtot[8];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    mask[e] = 0;
#pragma unroll
    for (int t = 0; t < T; ++t) slotof[t][e] = -1;
    // 共享专家输入（与路由无关，先发出去）
    const int HS = 9 * ff;
    for (int i = e; i < T * ff; i += 256) {
        const int t = i / ff, c = i % ff;
        h16[t * HS + 8 * ff + c] = (_Float16) (siluf(gs[t * ff + c]) * us[t * ff + c] * sigmoidf(sg[t]));
    }
    // 波 t 负责 token t：每 lane 8 个 logit，softmax，8 轮波内取最大
    for (int t = w; t < T; t += 8) {   // 波 w 管 token w、w+8
        float v[8];
        const float4 a0 = *(const float4 *) (logits + t * 256 + lane * 8), a1 = *(const float4 *) (logits + t * 256 + lane * 8 + 4);
        v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w; v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
        float mx = v[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, v[k]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { v[k] = __expf(v[k] - mx); s += v[k]; }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
        const float inv = 1.f / s;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= inv;
        float sel_w[8]; int sel_i[8]; float sum = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float bv = -1.f; int bi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) if (v[k] > bv) { bv = v[k]; bi = lane * 8 + k; }
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor(bv, o, 32); const int i2 = __shfl_xor(bi, o, 32);
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
            }
            if ((bi >> 3) == lane) {
#pragma unroll
                for (int k = 0; k < 8; ++k) if ((bi & 7) == k) v[k] = -2.f;
            }
            sel_w[r] = bv; sel_i[r] = bi; sum += bv;
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        if (lane < 8) {
            float ww = sel_w[0]; int ii = sel_i[0];
#pragma unroll
            for (int r = 1; r < 8; ++r) if (lane == r) { ww = sel_w[r]; ii = sel_i[r]; }
            ids[t][lane] = ii;
            out->ids[t][lane] = ii; out->wts[t][lane] = ww / sum;
        }
    }
    __syncthreads();
    if (e < 8 * T) { const int t = e / 8, k = e % 8, ex = ids[t][k]; atomicOr(&mask[ex], 1 << t); slotof[t][ex] = (int8_t) k; }
    __syncthreads();
    const bool has = mask[e] != 0;
    const uint32_t bal = (uint32_t) __ballot(has);
    const int before = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wtot[w] = __popc(bal);
    __syncthreads();
    int off = 0, nu = 0;
    for (int i = 0; i < 8; ++i) { if (i < w) off += wtot[i]; nu += wtot[i]; }
    if (has) {
        const int u = off + before;
        out->uexp[u] = e;
#pragma unroll
        for (int t = 0; t < T; ++t) out->uslot[u][t] = slotof[t][e];
    }
    if (e == 0) out->nu = nu;
}
template <int T>
__global__ void __launch_bounds__(256) k3_route(const float * __restrict__ logits, MoeRoute * __restrict__ out,
        const float * __restrict__ gs, const float * __restrict__ us, const float * __restrict__ sg, _Float16 * __restrict__ h16, int ff) {
    k3_route_body<T>(logits, out, gs, us, sg, h16, ff, 0);
}

template <int T>
__global__ void __launch_bounds__(256) k3_moe_gu(const MoeRoute * __restrict__ rt, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const _Float16 * __restrict__ x16, _Float16 * __restrict__ h16) {
    __shared__ int uexp[8 * T];
    __shared__ int8_t uslot[8 * T][T];
    __shared__ float wts[T][8];
    const int nu = rt->nu;
    if (threadIdx.x < nu) { uexp[threadIdx.x] = rt->uexp[threadIdx.x]; for (int t = 0; t < T; ++t) uslot[threadIdx.x][t] = rt->uslot[threadIdx.x][t]; }
    if (threadIdx.x < 8 * T) wts[threadIdx.x / 8][threadIdx.x % 8] = rt->wts[threadIdx.x / 8][threadIdx.x % 8];
    __syncthreads();
    const int HS = 9 * ff;
    // 波 0..3 算 gate、波 4..7 算 up（同一组 4 个 j），经 LDS 合并；寄存器只要一行的量
    __shared__ float gsh[4][T];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = wave >> 2, wq = wave & 3;
    const int nq = nu * ff;
    const int iters = (nq + gridDim.x * 4 - 1) / (gridDim.x * 4);
    for (int it = 0; it < iters; ++it) {
        const int q = (it * gridDim.x + blockIdx.x) * 4 + wq;
        float v[T];
        if (q < nq) {
            const int u = q / ff, j = q % ff;
            const int64_t row = (int64_t) uexp[u] * ff + j;
            unsigned m = 0;
#pragma unroll
            for (int t = 0; t < T; ++t) m |= (uslot[u][t] >= 0 ? 1u : 0u) << t;
            wave_row_dot_tmx<T>((half ? Wu : Wg) + row * rbytes, NE / 256, (int) (rbytes / (NE / 256)), (const uint4 *) x16, NE / 8, m, v);
#pragma unroll
            for (int t = 0; t < T; ++t) v[t] = wave_sum(v[t]);
            if (half == 0 && lane == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) gsh[wq][t] = v[t];
            }
        }
        __syncthreads();
        if (q < nq && half == 1 && lane < T) {
            const int u = q / ff, j = q % ff;
            float up = v[0];
#pragma unroll
            for (int t = 1; t < T; ++t) if (lane == t) up = v[t];
            const int k = uslot[u][lane];
            if (k >= 0) h16[lane * HS + k * ff + j] = (_Float16) (wts[lane][k] * siluf(gsh[wq][lane]) * up);
        }
        __syncthreads();
    }
}





// ---------- 「最后一个块收尾」：所有块写完后，最后到达的块再做一段串行小活（不要求块全部常驻）----------
__device__ __forceinline__ bool last_block(unsigned * cnt) {
    __shared__ bool am;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned a = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        am = a == gridDim.x - 1;
        if (am) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (am) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return am;
}
// gate/up + 最后一块算激活
template <int T>
__global__ void __launch_bounds__(256) k10_moe_gu(const MoeRoute * __restrict__ rt, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const _Float16 * __restrict__ x16, float * __restrict__ gu, _Float16 * __restrict__ h16, unsigned * cnt) {
    k6_moe_gu_body<T>(rt, Wg, Wu, rbytes, ff, x16, gu, blockIdx.x, gridDim.x);
    if (last_block(cnt)) k6_moe_act_body<T>(rt, gu, ff, h16, 0, 1);
}
// 路由矩阵乘 + 最后一块做路由
template <int T>
__global__ void __launch_bounds__(256) k10_mv_route(Mv3Group g, const float * __restrict__ x, const _Float16 * __restrict__ x16, int K, unsigned * cnt,
        const float * __restrict__ logits, MoeRoute * __restrict__ out, const float * __restrict__ gs, const float * __restrict__ us, const float * __restrict__ sg, _Float16 * __restrict__ h16, int ff) {
    mv_group_body<T>(g, x, x16, K, blockIdx.x);
    if (last_block(cnt)) k3_route_body<T>(logits, out, gs, us, sg, h16, ff, 0);
}

// ---------- MoE down（拆行版）：每行由 S 个波分摊并集专家，块内 LDS 合并 ----------
template <int T, int S>
__global__ void __launch_bounds__(256) k9_moe_down(const uint8_t * __restrict__ Wd, int64_t rbd, const MoeRoute * __restrict__ rt, const _Float16 * __restrict__ h16, int ff,
        const uint8_t * __restrict__ Wsh, int64_t rbs, float * __restrict__ res, const float * __restrict__ inj) {
    __shared__ int uexp[8 * T];
    __shared__ int8_t uslot[8 * T][T];
    __shared__ float part[8][T];
    const int nu = rt->nu;
    if (threadIdx.x < nu) { uexp[threadIdx.x] = rt->uexp[threadIdx.x]; for (int t = 0; t < T; ++t) uslot[threadIdx.x][t] = rt->uslot[threadIdx.x][t]; }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, grp = lane >> 3;
    const int h = wave % S, row = blockIdx.x * (8 / S) + wave / S;
    const int nsb_e = ff / 256, HS8 = 9 * ff / 8;
    const int LE = nu * nsb_e, L = LE + nsb_e;
    const uint4 * hx = (const uint4 *) h16;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    if (row < NE) {
        constexpr int PF = 3;
        for (int i0 = grp + 4 * h; i0 < L; i0 += 4 * S * PF) {
            Q2<14>::Pre p[PF];
#pragma unroll
            for (int q = 0; q < PF; ++q) { const int i = i0 + 4 * S * q; if (i < LE) {
                const int u = i / nsb_e, k = i % nsb_e;
                p[q] = Q2<14>::load(Wd + ((int64_t) uexp[u] * NE + row) * rbd + (int64_t) k * Q2<14>::bytes, l8); } }
#pragma unroll
            for (int q = 0; q < PF; ++q) { const int i = i0 + 4 * S * q; if (i < LE) {
                const int u = i / nsb_e, k = i % nsb_e;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int s = uslot[u][t];
                    if (s >= 0) acc[t] += Q2<14>::dot(p[q], l8, XSb{hx + t * HS8 + (s * ff + k * 256) / 8, nullptr});
                } } else if (i < L) {
                const int k = i - LE;
                const auto ps = Q2<12>::load(Wsh + (int64_t) row * rbs + (int64_t) k * Q2<12>::bytes, l8);
#pragma unroll
                for (int t = 0; t < T; ++t) acc[t] += Q2<12>::dot(ps, l8, XSb{hx + t * HS8 + (8 * ff + k * 256) / 8, nullptr});
            } }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) { const float v = wave_sum(acc[t]); if (lane == 0) part[wave][t] = v; }
    __syncthreads();
    if (h == 0 && lane < T && row < NE) {
        float v = 0.f;
        for (int k = 0; k < S; ++k) v += part[wave + k][lane];
#pragma unroll
        for (int s = 0; s < HC; ++s) res[(int64_t) lane * HD + s * NE + row] += 2.f * sigmoidf(inj[lane * LOS + s]) * v;
    }
}

// ---------- MoE gate/up（成对版）：一个波算同一 (u,j) 的 gate 行和 up 行，直接写激活 h16，省掉 act 内核 ----------
template <int T>
__global__ void __launch_bounds__(256) k8_moe_gu(const MoeRoute * __restrict__ rt, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const _Float16 * __restrict__ x16, _Float16 * __restrict__ h16) {
    __shared__ int uexp[8 * T];
    __shared__ int8_t uslot[8 * T][T];
    __shared__ float wts[T][8];
    const int nu = rt->nu;
    if (threadIdx.x < nu) { uexp[threadIdx.x] = rt->uexp[threadIdx.x]; for (int t = 0; t < T; ++t) uslot[threadIdx.x][t] = rt->uslot[threadIdx.x][t]; }
    if (threadIdx.x < 8 * T) wts[threadIdx.x / 8][threadIdx.x % 8] = rt->wts[threadIdx.x / 8][threadIdx.x % 8];
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, g4 = lane >> 3;
    const int HS = 9 * ff, nq = nu * ff;
    const uint4 * xh = (const uint4 *) x16;
    for (int q = blockIdx.x * 8 + wave; q < nq; q += gridDim.x * 8) {
        const int u = q / ff, j = q % ff;
        const int64_t off = ((int64_t) uexp[u] * ff + j) * rbytes;
        Q2<13>::Pre pg[2], pu[2];
        pg[0] = Q2<13>::load(Wg + off + g4 * 176, l8); pg[1] = Q2<13>::load(Wg + off + (g4 + 4) * 176, l8);
        pu[0] = Q2<13>::load(Wu + off + g4 * 176, l8); pu[1] = Q2<13>::load(Wu + off + (g4 + 4) * 176, l8);
        float gv[T], uv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 * x = xh + t * (NE / 8);
            gv[t] = wave_sum(Q2<13>::dot(pg[0], l8, XSb{x + g4 * 32, nullptr}) + Q2<13>::dot(pg[1], l8, XSb{x + (g4 + 4) * 32, nullptr}));
            uv[t] = wave_sum(Q2<13>::dot(pu[0], l8, XSb{x + g4 * 32, nullptr}) + Q2<13>::dot(pu[1], l8, XSb{x + (g4 + 4) * 32, nullptr}));
        }
        if (lane < T) {
            float g = gv[0], up = uv[0];
#pragma unroll
            for (int t = 1; t < T; ++t) if (lane == t) { g = gv[t]; up = uv[t]; }
            const int k = uslot[u][lane];
            if (k >= 0) h16[lane * HS + k * ff + j] = (_Float16) (wts[lane][k] * siluf(g) * up);
        }
    }
}

// ---------- MoE gate/up（无同步版）：gate 行、up 行平铺到所有波，结果写 gu[(half*32+u)*ff+j][t] ----------
template <int T, bool STAGE = false>
__device__ __forceinline__ void k6_moe_gu_body(const MoeRoute * __restrict__ rt, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const _Float16 * __restrict__ x16, float * __restrict__ gu, const int bx, const int gx) {
    __shared__ int uexp[8 * T];
    __shared__ unsigned umask[8 * T];   // 并集专家 u 被哪些 token 选中
    __shared__ uint4 xs[STAGE && T > 1 ? T * NE / 8 : 1];
    const int nu = rt->nu;
    if (threadIdx.x < nu) {
        uexp[threadIdx.x] = rt->uexp[threadIdx.x];
        unsigned m = 0;
#pragma unroll
        for (int t = 0; t < T; ++t) m |= (rt->uslot[threadIdx.x][t] >= 0 ? 1u : 0u) << t;
        umask[threadIdx.x] = m;
    }
    if constexpr (STAGE && T > 1) { for (int i = threadIdx.x; i < T * NE / 8; i += 256) xs[i] = ((const uint4 *) x16)[i]; x16 = (const _Float16 *) xs; }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = 2 * nu * ff;
    for (int q = bx * 8 + wave; q < nq; q += gx * 8) {
        const int half = q & 1, r = q >> 1, u = r / ff, j = r % ff;
        const int64_t row = (int64_t) uexp[u] * ff + j;
        float v[T];
        if (T > 1) wave_row_dot_tmx<T>((half ? Wu : Wg) + row * rbytes, NE / 256, (int) (rbytes / (NE / 256)), (const uint4 *) x16, NE / 8, umask[u], v);
        else wave_row_dot_tx<T>((half ? Wu : Wg) + row * rbytes, NE / 256, (int) (rbytes / (NE / 256)), (const uint4 *) x16, NE / 8, v);
#pragma unroll
        for (int t = 0; t < T; ++t) v[t] = wave_sum(v[t]);
        if (lane < T) {
            float o = v[0];
#pragma unroll
            for (int t = 1; t < T; ++t) if (lane == t) o = v[t];
            gu[((half * 8 * TMAX + u) * ff + j) * TMAX + lane] = o;
        }
    }
}
template <int T>
__global__ void __launch_bounds__(256) k6_moe_gu(const MoeRoute * __restrict__ rt, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const _Float16 * __restrict__ x16, float * __restrict__ gu) {
    k6_moe_gu_body<T>(rt, Wg, Wu, rbytes, ff, x16, gu, blockIdx.x, gridDim.x);
}
// 激活：h16[t][k*ff+j] = w[t][k]·silu(g)·u
template <int T>
__device__ __forceinline__ void k6_moe_act_body(const MoeRoute * __restrict__ rt, const float * __restrict__ gu, int ff, _Float16 * __restrict__ h16, const int bx, const int gx) {
    const int HS = 9 * ff;
    const int nu = rt->nu;
    for (int i = bx * 256 + threadIdx.x; i < nu * ff; i += gx * 256) {
        const int u = i / ff, j = i % ff;
        float gg[T], uu[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { gg[t] = gu[(int64_t) i * TMAX + t]; uu[t] = gu[(int64_t) (8 * TMAX * ff + i) * TMAX + t]; }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int k = rt->uslot[u][t];
            if (k >= 0) h16[t * HS + k * ff + j] = (_Float16) (rt->wts[t][k] * siluf(gg[t]) * uu[t]);
        }
    }
}
template <int T>
__global__ void __launch_bounds__(256) k6_moe_act(const MoeRoute * __restrict__ rt, const float * __restrict__ gu, int ff, _Float16 * __restrict__ h16) {
    k6_moe_act_body<T>(rt, gu, ff, h16, blockIdx.x, gridDim.x);
}

template <int T>
__device__ __forceinline__ void k3_moe_down_body(const uint8_t * __restrict__ Wd, int64_t rbd, const MoeRoute * __restrict__ rt, const _Float16 * __restrict__ h16, int ff,
        const uint8_t * __restrict__ Wsh, int64_t rbs, float * __restrict__ res, const float * __restrict__ inj, const int bx, const int gx, const int t0 = 0) {
#if HON6_DBG_MDOLD
    __shared__ int uexp[8 * T];
    __shared__ int8_t uslot[8 * T][T];
#else
    __shared__ int uexp[8 * TMAX];        // 分批时并集是全部 token 的，按 TMAX 定尺寸
    __shared__ int8_t uslot[8 * TMAX][T];
#endif
    const int nu = rt->nu;
    __shared__ bool uuse[8 * TMAX];   // 分批时：本批 token 有没有选这个专家（没选的跳过，不读权重）
    if (threadIdx.x < nu) {
        uexp[threadIdx.x] = rt->uexp[threadIdx.x]; bool any = false;
        for (int t = 0; t < T; ++t) { uslot[threadIdx.x][t] = rt->uslot[threadIdx.x][t0 + t]; any = any || rt->uslot[threadIdx.x][t0 + t] >= 0; }
        uuse[threadIdx.x] = any;
    }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l8 = lane & 7, grp = lane >> 3;
    const int nsb_e = ff / 256, HS8 = 9 * ff / 8;
    const int L = nu * nsb_e + nsb_e;      // 并集专家的超级块 + 共享专家的超级块
    const uint4 * hx = (const uint4 *) h16;
    for (int row = bx * 8 + wave; row < NE; row += gx * 8) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        constexpr int PF = 3;
        const int LE = nu * nsb_e;
        q2_dispatch((int) (rbd / nsb_e), [&](auto Q) {
        using QW = decltype(Q);
        for (int i0 = grp; i0 < LE; i0 += 4 * PF) {
            typename QW::Pre p[PF];
#pragma unroll
            for (int q = 0; q < PF; ++q) { const int i = i0 + 4 * q; if (i < LE && uuse[i / nsb_e]) {
                const int u = i / nsb_e, k = i % nsb_e;
                p[q] = QW::load(Wd + ((int64_t) uexp[u] * NE + row) * rbd + (int64_t) k * QW::bytes, l8); } }
#pragma unroll
            for (int q = 0; q < PF; ++q) { const int i = i0 + 4 * q; if (i < LE && uuse[i / nsb_e]) {
                const int u = i / nsb_e, k = i % nsb_e;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int s = uslot[u][t];
                    if (s >= 0) acc[t] += QW::dot(p[q], l8, XSb{hx + t * HS8 + (s * ff + k * 256) / 8, nullptr});
                } } }
        }
        });
        q2_dispatch((int) (rbs / nsb_e), [&](auto Q) {
        using QW = decltype(Q);
        for (int k = grp; k < nsb_e; k += 4) {
            const auto p = QW::load(Wsh + (int64_t) row * rbs + (int64_t) k * QW::bytes, l8);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += QW::dot(p, l8, XSb{hx + t * HS8 + (8 * ff + k * 256) / 8, nullptr});
        }
        });
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(acc[t]);
            if (lane == 0) {
#pragma unroll
                for (int s = 0; s < HC; ++s) res[(int64_t) t * HD + s * NE + row] += 2.f * sigmoidf(inj[t * LOS + s]) * v;
            }
        }
    }
}
template <int T>
__global__ void __launch_bounds__(256) k3_moe_down(const uint8_t * __restrict__ Wd, int64_t rbd, const MoeRoute * __restrict__ rt, const _Float16 * __restrict__ h16, int ff,
        const uint8_t * __restrict__ Wsh, int64_t rbs, float * __restrict__ res, const float * __restrict__ inj, int t0 = 0) {
    k3_moe_down_body<T>(Wd, rbd, rt, h16, ff, Wsh, rbs, res, inj, blockIdx.x, gridDim.x, t0);
}

// ---------- MTP 输入：x16[t][s] = f16(concat(rmsnorm(e_t)*enorm, (rmsnorm(h_t 整体)*hnorm)[s])) ----------
__global__ void __launch_bounds__(256) k3_mtp_in(const float * __restrict__ e, const float * __restrict__ h, const float * __restrict__ enorm, const float * __restrict__ hnorm,
        _Float16 * __restrict__ x16, float eps) {
    const int t = blockIdx.x;
    __shared__ float sh[32];
    const float * et = e + (int64_t) t * NE, * ht = h + (int64_t) t * HD;
    float se = 0.f, shh = 0.f;
    for (int i = threadIdx.x; i < NE; i += 256) se += et[i] * et[i];
    for (int i = threadIdx.x; i < HD; i += 256) shh += ht[i] * ht[i];
    se = block_sum(se, sh);
    __syncthreads();
    shh = block_sum(shh, sh);
    const float re = rsqrtf(se / NE + eps), rh = rsqrtf(shh / HD + eps);
    _Float16 * xt = x16 + (int64_t) t * HC * 2 * NE;
    for (int i = threadIdx.x; i < NE; i += 256) {
        const _Float16 ev = (_Float16) (et[i] * re * enorm[i]);
#pragma unroll
        for (int s = 0; s < HC; ++s) { xt[s * 2 * NE + i] = ev; xt[s * 2 * NE + NE + i] = (_Float16) (ht[s * NE + i] * rh * hnorm[s * NE + i]); }
    }
}

// ---------- 预取：用普通读把一批权重读进 Infinity Cache（消费方用非临时读，不会挤掉它们）----------
struct PrefList { const uint8_t * p[24]; int64_t n[24]; int cnt; };
__global__ void __launch_bounds__(256) k_prefetch(PrefList pl, int * sink) {
    uint32_t a = 0;
    for (int r = 0; r < pl.cnt; ++r) {
        const uint4 * p = (const uint4 *) pl.p[r];
        const int64_t n = pl.n[r] / 16;
        const int64_t stride = (int64_t) gridDim.x * 256;
        for (int64_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += 4 * stride) {
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) v[u] = i + u * stride < n ? p[i + u * stride] : uint4{0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 4; ++u) a ^= v[u].x ^ v[u].w;
        }
    }
    if (a == 0x9e3779b9u) *sink = (int) a;
}

} // namespace hon6
