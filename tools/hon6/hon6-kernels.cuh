// hon6：生成路径的各类小算子（v0：先求正确，后续再融合）
#pragma once
#include "hon6-matvec.cuh"

namespace hon6 {

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// 块内求和（256 线程）
__device__ __forceinline__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    const int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}

// q4_K 一行反量化（词嵌入），写成 n_copy 份
__global__ void k_embed_q4K(const uint8_t * __restrict__ tab, int64_t row_bytes, const int32_t * __restrict__ tok, int n, float * __restrict__ out, int n_copy) {
    const uint8_t * row = tab + (int64_t) tok[blockIdx.x] * row_bytes;
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const uint8_t * blk = row + (e / 256) * 144;
        const int r = e % 256, j = r / 64, hi = (r % 64) / 32, l = r % 32;
        int sc, m; k_scale_min(2 * j + hi, blk + 4, sc, m);
        const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
        const int q = blk[16 + 32 * j + l];
        const float v = d * sc * (hi ? (q >> 4) : (q & 0xF)) - dmin * m;
        for (int c = 0; c < n_copy; ++c) out[((int64_t) blockIdx.x * n_copy + c) * n + e] = v;
    }
}

// q8_0 一行反量化（词嵌入）：每 32 个一块 = d(f16) + 32 个 int8
__global__ void k_embed_q80(const uint8_t * __restrict__ tab, int64_t row_bytes, const int32_t * __restrict__ tok, int n, float * __restrict__ out, int n_copy) {
    const uint8_t * row = tab + (int64_t) tok[blockIdx.x] * row_bytes;
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const uint8_t * blk = row + (e / 32) * 34;
        const float v = h2f(*(const uint16_t *) blk) * (float) (int8_t) blk[2 + e % 32];
        for (int c = 0; c < n_copy; ++c) out[((int64_t) blockIdx.x * n_copy + c) * n + e] = v;
    }
}

// iq4_nl 一行反量化（词嵌入）：每 32 个一块 = d(f16) + 16B 半字节，低半字节是前 16 个
__global__ void k_embed_iq4nl(const uint8_t * __restrict__ tab, int64_t row_bytes, const int32_t * __restrict__ tok, int n, float * __restrict__ out, int n_copy) {
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint8_t * row = tab + (int64_t) tok[blockIdx.x] * row_bytes;
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const uint8_t * blk = row + (e / 32) * 18;
        const int l = e % 32, q = blk[2 + (l & 15)];
        const float v = h2f(*(const uint16_t *) blk) * kv[l < 16 ? (q & 0xF) : (q >> 4)];
        for (int c = 0; c < n_copy; ++c) out[((int64_t) blockIdx.x * n_copy + c) * n + e] = v;
    }
}

// 分段 RMSNorm：x 分成 nseg 段（每段 n），y = x * rsqrt(mean(x²)+eps) * w[wofs]，w 为空则不乘；
// w_period：w 的周期（n 表示每段共用，n*nseg 表示逐段不同）。一个块一段。
__global__ void k_rms_norm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, int w_period, float eps) {
    __shared__ float sh[32];
    const int64_t seg = blockIdx.x;
    const float * xs = x + seg * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xs[i] * xs[i];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float wv = w ? w[(seg * n + i) % w_period] : 1.f;
        y[seg * n + i] = xs[i] * r * wv;
    }
}

__global__ void k_silu(const float * __restrict__ x, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = siluf(x[i]);
}

// 超连接混合：mixed[d] = (1/hc) Σ_s xn[s,d] * sigmoid(gate[s,d])
__global__ void k_hc_mix(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ mixed, int n, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n) return;
    float s = 0.f;
    for (int c = 0; c < hc; ++c) s += xn[((int64_t) t * hc + c) * n + d] * sigmoidf(gate[((int64_t) t * hc + c) * n + d]);
    mixed[(int64_t) t * n + d] = s / hc;
}

// 超连接回写：res[s,d] += 2*sigmoid(inj[s]) * out[d]
__global__ void k_hc_post(float * __restrict__ res, const float * __restrict__ out, const float * __restrict__ inj, int64_t inj_stride, int n, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n) return;
    const float o = out[(int64_t) t * n + d];
    for (int c = 0; c < hc; ++c) res[((int64_t) t * hc + c) * n + d] += 2.f * sigmoidf(inj[t * inj_stride + c]) * o;
}

// res += a + b（逐元素）
__global__ void k_add2(float * __restrict__ res, const float * __restrict__ a, const float * __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] += a[i] + b[i];
}

// ---------------- DeltaNet（门控 delta rule）单步 ----------------
// 一个块 = 一个 v 头（128 线程，线程 j 管状态第 j 列）
// qkv: [conv_ch]（卷积前），conv_w: [conv_ch][4]，conv_st: [3][conv_ch]（最近 3 步输入），z: [n_v*128]，ba: [2*n_v]
struct GdnArgs {
    const float * qkv; const float * z; const float * ba;
    const float * conv_w; float * conv_st;
    const float * dt_bias; const float * ssm_a; const float * norm_w;
    float * state;     // [n_v][128][128]，state[h][j][i] = S[i][j]
    float * out;       // [n_v*128]
    _Float16 * out16 = nullptr;   // 可选：同时写 f16（给下一个矩阵乘）
    int n_k, n_v, conv_ch;
    float eps;
};

__global__ void __launch_bounds__(128) k_gdn_step(GdnArgs a) {
    constexpr int D = 128;
    const int h = blockIdx.x, j = threadIdx.x;
    const int hk = h % a.n_k;
    __shared__ float sq[D], sk[D], sh[32];

    // 卷积 + SiLU：本线程算 q、k 的第 j 个通道（k 头 hk）和 v 的第 j 个通道（v 头 h）
    auto conv = [&](int c) {
        const float * w = a.conv_w + (int64_t) c * 4;
        float y = w[3] * a.qkv[c];
        for (int k = 0; k < 3; ++k) y += w[k] * a.conv_st[(int64_t) k * a.conv_ch + c];
        return siluf(y);
    };
    const int cq = hk * D + j, ck = a.n_k * D + hk * D + j, cv = 2 * a.n_k * D + h * D + j;
    float q = conv(cq), k = conv(ck), v = conv(cv);

    // L2 归一化：x / sqrt(Σx² + eps)
    float qq = q * q, kk = k * k;
    for (int o = 16; o > 0; o >>= 1) { qq += __shfl_xor(qq, o, 32); kk += __shfl_xor(kk, o, 32); }
    __shared__ float sqq[4], skk[4];
    if ((j & 31) == 0) { sqq[j >> 5] = qq; skk[j >> 5] = kk; }
    __syncthreads();
    qq = sqq[0] + sqq[1] + sqq[2] + sqq[3];
    kk = skk[0] + skk[1] + skk[2] + skk[3];
    q *= rsqrtf(qq + a.eps);
    k *= rsqrtf(kk + a.eps);
    sq[j] = q; sk[j] = k;
    __syncthreads();

    const float beta = sigmoidf(a.ba[h]);
    const float g = softplusf(a.ba[a.n_v + h] + a.dt_bias[h]) * a.ssm_a[h];
    const float decay = __expf(g);

    float * S = a.state + (int64_t) h * D * D + (int64_t) j * D;   // 第 j 列：S[i][j] = S[i]
    float col[D];
    float dot = 0.f;
#pragma unroll 16
    for (int i = 0; i < D; ++i) { col[i] = S[i] * decay; dot += col[i] * sk[i]; }
    const float delta = (v - dot) * beta;
    float o = 0.f;
#pragma unroll 16
    for (int i = 0; i < D; ++i) { col[i] += sk[i] * delta; o += col[i] * sq[i]; S[i] = col[i]; }
    o *= rsqrtf((float) D);

    // 门控 RMSNorm：rmsnorm(o)*w*sigmoid(z)
    float oo = o * o;
    for (int off = 16; off > 0; off >>= 1) oo += __shfl_xor(oo, off, 32);
    __syncthreads();
    if ((j & 31) == 0) sh[j >> 5] = oo;
    __syncthreads();
    oo = sh[0] + sh[1] + sh[2] + sh[3];
    const float r = rsqrtf(oo / D + a.eps);
    const float ov = o * r * a.norm_w[j] * sigmoidf(a.z[h * D + j]);
    a.out[h * D + j] = ov;
    if (a.out16) a.out16[h * D + j] = (_Float16) ov;
}

// 卷积状态前移（所有头算完后再改）：st[0]=st[1], st[1]=st[2], st[2]=x
__global__ void k_conv_shift(float * __restrict__ st, const float * __restrict__ x, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    st[c] = st[ch + c];
    st[ch + c] = st[2 * ch + c];
    st[2 * ch + c] = x[c];
}

// ---------------- 注意力 ----------------
// RoPE（NEOX 配对 i 与 i+n_rot/2，只转前 n_rot 维）
__device__ __forceinline__ void rope_pair(float & a, float & b, int i, int n_rot, float pos, float base) {
    const float theta = pos * powf(base, -2.f * i / n_rot);
    float s, c; __sincosf(theta, &s, &c);
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}

// 一个块一个头：RMSNorm(w) 后做 RoPE。x: [n_head][stride]，取每头前 D 个；写到 y[n_head][D]
__device__ __forceinline__ void norm_rope_body(const float * __restrict__ x, int64_t stride, const float * __restrict__ w, float * __restrict__ y,
                            int D, int n_rot, const int32_t * __restrict__ pos_p, float base, float eps, int h, __half * __restrict__ cache = nullptr, int cache_n = 0) {
    __shared__ float buf[512];
    __shared__ float sh[32];
    const float * xh = x + (int64_t) h * stride;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xh[i] * xh[i];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) buf[i] = xh[i] * r * w[i];
    __syncthreads();
    const float pos = (float) pos_p[0];
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) rope_pair(buf[i], buf[i + n_rot / 2], i, n_rot, pos, base);
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        y[(int64_t) h * D + i] = buf[i];
        if (cache) cache[(int64_t) pos_p[0] * cache_n + h * D + i] = __float2half(buf[i]);
    }
}
__global__ void k_norm_rope(const float * __restrict__ x, int64_t stride, const float * __restrict__ w, float * __restrict__ y,
                            int D, int n_rot, const int32_t * __restrict__ pos_p, float base, float eps) {
    norm_rope_body(x, stride, w, y, D, n_rot, pos_p, base, eps, blockIdx.x);
}

__global__ void k_store_f16(const float * __restrict__ x, __half * __restrict__ cache, const int32_t * __restrict__ pos_p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cache[(int64_t) pos_p[0] * n + i] = __float2half(x[i]);
}

// 索引器：存原始 k；若本位置凑满一个池（pos%kp==kp-1），池化 = 均值→RMSNorm(w)→RoPE(首成员位置)
__device__ __forceinline__ void idx_store_body(const float * __restrict__ kraw, float * __restrict__ raw_cache, float * __restrict__ pooled,
                            const float * __restrict__ w, const int32_t * __restrict__ pos_p, int D, int kp, int n_rot, float base, float eps, int t,
                            _Float16 * __restrict__ pooled16 = nullptr) {
    __shared__ float buf[256];
    __shared__ float sh[32];
    const int pos = pos_p[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) raw_cache[(int64_t) pos * D + i] = kraw[i];
    if (pos % kp != kp - 1) return;
    __syncthreads();
    const int p0 = pos - (kp - 1);
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float m = 0.f;
        for (int k = 0; k < kp; ++k) { const int d = kp - 1 - k; m += d <= t ? kraw[i - d * D] : raw_cache[(int64_t) (p0 + k) * D + i]; }
        m /= kp;
        buf[i] = m; ss += m * m;
    }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) buf[i] *= r * w[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) rope_pair(buf[i], buf[i + n_rot / 2], i, n_rot, (float) p0, base);
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) pooled[(int64_t) (pos / kp) * D + i] = buf[i];
    if (pooled16) for (int i = threadIdx.x; i < D; i += blockDim.x) pooled16[(int64_t) (pos / kp) * D + i] = (_Float16) buf[i];
}
__global__ void k_idx_store(const float * __restrict__ kraw, float * __restrict__ raw_cache, float * __restrict__ pooled,
                            const float * __restrict__ w, const int32_t * __restrict__ pos_p, int D, int kp, int n_rot, float base, float eps) {
    idx_store_body(kraw, raw_cache, pooled, w, pos_p, D, kp, n_rot, base, eps, 0);
}

// 索引器打分：score[p] = Σ_h relu(q_h·k_p) * scale，p < n_pool（一个波一个池）
__global__ void k_idx_score(const float * __restrict__ q, const float * __restrict__ pooled, float * __restrict__ score,
                            int n_pool, int n_h, int D, float scale) {
    const int p = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (p >= n_pool) return;
    const float * kp = pooled + (int64_t) p * D;
    float s = 0.f;
    for (int h = 0; h < n_h; ++h) {
        float d = 0.f;
        for (int i = l; i < D; i += 32) d += q[h * D + i] * kp[i];
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
        s += fmaxf(d, 0.f);
    }
    if (l == 0) score[p] = s * scale;
}

__device__ __forceinline__ void idx_score_body(const float * __restrict__ q, const float * __restrict__ pooled, float * __restrict__ score,
                              const int32_t * __restrict__ pos_p, int kp, int n_h, int D, float scale) {
    const int n_pool = (pos_p[0] + 1) / kp, l = threadIdx.x & 31;
    for (int p = blockIdx.x * 8 + (threadIdx.x >> 5); p < n_pool; p += gridDim.x * 8) {
        const float * kq = pooled + (int64_t) p * D;
        float s = 0.f;
        for (int h = 0; h < n_h; ++h) {
            float d = 0.f;
            for (int i = l; i < D; i += 32) d += q[h * D + i] * kq[i];
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
            s += fmaxf(d, 0.f);
        }
        if (l == 0) score[p] = s * scale;
    }
}
__global__ void k_idx_score_p(const float * __restrict__ q, const float * __restrict__ pooled, float * __restrict__ score,
                              const int32_t * __restrict__ pos_p, int kp, int n_h, int D, float scale) {
    idx_score_body(q, pooled, score, pos_p, kp, n_h, D, scale);
}

// 选前 k 个（v0：单块，按阈值二分；n_pool ≤ k 时全选）。输出 sel[0..k)，不足补 -1
__device__ void topk_body(const float * __restrict__ score, int n_pool, int k, int32_t * __restrict__ sel);
__global__ void k_topk_pools(const float * __restrict__ score, int n_pool, int k, int32_t * __restrict__ sel) { topk_body(score, n_pool, k, sel); }
// n_pool 由位置算（HIP 图里用）
__global__ void k_topk_pools_p(const float * __restrict__ score, const int32_t * __restrict__ pos_p, int kp, int k, int32_t * __restrict__ sel) {
    topk_body(score, (pos_p[0] + 1) / kp, k, sel);
}
__device__ void topk_body(const float * __restrict__ score, int n_pool, int k, int32_t * __restrict__ sel) {
    __shared__ float lo_s, hi_s;
    __shared__ int cnt;
    __shared__ int wr;
    if (n_pool <= k) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) sel[i] = i < n_pool ? i : -1;
        return;
    }
    if (threadIdx.x == 0) { lo_s = -1e30f; hi_s = 1e30f; }
    __syncthreads();
    // 求最大最小
    float mn = 1e30f, mx = -1e30f;
    for (int i = threadIdx.x; i < n_pool; i += blockDim.x) { mn = fminf(mn, score[i]); mx = fmaxf(mx, score[i]); }
    for (int o = 16; o > 0; o >>= 1) { mn = fminf(mn, __shfl_xor(mn, o, 32)); mx = fmaxf(mx, __shfl_xor(mx, o, 32)); }
    __shared__ float smn[32], smx[32];
    if ((threadIdx.x & 31) == 0) { smn[threadIdx.x >> 5] = mn; smx[threadIdx.x >> 5] = mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 1e30f, b = -1e30f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) { a = fminf(a, smn[i]); b = fmaxf(b, smx[i]); }
        lo_s = a; hi_s = b;
    }
    __syncthreads();
    float lo = lo_s, hi = hi_s;
    // 二分阈值 t：count(score >= t) >= k 的最大 t
    for (int it = 0; it < 40; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x; i < n_pool; i += blockDim.x) c += score[i] >= mid;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (cnt >= k) lo = mid; else hi = mid;
        __syncthreads();
    }
    if (threadIdx.x == 0) wr = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_pool; i += blockDim.x) {
        if (score[i] > hi) { const int p = atomicAdd(&wr, 1); if (p < k) sel[p] = i; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_pool; i += blockDim.x) {
        if (score[i] >= lo && score[i] <= hi) { const int p = atomicAdd(&wr, 1); if (p < k) sel[p] = i; }
    }
    __syncthreads();
    for (int i = wr + threadIdx.x; i < k; i += blockDim.x) sel[i] = -1;
}

// 解码注意力（v0）：一个块一个 q 头，遍历选中的池（每池 kp 格）+ 尾部格（pos 所在未满池内 ≤ pos 的格）
// 输出乘 sigmoid(gate)
__device__ __forceinline__ void attn_decode_body(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
                              const int32_t * __restrict__ sel, int n_sel_pool, int kp, const int32_t * __restrict__ pos_p,
                              const float * __restrict__ gate, int64_t gate_stride, float * __restrict__ out,
                              int n_head, int n_head_kv, int D, float scale, _Float16 * __restrict__ out16) {
    const int h = blockIdx.x, g = h / (n_head / n_head_kv);
    const int pos = pos_p[0];
    if (n_sel_pool < 0) n_sel_pool = min((pos + 1) / kp, -n_sel_pool);
    const int tail0 = (pos / kp) * kp;               // 尾部起点
    const int n_tail = pos % kp == kp - 1 ? 0 : pos - tail0 + 1;
    const int n_cells = n_sel_pool * kp + n_tail;
    __shared__ float sq[256];
    __shared__ float sp[256];
    __shared__ float sh[32];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq[i] = q[h * D + i] * scale;
    __syncthreads();
    float m = -1e30f, l = 0.f;
    float acc = 0.f;   // 线程 i 管输出第 i 维（blockDim == D）
    for (int c0 = 0; c0 < n_cells; c0 += 256) {
        // 每线程算一个格子的分数
        const int ci = c0 + threadIdx.x;
        int cell = -1;
        if (ci < n_cells) {
            if (ci < n_sel_pool * kp) { const int p = sel[ci / kp]; cell = p >= 0 ? p * kp + ci % kp : -1; }
            else cell = tail0 + (ci - n_sel_pool * kp);
        }
        float s = -1e30f;
        if (cell >= 0) {
            const __half * kr = kc + ((int64_t) cell * n_head_kv + g) * D;
            float d = 0.f;
            for (int i = 0; i < D; ++i) d += sq[i] * __half2float(kr[i]);
            s = d;
        }
        // 块内最大值
        float mx = s;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        __syncthreads();
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
        __syncthreads();
        mx = sh[0]; for (int i = 1; i < (int) (blockDim.x >> 5); ++i) mx = fmaxf(mx, sh[i]);
        const float m_new = fmaxf(m, mx);
        const float p = cell >= 0 ? __expf(s - m_new) : 0.f;
        sp[threadIdx.x] = p;
        __syncthreads();
        float ps = p;
        for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor(ps, o, 32);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ps;
        __syncthreads();
        ps = 0.f; for (int i = 0; i < (int) (blockDim.x >> 5); ++i) ps += sh[i];
        const float corr = __expf(m - m_new);
        l = l * corr + ps;
        acc *= corr;
        m = m_new;
        // P·V
        const int nc = min(256, n_cells - c0);
        for (int c = 0; c < nc; ++c) {
            const float pc = sp[c];
            if (pc == 0.f) continue;
            const int cic = c0 + c;
            int cell2;
            if (cic < n_sel_pool * kp) { const int pp = sel[cic / kp]; cell2 = pp * kp + cic % kp; }
            else cell2 = tail0 + (cic - n_sel_pool * kp);
            acc += pc * __half2float(vc[((int64_t) cell2 * n_head_kv + g) * D + threadIdx.x]);
        }
        __syncthreads();
    }
    const float o = l > 0.f ? acc / l : 0.f;
    const float ov = o * sigmoidf(gate[(int64_t) h * gate_stride + threadIdx.x]);
    out[h * D + threadIdx.x] = ov;
    if (out16) out16[h * D + threadIdx.x] = (_Float16) ov;
}
__global__ void k_attn_decode(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
                              const int32_t * __restrict__ sel, int n_sel_pool, int kp, const int32_t * __restrict__ pos_p,
                              const float * __restrict__ gate, int64_t gate_stride, float * __restrict__ out,
                              int n_head, int n_head_kv, int D, float scale, _Float16 * __restrict__ out16 = nullptr) {
    attn_decode_body(q, kc, vc, sel, n_sel_pool, kp, pos_p, gate, gate_stride, out, n_head, n_head_kv, D, scale, out16);
}

// ---------------- MoE ----------------
// softmax → 取前 k → 归一化。单块（256 线程 = 256 个专家）
__global__ void k_moe_route(const float * __restrict__ logits, int n_exp, int k, int32_t * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float p[256];
    __shared__ float sh[32];
    const int e = threadIdx.x;
    float v = e < n_exp ? logits[e] : -1e30f;
    float mx = v;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if ((e & 31) == 0) sh[e >> 5] = mx;
    __syncthreads();
    mx = sh[0]; for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    const float ex = e < n_exp ? __expf(v - mx) : 0.f;
    __syncthreads();
    const float s = block_sum(ex, sh);
    p[e] = ex / s;
    __syncthreads();
    if (e == 0) {
        float sum = 0.f;
        for (int t = 0; t < k; ++t) {
            int best = 0; float bv = -1.f;
            for (int i = 0; i < n_exp; ++i) if (p[i] > bv) { bv = p[i]; best = i; }
            ids[t] = best; wts[t] = bv; sum += bv; p[best] = -2.f;
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int t = 0; t < k; ++t) wts[t] /= sum;
    }
}

// h = silu(g) * u
__global__ void k_swiglu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = siluf(g[i]) * u[i];
}

struct EpiScale {
    float * y; int64_t ldy; float s;
    __device__ __forceinline__ void operator()(int row, int t, float v) const { y[t * ldy + row] = v * s; }
};
// y[row] += w[idx] * v（w 为空则 sigmoid(*sg) 作权重）
struct EpiAccW {
    float * y; const float * w; int idx; const float * sg;
    __device__ __forceinline__ void operator()(int row, int t, float v) const {
        const float ww = w ? w[idx] : sigmoidf(sg[0]);
        y[row] += ww * v;
    }
};
// 专家行映射：逻辑行 r → ids[r / per] * per + r % per
struct RowExpert {
    const int32_t * ids; int per;
    __device__ __forceinline__ int64_t operator()(int r) const { return (int64_t) ids[r / per] * per + r % per; }
};
struct RowOffset {
    const int32_t * ids; int slot; int per;
    __device__ __forceinline__ int64_t operator()(int r) const { return (int64_t) ids[slot] * per + r; }
};

// 贪心采样：一块求 argmax
__global__ void k_argmax(const float * __restrict__ x, int n, int32_t * __restrict__ out) {
    __shared__ float sv[32]; __shared__ int si[32];
    float bv = -1e30f; int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (x[i] > bv) { bv = x[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor(bv, o, 32); const int i2 = __shfl_xor(bi, o, 32);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        bv = sv[0]; bi = si[0];
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        out[0] = bi;
    }
}

} // namespace hon6
