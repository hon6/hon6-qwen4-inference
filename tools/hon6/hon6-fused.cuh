// hon6：生成路径的融合内核（v1）——每层压到约 10~14 个内核
#pragma once
#include "hon6-kernels.cuh"

namespace hon6 {

constexpr int NE = 2048;    // n_embd
constexpr int HC = 4;       // 超连接路数
constexpr int HD = NE * HC; // 8192

// ---------- F1：超连接降维（含分路 RMSNorm）----------
// res[HC][NE] → xn = res*rms_s*w → lo[r] = (W_r·xn)/HC，r < nlo；同时把 rms[HC] 写到 rms_out
// 一个块算 4 行，8 个波拆 K（每波 4 个超级块），xn 放 LDS
__global__ void __launch_bounds__(256) k_hc_down(const float * __restrict__ res, const float * __restrict__ w_norm,
        const uint8_t * __restrict__ W, int64_t rbytes, int nlo, float * __restrict__ lo, float * __restrict__ rms_out, float eps) {
    __shared__ float xn[HD];
    __shared__ float red[8][4];
    __shared__ float rr[HC];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // 每路 2048 个：8 个波，每 2 个波管一路
    {
        const int s = wave >> 1;
        float ss = 0.f;
        for (int i = (wave & 1) * 32 + lane; i < NE; i += 64) { const float v = res[s * NE + i]; ss += v * v; }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
        if (lane == 0) red[wave][0] = ss;
        __syncthreads();
        if (threadIdx.x < HC) rr[threadIdx.x] = rsqrtf((red[2 * threadIdx.x][0] + red[2 * threadIdx.x + 1][0]) / NE + eps);
        __syncthreads();
    }
    for (int i = threadIdx.x; i < HD; i += 256) xn[i] = res[i] * rr[i / NE] * w_norm[i];
    if (blockIdx.x == 0 && threadIdx.x < HC) rms_out[threadIdx.x] = rr[threadIdx.x];
    __syncthreads();
    const int row0 = blockIdx.x * 4;
    const uint8_t * wr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) wr[r] = W + (int64_t) min(row0 + r, nlo - 1) * rbytes;
    float acc[4][1] = {{0.f}, {0.f}, {0.f}, {0.f}};
    // 32 个超级块，8 个波各 4 个：波 w 负责 sb = 2w + {0,1} + 16k
    wave_dot<W_Q4_K, 1, 4>(wr, 2 * wave, 16, HD / 256, xn, 0, acc);
    wave_reduce<1, 4>(acc);
    if (lane == 0) { for (int r = 0; r < 4; ++r) red[wave][r] = acc[r][0]; }
    __syncthreads();
    if (threadIdx.x < 4 && row0 + threadIdx.x < nlo) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[k][threadIdx.x];
        lo[row0 + threadIdx.x] = v / HC;
    }
}

// ---------- F2：超连接升维 + 混合 ----------
// x = silu(lo[0:LR])（LR = 256，一个超级块）；gate[s,d] = W_up[s*NE+d]·x；mixed[d] = (1/HC) Σ_s xn[s,d]·σ(gate[s,d])
// 半波管一个 d（4 行 = 4 路）
__global__ void __launch_bounds__(256) k_hc_up_mix(const float * __restrict__ lo, const uint8_t * __restrict__ W, int64_t rbytes,
        const float * __restrict__ res, const float * __restrict__ rms, const float * __restrict__ w_norm, float * __restrict__ mixed) {
    __shared__ float x[256];
    x[threadIdx.x] = siluf(lo[threadIdx.x]);
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, li = lane & 15;
    const int d = blockIdx.x * 16 + wave * 2 + (lane >> 4);
    float acc[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float a[1] = {0.f};
        dot_q4_K<1>(W + (int64_t) (s * NE + d) * rbytes, li, x, 0, a);
        acc[s] = a[0];
    }
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc[s] += __shfl_xor(acc[s], o, 32);
    if (li == 0) {
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) m += res[s * NE + d] * rms[s] * w_norm[s * NE + d] * sigmoidf(acc[s]);
        mixed[d] = m / HC;
    }
}

// ---------- F3：多段合并矩阵乘（同一输入，各段类型/输出不同）----------
struct MvSeg { const uint8_t * w; int64_t rbytes; int nrows; int type; float * y; float scale; };
struct MvGroup { MvSeg s[6]; int n; int blk_start[7]; };

template <int W>
__device__ __forceinline__ void mv_group_body(const MvSeg & sg, int lblk, const float * x, int nsb) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (lblk * 8 + wave) * 4;
    if (row0 >= sg.nrows) return;
    const uint8_t * wr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) wr[r] = sg.w + (int64_t) min(row0 + r, sg.nrows - 1) * sg.rbytes;
    float acc[4][1] = {{0.f}, {0.f}, {0.f}, {0.f}};
    wave_dot<W, 1, 4>(wr, 0, 2, nsb, x, 0, acc);
    wave_reduce<1, 4>(acc);
    if (lane < 4 && row0 + lane < sg.nrows) {
        float v = acc[0][0];
        if (lane == 1) v = acc[1][0]; else if (lane == 2) v = acc[2][0]; else if (lane == 3) v = acc[3][0];
        sg.y[row0 + lane] = v * sg.scale;
    }
}

__global__ void __launch_bounds__(256) k_mv_group(MvGroup g, const float * __restrict__ x, int nsb) {
    int si = 0;
    while (si + 1 < g.n && (int) blockIdx.x >= g.blk_start[si + 1]) ++si;
    const MvSeg & sg = g.s[si];
    const int lblk = blockIdx.x - g.blk_start[si];
    switch (sg.type) {
        case W_Q4_K: mv_group_body<W_Q4_K>(sg, lblk, x, nsb); break;
        case W_Q5_K: mv_group_body<W_Q5_K>(sg, lblk, x, nsb); break;
        case W_Q6_K: mv_group_body<W_Q6_K>(sg, lblk, x, nsb); break;
        case W_Q8_0: mv_group_body<W_Q8_0>(sg, lblk, x, nsb); break;
        case W_BF16: mv_group_body<W_BF16>(sg, lblk, x, nsb); break;
        case W_F32:  mv_group_body<W_F32>(sg, lblk, x, nsb); break;
    }
}

// ---------- 结尾：超连接回写 ----------
struct EpiHcPost {
    float * res; const float * inj;   // inj 已经 /HC
    __device__ __forceinline__ void operator()(int row, int t, float v) const {
#pragma unroll
        for (int s = 0; s < HC; ++s) res[s * NE + row] += 2.f * sigmoidf(inj[s]) * v;
    }
};

// ---------- 路由（块内）：256 个 logit → softmax → 前 8 → 归一化 ----------
__device__ __forceinline__ void block_route(const float * __restrict__ logits, int * s_ids, float * s_w) {
    __shared__ float p[256];
    __shared__ float sh[8];
    const int e = threadIdx.x;
    const float v = logits[e];
    float mx = v;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if ((e & 31) == 0) sh[e >> 5] = mx;
    __syncthreads();
    mx = sh[0]; for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    __syncthreads();
    const float ex = __expf(v - mx);
    float s = ex;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if ((e & 31) == 0) sh[e >> 5] = s;
    __syncthreads();
    s = 0.f; for (int i = 0; i < 8; ++i) s += sh[i];
    p[e] = ex / s;
    __syncthreads();
    // 波 0：8 轮取最大（每 lane 管 8 个）
    if (e < 32) {
        float vals[8];
        for (int k = 0; k < 8; ++k) vals[k] = p[e * 8 + k];
        float sum = 0.f;
        for (int t = 0; t < 8; ++t) {
            float bv = -1.f; int bi = 0;
            for (int k = 0; k < 8; ++k) if (vals[k] > bv) { bv = vals[k]; bi = e * 8 + k; }
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor(bv, o, 32); const int i2 = __shfl_xor(bi, o, 32);
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
            }
            if (bi / 8 == e) vals[bi % 8] = -2.f;
            if (e == 0) { s_ids[t] = bi; s_w[t] = bv; }
            sum += bv;
        }
        if (e == 0) { sum = fmaxf(sum, 6.103515625e-5f); for (int t = 0; t < 8; ++t) s_w[t] /= sum; }
    }
    __syncthreads();
}

// ---------- F6：专家 gate/up + SwiGLU（含路由）----------
// h[e*FF + j] = w_e · silu(G_e[j]·x) · (U_e[j]·x)；一个波管 2 个 j（4 行：g j, g j+1, u j, u j+1）
template <int W>
__global__ void __launch_bounds__(256) k_moe_gu(const float * __restrict__ logits, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        int64_t rbytes, int ff, const float * __restrict__ x, int nsb, float * __restrict__ h, int32_t * __restrict__ ids_out, float * __restrict__ w_out) {
    __shared__ int ids[8];
    __shared__ float wts[8];
    block_route(logits, ids, wts);
    if (blockIdx.x == 0 && threadIdx.x < 8) { ids_out[threadIdx.x] = ids[threadIdx.x]; w_out[threadIdx.x] = wts[threadIdx.x]; }
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pair = blockIdx.x * 8 + wave;          // 第几对（每对 2 个 j）
    const int e = (pair * 2) / ff, j = (pair * 2) % ff;
    if (e >= 8) return;
    const int64_t base = (int64_t) ids[e] * ff + j;
    const uint8_t * wr[4] = { Wg + base * rbytes, Wg + (base + 1) * rbytes, Wu + base * rbytes, Wu + (base + 1) * rbytes };
    float acc[4][1] = {{0.f}, {0.f}, {0.f}, {0.f}};
    wave_dot<W, 1, 4>(wr, 0, 2, nsb, x, 0, acc);
    wave_reduce<1, 4>(acc);
    if (lane < 2) {
        const float g = lane == 0 ? acc[0][0] : acc[1][0];
        const float u = lane == 0 ? acc[2][0] : acc[3][0];
        h[e * ff + j + lane] = wts[e] * siluf(g) * u;
    }
}

// ---------- F7：专家 down（8 个专家拼成一行）+ 共享专家 down + 超连接回写 ----------
// 输出行 row：Σ_e D_e[row]·h_e（h 已乘权重）+ Dsh[row]·(silu(gs)·us·σ(sg))，再回写到 res
template <int WE, int WS>
__global__ void __launch_bounds__(256) k_moe_down(const uint8_t * __restrict__ Wd, int64_t rbd, const int32_t * __restrict__ ids, const float * __restrict__ h, int ff,
        const uint8_t * __restrict__ Wsh, int64_t rbs, const float * __restrict__ gs, const float * __restrict__ us, const float * __restrict__ sg,
        float * __restrict__ res, const float * __restrict__ inj) {
    __shared__ float xs[512];
    __shared__ int sid[8];
    const float gate = sigmoidf(sg[0]);
    for (int i = threadIdx.x; i < ff; i += 256) xs[i] = siluf(gs[i]) * us[i] * gate;
    if (threadIdx.x < 8) sid[threadIdx.x] = ids[threadIdx.x];
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, li = lane & 15;
    const int row0 = (blockIdx.x * 8 + wave) * 4;
    const int nsb_e = ff / 256;                       // 每个专家的超级块数（2）
    float acc[4][1] = {{0.f}, {0.f}, {0.f}, {0.f}};
    // 专家部分：总共 8*nsb_e 个超级块，半波一块
    for (int sb = lane >> 4; sb < 8 * nsb_e; sb += 2) {
        const int e = sb / nsb_e, k = sb % nsb_e;
        const float * xb = h + e * ff + k * 256;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dot_sb<WE, 1>(Wd + ((int64_t) sid[e] * NE + row0 + r) * rbd + (int64_t) k * wtraits<WE>::bytes, li, xb, 0, acc[r]);
    }
    // 共享专家
    for (int sb = lane >> 4; sb < nsb_e; sb += 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dot_sb<WS, 1>(Wsh + (int64_t) (row0 + r) * rbs + (int64_t) sb * wtraits<WS>::bytes, li, xs + sb * 256, 0, acc[r]);
    }
    wave_reduce<1, 4>(acc);
    if (lane < 4) {
        float v = acc[0][0];
        if (lane == 1) v = acc[1][0]; else if (lane == 2) v = acc[2][0]; else if (lane == 3) v = acc[3][0];
        const int row = row0 + lane;
#pragma unroll
        for (int s = 0; s < HC; ++s) res[s * NE + row] += 2.f * sigmoidf(inj[s]) * v;
    }
}

} // namespace hon6
