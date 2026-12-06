// hon6：GDN（gated delta rule）读入的分块并行版（WY 表示），全程 fp32。
//   内核 A（每个 (块, 头) 并行）：块内前缀 Γ、Gram、T=(I+A)^-1、W=T(β e^Γ K)、U=T(β V)、P=tril(QKᵀ e^{Γi-Γj})
//   内核 B（每个 (头, 值维切片) 沿块串行）：solved = U - W S；out = e^Γ (Q S) + P solved；S = e^{Γend} S + K̃ᵀ solved
// 记号与 gated-delta-net-mma.cu 的 gdn_single 一致（S 为 [d][v]，状态内存布局 state[v*D + d]）。
#include "hon6-gdn2.cuh"

#define G2_C 64
#define G2_D 128
#define G2_VS 16

static __global__ void __launch_bounds__(256) hon6_gdn2_prep(const ggml_cuda_gdn_mma_args a, float * __restrict__ Wb, float * __restrict__ Ub,
        float * __restrict__ Pb, float * __restrict__ Gb, const int n_chunks) {
    constexpr int C = G2_C, D = G2_D, KP = D + 1;
    __shared__ float Ks[C * KP];
    __shared__ float Ts[C * (C + 1)];
    __shared__ float gam[C], bet[C], cfw[C];
    __shared__ float Ms[3 * 256];
    const int ch = blockIdx.x, h = blockIdx.y, seq = blockIdx.z, tid = threadIdx.x;
    const int64_t t0 = (int64_t) ch * C;
    const int valid = (int) min((int64_t) C, a.n_tokens - t0);
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    const int64_t hb = (int64_t) seq * a.H + h;
    if (tid < C) {
        cfw[tid] = tid < valid ? a.g[goff + (t0 + tid) * a.sb2] : 0.f;
        bet[tid] = tid < valid ? a.beta[goff + (t0 + tid) * a.sb2] : 0.f;
    }
    __syncthreads();
    if (tid < C) {
        float acc = 0.f;
        for (int t = 0; t <= tid; ++t) acc += cfw[t];   // 与顺序累加同序
        gam[tid] = acc;
    }
    // K 块进 LDS
    for (int i = tid; i < C * D / 4; i += 256) {
        const int t = i / (D / 4), d4 = (i % (D / 4)) * 4;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < valid) x = *(const float4 *) (a.k + qoff + (t0 + t) * a.sq2 + d4);
        float * dp = Ks + t * KP + d4;
        dp[0] = x.x; dp[1] = x.y; dp[2] = x.z; dp[3] = x.w;
    }
    __syncthreads();
    if (tid < C) {
        Gb[hb * (int64_t) n_chunks * C + t0 + tid] = gam[tid];
        cfw[tid] = bet[tid] * expf(gam[tid]);
    }
    // Gram 与 Q·Kᵀ：每线程 4×4
    {
        const int i0 = (tid / 16) * 4, j0 = (tid % 16) * 4;
        float G[4][4] = {}, QK[4][4] = {};
        const float * qb = a.q + qoff + (t0 + i0) * a.sq2;
        for (int d = 0; d < D; d += 4) {
            float4 qv[4];
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) qv[ii] = (i0 + ii < valid) ? *(const float4 *) (qb + ii * a.sq2 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int dd = 0; dd < 4; ++dd) {
                float ki[4], kj[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) { ki[u] = Ks[(i0 + u) * KP + d + dd]; kj[u] = Ks[(j0 + u) * KP + d + dd]; }
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                    const float qx = dd == 0 ? qv[ii].x : dd == 1 ? qv[ii].y : dd == 2 ? qv[ii].z : qv[ii].w;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) { G[ii][jj] += ki[ii] * kj[jj]; QK[ii][jj] += qx * kj[jj]; }
                }
            }
        }
        float * Pc = Pb + (hb * n_chunks + ch) * (int64_t) (C * C);
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int i = i0 + ii, j = j0 + jj;
                const float dec = j <= i ? expf(gam[i] - gam[j]) : 0.f;
                Ts[i * (C + 1) + j] = j < i ? bet[i] * dec * G[ii][jj] : 0.f;   // A（严格下三角）
                Pc[i * C + j] = j <= i ? dec * QK[ii][jj] * a.scale : 0.f;
            }
    }
    __syncthreads();
    // T = (I + A)^-1，分块（4 个 16×16）：
    //  1) 对角块各自前代（线程 c 管全局列 c，16 个寄存器），写回含对角 1
    //  2) 块行 bi=1..3：M_{bi,bj} = Σ_{k=bj}^{bi-1} A_{bi,k} T_{k,bj}，T_{bi,bj} = -T_{bi,bi} M
    {
        constexpr int CP = C + 1;
        float tc[16];
        const int c = tid & 63, b = c >> 4, lc = c & 15;
        if (tid < C) {
#pragma unroll
            for (int li = 0; li < 16; ++li) {
                float x = 0.f;
#pragma unroll
                for (int lj = 0; lj < li; ++lj) x += Ts[(b * 16 + li) * CP + b * 16 + lj] * tc[lj];
                tc[li] = li < lc ? 0.f : (li == lc ? 1.f : -x);
            }
        }
        __syncthreads();
        if (tid < C) {
#pragma unroll
            for (int li = 0; li < 16; ++li) Ts[(b * 16 + li) * CP + c] = tc[li];
        }
        __syncthreads();
        for (int bi = 1; bi < 4; ++bi) {
            for (int e = tid; e < bi * 256; e += 256) {
                const int bj = e >> 8, r = (e >> 4) & 15, cc = e & 15;
                float m = 0.f;
                for (int k = bj; k < bi; ++k)
#pragma unroll
                    for (int l = 0; l < 16; ++l) m += Ts[(bi * 16 + r) * CP + k * 16 + l] * Ts[(k * 16 + l) * CP + bj * 16 + cc];
                Ms[e] = m;
            }
            __syncthreads();
            for (int e = tid; e < bi * 256; e += 256) {
                const int bj = e >> 8, r = (e >> 4) & 15, cc = e & 15;
                float t = 0.f;
#pragma unroll
                for (int l = 0; l < 16; ++l) t += Ts[(bi * 16 + r) * CP + bi * 16 + l] * Ms[(bj << 8) + l * 16 + cc];
                Ts[(bi * 16 + r) * CP + bj * 16 + cc] = -t;
            }
            __syncthreads();
        }
    }
    // 对角线隐含为 1：T[i][j]（j<i）已在 Ts，下面用时加上单位阵
    // W = T (cfw ⊙ K)、U = T (β ⊙ V)：线程管一个 d、32 行
    {
        const int d = tid % D, r0 = (tid / D) * 32;
        float acc[32];
#pragma unroll
        for (int r = 0; r < 32; ++r) acc[r] = 0.f;
        for (int j = 0; j < C; ++j) {
            const float x = cfw[j] * Ks[j * KP + d];
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int i = r0 + r;
                const float tij = i == j ? 1.f : (j < i ? Ts[i * (C + 1) + j] : 0.f);
                acc[r] += tij * x;
            }
        }
        float * Wc = Wb + (hb * (int64_t) n_chunks * C + t0) * D;
#pragma unroll
        for (int r = 0; r < 32; ++r) Wc[(r0 + r) * D + d] = acc[r];
    }
    __syncthreads();
    // V 块进 LDS（复用 Ks）
    for (int i = tid; i < C * D / 4; i += 256) {
        const int t = i / (D / 4), d4 = (i % (D / 4)) * 4;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < valid) {
            const float * vp = a.v + voff + (t0 + t) * a.sv2 + d4;
            x = make_float4(vp[0], vp[1], vp[2], vp[3]);
        }
        float * dp = Ks + t * KP + d4;
        dp[0] = x.x; dp[1] = x.y; dp[2] = x.z; dp[3] = x.w;
    }
    __syncthreads();
    {
        const int d = tid % D, r0 = (tid / D) * 32;
        float acc[32];
#pragma unroll
        for (int r = 0; r < 32; ++r) acc[r] = 0.f;
        for (int j = 0; j < C; ++j) {
            const float x = bet[j] * Ks[j * KP + d];
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int i = r0 + r;
                const float tij = i == j ? 1.f : (j < i ? Ts[i * (C + 1) + j] : 0.f);
                acc[r] += tij * x;
            }
        }
        float * Uc = Ub + (hb * (int64_t) n_chunks * C + t0) * D;
#pragma unroll
        for (int r = 0; r < 32; ++r) Uc[(r0 + r) * D + d] = acc[r];
    }
}

static __global__ void __launch_bounds__(256) hon6_gdn2_scan(const ggml_cuda_gdn_mma_args a, const float * __restrict__ Wb, const float * __restrict__ Ub,
        const float * __restrict__ Pb, const float * __restrict__ Gb, const int n_chunks) {
    constexpr int C = G2_C, D = G2_D, VS = G2_VS;
    __shared__ float S[D * VS];            // S[d][v]
    __shared__ float sol[C * (VS + 1)];
    __shared__ float gam[C];
    const int sl = blockIdx.x, h = blockIdx.y, seq = blockIdx.z, tid = threadIdx.x;
    const int v0 = sl * VS;
    const int64_t hb = (int64_t) seq * a.H + h;
    const int64_t soff = hb * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    for (int i = tid; i < D * VS; i += 256) { const int d = i / VS, v = i % VS; S[i] = a.state[soff + (int64_t) (v0 + v) * D + d]; }
    const int ri = tid / 4, vq = (tid % 4) * 4;        // solved / out：行 ri、4 列
    const int ud = tid / 2, uv = (tid % 2) * 8;        // 状态更新：d、8 列
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int64_t t0 = (int64_t) ch * C;
        const int valid = (int) min((int64_t) C, a.n_tokens - t0);
        __syncthreads();
        if (tid < C) gam[tid] = Gb[hb * (int64_t) n_chunks * C + t0 + tid];
        // solved = U - W S
        const float * Wr = Wb + (hb * (int64_t) n_chunks * C + t0 + ri) * D;
        float s4[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < D; d += 4) {
            const float4 w = *(const float4 *) (Wr + d);
            const float wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int dd = 0; dd < 4; ++dd) {
                const float4 sv = *(const float4 *) (S + (d + dd) * VS + vq);
                s4[0] += wv[dd] * sv.x; s4[1] += wv[dd] * sv.y; s4[2] += wv[dd] * sv.z; s4[3] += wv[dd] * sv.w;
            }
        }
        const float4 u = *(const float4 *) (Ub + (hb * (int64_t) n_chunks * C + t0 + ri) * D + v0 + vq);
        sol[ri * (VS + 1) + vq + 0] = u.x - s4[0];
        sol[ri * (VS + 1) + vq + 1] = u.y - s4[1];
        sol[ri * (VS + 1) + vq + 2] = u.z - s4[2];
        sol[ri * (VS + 1) + vq + 3] = u.w - s4[3];
        __syncthreads();
        // out = e^Γ (q·scale) S + P solved
        {
            float o[4] = {0.f, 0.f, 0.f, 0.f};
            if (ri < valid) {
                const float * qr = a.q + qoff + (t0 + ri) * a.sq2;
                for (int d = 0; d < D; d += 4) {
                    const float4 qv = *(const float4 *) (qr + d);
                    const float qa[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                    for (int dd = 0; dd < 4; ++dd) {
                        const float4 sv = *(const float4 *) (S + (d + dd) * VS + vq);
                        o[0] += qa[dd] * sv.x; o[1] += qa[dd] * sv.y; o[2] += qa[dd] * sv.z; o[3] += qa[dd] * sv.w;
                    }
                }
                const float e = expf(gam[ri]) * a.scale;
#pragma unroll
                for (int x = 0; x < 4; ++x) o[x] *= e;
                const float * Pr = Pb + (hb * n_chunks + ch) * (int64_t) (C * C) + ri * C;
                for (int j = 0; j <= ri; ++j) {
                    const float p = Pr[j];
#pragma unroll
                    for (int x = 0; x < 4; ++x) o[x] += p * sol[j * (VS + 1) + vq + x];
                }
                float * op = a.dst + ((seq * a.n_tokens + t0 + ri) * a.H + h) * D + v0 + vq;
                *(float4 *) op = make_float4(o[0], o[1], o[2], o[3]);
            }
        }
        // S = e^{Γend} S + Σ_t k[t] e^{Γend-Γt} solved[t]
        float ns[8];
        {
            const float gend = gam[valid - 1], de = expf(gend);
#pragma unroll
            for (int x = 0; x < 8; ++x) ns[x] = de * S[ud * VS + uv + x];
            const float * kc = a.k + qoff + t0 * a.sq2 + ud;
            for (int t = 0; t < valid; ++t) {
                const float kk = kc[t * a.sq2] * expf(gend - gam[t]);
#pragma unroll
                for (int x = 0; x < 8; ++x) ns[x] += kk * sol[t * (VS + 1) + uv + x];
            }
        }
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 8; ++x) S[ud * VS + uv + x] = ns[x];
    }
    __syncthreads();
    for (int i = tid; i < D * VS; i += 256) { const int d = i / VS, v = i % VS; a.state_out[soff + (int64_t) (v0 + v) * D + d] = S[i]; }
}

bool hon6_gdn2_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args & a, cudaStream_t st) {
    static const int en = getenv("HON6_GDN2") ? atoi(getenv("HON6_GDN2")) : 0;
    if (!en || !a.eligible || !a.state_out || a.n_tokens < 256 || a.n_seqs < 1) return false;
    if (a.sq2 % 4 != 0 || a.sq1 % 4 != 0 || a.sq3 % 4 != 0 || a.rq3 <= 0) return false;
    if ((((uintptr_t) a.q) | ((uintptr_t) a.k)) & 15) return false;
    const int n_chunks = (int) ((a.n_tokens + G2_C - 1) / G2_C);
    const int64_t HS = a.H * a.n_seqs, TP = (int64_t) n_chunks * G2_C;
    ggml_cuda_pool_alloc<float> W(ctx.pool(), HS * TP * G2_D), U(ctx.pool(), HS * TP * G2_D), P(ctx.pool(), HS * n_chunks * G2_C * G2_C), G(ctx.pool(), HS * TP);
    hon6_gdn2_prep<<<dim3(n_chunks, a.H, a.n_seqs), 256, 0, st>>>(a, W.get(), U.get(), P.get(), G.get(), n_chunks);
    hon6_gdn2_scan<<<dim3(G2_D / G2_VS, a.H, a.n_seqs), 256, 0, st>>>(a, W.get(), U.get(), P.get(), G.get(), n_chunks);
    return true;
}
