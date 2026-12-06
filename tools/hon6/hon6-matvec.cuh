// hon6：量化矩阵 × 少量 token 向量（生成 / MTP 验证用，T ≤ 4）
// 一个波同时算 R 行（输入读一次用 R 次）；行少列多时，一个块里 S 个波把同一组行的 K 维拆开算，再在 LDS 里归并。
// 结尾操作由 Epi 仿函数决定（写回、残差合并、激活……），省掉额外的小内核。
// 可选 row_map：逻辑行 → 物理行（MoE 只算选中的专家）。
#pragma once
#include "hon6-quant.cuh"

namespace hon6 {

struct EpiStore {   // y[t*ldy + row] = v
    float * y; int64_t ldy;
    __device__ __forceinline__ void operator()(int row, int t, float v) const { y[t * ldy + row] = v; }
};

struct RowIdentity { __device__ __forceinline__ int64_t operator()(int r) const { return r; } };

template <int W, int T, int R, typename Epi, typename RowMap>
__global__ void __launch_bounds__(256) matvec_kernel(
        const uint8_t * __restrict__ w, int64_t row_bytes, int nrows, int nsb, int S,
        const float * __restrict__ x, int64_t xs, Epi epi, RowMap rmap) {
    constexpr int SB = wtraits<W>::bytes;
    __shared__ float red[8][R * T][32];

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wpg  = S;                                  // 每组行的波数
    const int grp  = blockIdx.x * (8 / wpg) + wave / wpg;
    const int ks   = wave % wpg;                         // K 维分段号
    const bool half = nsb == 1;                          // 只有一个超级块：两个半波各算 R 行
    const int row0 = half ? grp * 2 * R + (lane >> 4) * R : grp * R;

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    const uint8_t * wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = row0 + r < nrows ? row0 + r : nrows - 1;
        wr[r] = w + rmap(rr) * row_bytes;
    }
    // 一个波一轮处理 2 个超级块（16 lane 一块）；S 个波交错分 K
    const int li = lane & 15;
    for (int sb = half ? 0 : 2 * ks + (lane >> 4); sb < nsb; sb += half ? 1 : 2 * wpg) {
        const float * xb = x + sb * 256;
#pragma unroll
        for (int r = 0; r < R; ++r) dot_sb<W, T>(wr[r] + (int64_t) sb * SB, li, xb, xs, acc[r]);
    }
    // 波内归并
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            if (!half) v += __shfl_xor(v, 16, 32);
            acc[r][t] = v;
        }
    if (wpg == 1) {
        const int sl = lane & 15;
        if (sl < R * T && (half || lane < 16)) {
            const int r = sl / T, t = sl % T;
            float v = 0.f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
#pragma unroll
                for (int tt = 0; tt < T; ++tt) if (rr == r && tt == t) v = acc[rr][tt];
            if (row0 + r < nrows) epi(row0 + r, t, v);
        }
        return;
    }
    // 跨波归并
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) red[wave][r * T + t][0] = acc[r][t];
    }
    __syncthreads();
    if (ks == 0 && lane < R * T) {
        float v = 0.f;
        for (int k = 0; k < wpg; ++k) v += red[wave + k][lane][0];
        const int r = lane / T, t = lane % T;
        if (row0 + r < nrows) epi(row0 + r, t, v);
    }
}

// 选 S：让总波数够多（约 1280），又不超过 K 维的超级块对数
inline int matvec_pick_s(int nrows, int nsb, int R) {
    const int groups = (nrows + R - 1) / R;
    int s = 1;
    while (s < 8 && groups * s < 1280 && 2 * s * 2 <= nsb) s *= 2;
    return s;
}

template <int W, int T, typename Epi, typename RowMap = RowIdentity>
inline void matvec_launch(hipStream_t st, const void * w, int64_t row_bytes, int nrows, int ncols,
                          const float * x, int64_t xs, Epi epi, RowMap rmap = RowIdentity()) {
    constexpr int R = T >= 4 ? 2 : 4;
    const int nsb = ncols / 256;
    const int S = matvec_pick_s(nrows, nsb, R);
    const int groups = (nrows + (nsb == 1 ? 2 * R : R) - 1) / (nsb == 1 ? 2 * R : R);
    const int gpb = 8 / S;
    const int grid = (groups + gpb - 1) / gpb;
    hipLaunchKernelGGL((matvec_kernel<W, T, R, Epi, RowMap>), dim3(grid), dim3(256), 0, st,
                       (const uint8_t *) w, row_bytes, nrows, nsb, S, x, xs, epi, rmap);
}

} // namespace hon6

namespace hon6 {

// ---------- 积木：一个波对 R 行（各自的行指针）做部分点积 ----------
// sb 从 sb_begin 开始、步长 sb_step（以超级块计，半波一个超级块）；结果累加到 acc[R][T]（未归并）
template <int W, int T, int R>
__device__ __forceinline__ void wave_dot(const uint8_t * const (&wr)[R], int sb_begin, int sb_step, int nsb,
                                         const float * __restrict__ x, int64_t xs, float (&acc)[R][T]) {
    constexpr int SB = wtraits<W>::bytes;
    const int lane = threadIdx.x & 31, li = lane & 15;
    for (int sb = sb_begin + (lane >> 4); sb < nsb; sb += sb_step) {
        const float * xb = x + sb * 256;
#pragma unroll
        for (int r = 0; r < R; ++r) dot_sb<W, T>(wr[r] + (int64_t) sb * SB, li, xb, xs, acc[r]);
    }
}

// 波内归并（32 lane 全加）
template <int T, int R>
__device__ __forceinline__ void wave_reduce(float (&acc)[R][T]) {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            acc[r][t] = v;
        }
}

} // namespace hon6
