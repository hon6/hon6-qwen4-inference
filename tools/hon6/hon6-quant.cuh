// hon6：K 系列量化格式的逐 lane 点积（权重直接反量化成 float 与输入相乘，不做 q8_1 量化，结果与参考一致）
// 约定：每个超级块（256 个权重）由 16 个 lane 处理，每个 lane 负责 16 个权重。
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace hon6 {

enum wtype : int { W_F32 = 0, W_F16 = 1, W_Q4_K = 12, W_Q5_K = 13, W_Q6_K = 14, W_Q8_0 = 8, W_BF16 = 30 };

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t) b) << 16); }

// q4_K / q5_K 的 6 位 scale、min
__device__ __forceinline__ void k_scale_min(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// T 个 token 的输入同时累加：acc[t] += w · x[t]
// blk 指向超级块起始，li 为块内 lane 号（0..15），x 指向该超级块对应的输入起点，xs 为 token 间步长（float）
template <int T>
__device__ __forceinline__ void dot_q4_K(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const int j = li >> 2, i = li & 3;
    const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
    const uint8_t * sc = blk + 4;
    int s1, m1, s2, m2;
    k_scale_min(2 * j, sc, s1, m1);
    k_scale_min(2 * j + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 q = *(const uint2 *) (blk + 16 + 32 * j + 8 * i);
    const int lo = 64 * j + 8 * i, hi = lo + 32;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        const float4 a0 = *(const float4 *) (xt + lo), a1 = *(const float4 *) (xt + lo + 4);
        const float4 b0 = *(const float4 *) (xt + hi), b1 = *(const float4 *) (xt + hi + 4);
        const float xa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        float sl = 0.f, sh = 0.f, xl = 0.f, xh = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t w = b < 4 ? q.x : q.y;
            const int qq = (w >> (8 * (b & 3))) & 0xFF;
            sl = fmaf((float) (qq & 0xF), xa[b], sl); xl += xa[b];
            sh = fmaf((float) (qq >> 4), xb[b], sh);  xh += xb[b];
        }
        acc[t] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
    }
}

template <int T>
__device__ __forceinline__ void dot_q5_K(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const int j = li >> 2, i = li & 3;
    const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
    const uint8_t * sc = blk + 4;
    int s1, m1, s2, m2;
    k_scale_min(2 * j, sc, s1, m1);
    k_scale_min(2 * j + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint2 h = *(const uint2 *) (blk + 16 + 8 * i);
    const uint2 q = *(const uint2 *) (blk + 48 + 32 * j + 8 * i);
    const int lo = 64 * j + 8 * i, hi = lo + 32;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        const float4 a0 = *(const float4 *) (xt + lo), a1 = *(const float4 *) (xt + lo + 4);
        const float4 b0 = *(const float4 *) (xt + hi), b1 = *(const float4 *) (xt + hi + 4);
        const float xa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        float sl = 0.f, sh = 0.f, xl = 0.f, xh = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t w  = b < 4 ? q.x : q.y;
            const uint32_t hw = b < 4 ? h.x : h.y;
            const int qq = (w >> (8 * (b & 3))) & 0xFF;
            const int hh = (hw >> (8 * (b & 3))) & 0xFF;
            const int ql = (qq & 0xF) | (((hh >> (2 * j)) & 1) << 4);
            const int qh = (qq >> 4) | (((hh >> (2 * j + 1)) & 1) << 4);
            sl = fmaf((float) ql, xa[b], sl); xl += xa[b];
            sh = fmaf((float) qh, xb[b], sh); xh += xb[b];
        }
        acc[t] += d1 * sl - mm1 * xl + d2 * sh - mm2 * xh;
    }
}

// q6_K：210 字节一块，只保证 2 字节对齐，用 16 位读
__device__ __forceinline__ uint32_t ld32_a2(const uint8_t * p) {
    const uint16_t * s = (const uint16_t *) p;
    return (uint32_t) s[0] | ((uint32_t) s[1] << 16);
}

template <int T>
__device__ __forceinline__ void dot_q6_K(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const int n = li >> 3, i = li & 7;
    const int l0 = 4 * i;
    const uint32_t qa = ld32_a2(blk + 64 * n + l0);
    const uint32_t qb = ld32_a2(blk + 64 * n + l0 + 32);
    const uint32_t qh = ld32_a2(blk + 128 + 32 * n + l0);
    const int8_t * sc = (const int8_t *) (blk + 192) + 8 * n + (l0 >> 4);
    const float d = h2f(*(const uint16_t *) (blk + 208));
    const float ds0 = d * sc[0], ds1 = d * sc[2], ds2 = d * sc[4], ds3 = d * sc[6];
    const int base = 128 * n + l0;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        const float4 x0 = *(const float4 *) (xt + base);
        const float4 x1 = *(const float4 *) (xt + base + 32);
        const float4 x2 = *(const float4 *) (xt + base + 64);
        const float4 x3 = *(const float4 *) (xt + base + 96);
        const float a0[4] = {x0.x, x0.y, x0.z, x0.w}, a1[4] = {x1.x, x1.y, x1.z, x1.w};
        const float a2[4] = {x2.x, x2.y, x2.z, x2.w}, a3[4] = {x3.x, x3.y, x3.z, x3.w};
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int la = (qa >> (8 * b)) & 0xFF, lb = (qb >> (8 * b)) & 0xFF, h = (qh >> (8 * b)) & 0xFF;
            s0 = fmaf((float) (((la & 0xF) | ((h & 3) << 4)) - 32), a0[b], s0);
            s1 = fmaf((float) (((lb & 0xF) | (((h >> 2) & 3) << 4)) - 32), a1[b], s1);
            s2 = fmaf((float) (((la >> 4) | (((h >> 4) & 3) << 4)) - 32), a2[b], s2);
            s3 = fmaf((float) (((lb >> 4) | (((h >> 6) & 3) << 4)) - 32), a3[b], s3);
        }
        acc[t] += ds0 * s0 + ds1 * s1 + ds2 * s2 + ds3 * s3;
    }
}

// q8_0：34 字节 32 个权重；一个超级块单位 = 8 个 q8_0 块（272 字节），lane 管半块 16 个
template <int T>
__device__ __forceinline__ void dot_q8_0(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const uint8_t * b = blk + 34 * (li >> 1);
    const float d = h2f(*(const uint16_t *) b);
    const uint8_t * q = b + 2 + 16 * (li & 1);
    const int base = 32 * (li >> 1) + 16 * (li & 1);
    int8_t v[16];
#pragma unroll
    for (int k = 0; k < 16; k += 2) { const uint16_t w = *(const uint16_t *) (q + k); v[k] = (int8_t) (w & 0xFF); v[k + 1] = (int8_t) (w >> 8); }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * xt = x + t * xs + base;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s = fmaf((float) v[k], xt[k], s);
        acc[t] += d * s;
    }
}

// bf16 / f32：同样按 256 个一组、lane 管 16 个
template <int T>
__device__ __forceinline__ void dot_bf16(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const uint4 * p = (const uint4 *) (blk + 32 * li);
    const uint4 w0 = p[0], w1 = p[1];
    const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * xt = x + t * xs + 16 * li;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s = fmaf(__uint_as_float(ww[k] << 16), xt[2 * k], s);
            s = fmaf(__uint_as_float(ww[k] & 0xFFFF0000u), xt[2 * k + 1], s);
        }
        acc[t] += s;
    }
}

template <int T>
__device__ __forceinline__ void dot_f32(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    const float4 * p = (const float4 *) (blk + 64 * li);
    const float4 w[4] = {p[0], p[1], p[2], p[3]};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 * xt = (const float4 *) (x + t * xs + 16 * li);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float4 a = xt[k]; s += w[k].x * a.x + w[k].y * a.y + w[k].z * a.z + w[k].w * a.w; }
        acc[t] += s;
    }
}

// 每 256 个权重占的字节数
template <int W> struct wtraits;
template <> struct wtraits<W_Q4_K> { static constexpr int bytes = 144; };
template <> struct wtraits<W_Q5_K> { static constexpr int bytes = 176; };
template <> struct wtraits<W_Q6_K> { static constexpr int bytes = 210; };
template <> struct wtraits<W_Q8_0> { static constexpr int bytes = 272; };
template <> struct wtraits<W_BF16> { static constexpr int bytes = 512; };
template <> struct wtraits<W_F32>  { static constexpr int bytes = 1024; };

template <int W, int T>
__device__ __forceinline__ void dot_sb(const uint8_t * blk, int li, const float * x, int64_t xs, float * acc) {
    if constexpr (W == W_Q4_K) dot_q4_K<T>(blk, li, x, xs, acc);
    else if constexpr (W == W_Q5_K) dot_q5_K<T>(blk, li, x, xs, acc);
    else if constexpr (W == W_Q6_K) dot_q6_K<T>(blk, li, x, xs, acc);
    else if constexpr (W == W_Q8_0) dot_q8_0<T>(blk, li, x, xs, acc);
    else if constexpr (W == W_BF16) dot_bf16<T>(blk, li, x, xs, acc);
    else dot_f32<T>(blk, li, x, xs, acc);
}

} // namespace hon6
