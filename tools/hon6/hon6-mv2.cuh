// hon6 矩阵×向量 v2：每 8 个 lane 处理一个超级块（每 lane 32 个权重、16B 量化值整读），
// 输入 x 预先转成 f16 放 LDS（附每 16 个一组的和），点积用 v_dot2_f32_f16；
// nibble → half 用「0x64 拼高字节 = 1024+n」技巧，偏移在最后用分组和扣掉。
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace hon6 {

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef unsigned int u4v_t __attribute__((ext_vector_type(4)));
// 权重读取一律用非临时读：命中 Infinity Cache 时照样快，但不会把预取进去的下一批权重挤掉
#ifndef HON6_NO_NT
__device__ __forceinline__ uint4 ldw16(const uint8_t * p) { const u4v_t v = __builtin_nontemporal_load((const u4v_t *) p); return uint4{v.x, v.y, v.z, v.w}; }
__device__ __forceinline__ uint32_t ldw4(const uint32_t * p) { return __builtin_nontemporal_load(p); }
#else
__device__ __forceinline__ uint4 ldw16(const uint8_t * p) { return *(const uint4 *) p; }
__device__ __forceinline__ uint32_t ldw4(const uint32_t * p) { return *p; }
#endif
__device__ __forceinline__ h2_t as_h2(uint32_t u) { return __builtin_bit_cast(h2_t, u); }
__device__ __forceinline__ float fdot2(uint32_t a, uint32_t b, float c) { return __builtin_amdgcn_fdot2(as_h2(a), as_h2(b), c, false); }

// 4 个字节（值 0..255 里只用到 0..63）→ 两个 half2，值为 1024+n
__device__ __forceinline__ void b4_to_h2(uint32_t n, uint32_t & a, uint32_t & b) {
    a = __builtin_amdgcn_perm(0x64646464u, n, 0x04010400u);
    b = __builtin_amdgcn_perm(0x64646464u, n, 0x04030402u);
}
// 16 个字节（4 个字）与 16 个 f16 输入（8 个字）的点积，权重值为 1024+n
__device__ __forceinline__ float dot16(const uint32_t (&n)[4], const uint32_t * xw, float acc) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t a, b; b4_to_h2(n[m], a, b);
        acc = fdot2(a, xw[2 * m], acc);
        acc = fdot2(b, xw[2 * m + 1], acc);
    }
    return acc;
}

// q4_K/q5_K 的 6 位 scale/min（w0=字节0-3，w1=4-7，w2=8-11），k=0..7
__device__ __forceinline__ void k_sm_bits(uint32_t w0, uint32_t w1, uint32_t w2, int k, int & d, int & m) {
    const int sh = 8 * (k & 3);
    if (k < 4) { d = (w0 >> sh) & 63; m = (w1 >> sh) & 63; }
    else { d = ((w2 >> sh) & 0xF) | ((((w0 >> sh) >> 6) & 3) << 4); m = (((w2 >> sh) >> 4) & 0xF) | ((((w1 >> sh) >> 6) & 3) << 4); }
}

// LDS 里的输入：一个超级块 = 32 个 uint4（256 个 f16）+ 16 个分组和
struct XSb { const uint4 * xh; const float * s16; };

__device__ __forceinline__ float sum16(const uint32_t (&w)[8]) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s = fdot2(w[k], 0x3C003C00u, s);
    return s;
}
__device__ __forceinline__ void ld_x16(const uint4 * xh, int pos, uint32_t (&w)[8]) {
    const uint4 a = xh[pos >> 3], b = xh[(pos >> 3) + 1];
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

template <int W> struct Q2;

// ---- q4_K：144B = d,dmin | scales[12] | qs[128] ----
template <> struct Q2<12> {
    static constexpr int bytes = 144;
    struct Pre { uint4 q, h; };
    static __device__ __forceinline__ Pre load(const uint8_t * b, int l8) {
        const int j = l8 >> 1, hf = l8 & 1;
        return Pre{ldw16(b + 16 + 32 * j + 16 * hf), ldw16(b)};
    }
    static __device__ __forceinline__ float dot(const Pre & p, int l8, XSb x) {
        const int j = l8 >> 1, hf = l8 & 1, lo = 64 * j + 16 * hf, hi = lo + 32;
        uint32_t xa[8], xb[8]; ld_x16(x.xh, lo, xa); ld_x16(x.xh, hi, xb);
        const float sxa = x.s16 ? x.s16[lo >> 4] : sum16(xa), sxb = x.s16 ? x.s16[hi >> 4] : sum16(xb);
        int s1, m1, s2, m2; k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j, s1, m1); k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j + 1, s2, m2);
        const h2_t dd = as_h2(p.h.x);
        const uint32_t ql[4] = {p.q.x & 0x0F0F0F0Fu, p.q.y & 0x0F0F0F0Fu, p.q.z & 0x0F0F0F0Fu, p.q.w & 0x0F0F0F0Fu};
        const uint32_t qh[4] = {(p.q.x >> 4) & 0x0F0F0F0Fu, (p.q.y >> 4) & 0x0F0F0F0Fu, (p.q.z >> 4) & 0x0F0F0F0Fu, (p.q.w >> 4) & 0x0F0F0F0Fu};
        const float sl = dot16(ql, xa, 0.f) - 1024.f * sxa, sh = dot16(qh, xb, 0.f) - 1024.f * sxb;
        return (float) dd.x * (s1 * sl + s2 * sh) - (float) dd.y * (m1 * sxa + m2 * sxb);
    }
};

// ---- q5_K：176B = d,dmin | scales[12] | qh[32] | qs[128] ----
template <> struct Q2<13> {
    static constexpr int bytes = 176;
    struct Pre { uint4 q, qh, h; };
    static __device__ __forceinline__ Pre load(const uint8_t * b, int l8) {
        const int j = l8 >> 1, hf = l8 & 1;
        return Pre{ldw16(b + 48 + 32 * j + 16 * hf), ldw16(b + 16 + 16 * hf), ldw16(b)};
    }
    static __device__ __forceinline__ float dot(const Pre & p, int l8, XSb x) {
        const int j = l8 >> 1, hf = l8 & 1, lo = 64 * j + 16 * hf, hi = lo + 32;
        uint32_t xa[8], xb[8]; ld_x16(x.xh, lo, xa); ld_x16(x.xh, hi, xb);
        const float sxa = x.s16 ? x.s16[lo >> 4] : sum16(xa), sxb = x.s16 ? x.s16[hi >> 4] : sum16(xb);
        int s1, m1, s2, m2; k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j, s1, m1); k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j + 1, s2, m2);
        const h2_t dd = as_h2(p.h.x);
        const uint32_t q[4] = {p.q.x, p.q.y, p.q.z, p.q.w}, hb[4] = {p.qh.x, p.qh.y, p.qh.z, p.qh.w};
        uint32_t ql[4], qhh[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            ql[m]  = (q[m] & 0x0F0F0F0Fu) | (((hb[m] >> (2 * j)) & 0x01010101u) << 4);
            qhh[m] = ((q[m] >> 4) & 0x0F0F0F0Fu) | (((hb[m] >> (2 * j + 1)) & 0x01010101u) << 4);
        }
        const float sl = dot16(ql, xa, 0.f) - 1024.f * sxa, sh = dot16(qhh, xb, 0.f) - 1024.f * sxb;
        return (float) dd.x * (s1 * sl + s2 * sh) - (float) dd.y * (m1 * sxa + m2 * sxb);
    }
};

// ---- q6_K：210B = ql[128] | qh[64] | scales[16] int8 | d（只有 2 字节对齐）----
__device__ __forceinline__ uint4 ld16_a2(const uint8_t * p) {   // 2 字节对齐地址读 16B
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * b = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t w0 = ldw4(b), w1 = ldw4(b + 1), w2 = ldw4(b + 2), w3 = ldw4(b + 3), w4 = (a & 2) ? ldw4(b + 4) : 0u;
    if (!(a & 2)) return uint4{w0, w1, w2, w3};
    return uint4{__builtin_amdgcn_alignbyte(w1, w0, 2), __builtin_amdgcn_alignbyte(w2, w1, 2), __builtin_amdgcn_alignbyte(w3, w2, 2), __builtin_amdgcn_alignbyte(w4, w3, 2)};
}
template <> struct Q2<14> {
    static constexpr int bytes = 210;
    struct Pre { uint4 ql, qh; uint32_t sc; uint16_t d; };
    static __device__ __forceinline__ Pre load(const uint8_t * b, int l8) {
        const int ip = l8 >> 2, bb = (l8 >> 1) & 1, a = l8 & 1;
        Pre p;
        p.ql = ld16_a2(b + 64 * ip + 32 * bb + 16 * a);
        p.qh = ld16_a2(b + 128 + 32 * ip + 16 * a);
        const uint8_t * s = b + 192 + 8 * ip + a + 2 * bb;   // 低半 s[0]，高半 s[4]
        p.sc = (uint32_t) __builtin_nontemporal_load(s) | ((uint32_t) __builtin_nontemporal_load(s + 4) << 8);
        p.d = __builtin_nontemporal_load((const uint16_t *) (b + 208));
        return p;
    }
    static __device__ __forceinline__ float dot(const Pre & p, int l8, XSb x) {
        const int ip = l8 >> 2, bb = (l8 >> 1) & 1, a = l8 & 1;
        const int lo = 128 * ip + 32 * bb + 16 * a, hi = lo + 64;
        uint32_t xa[8], xb[8]; ld_x16(x.xh, lo, xa); ld_x16(x.xh, hi, xb);
        const float sxa = x.s16 ? x.s16[lo >> 4] : sum16(xa), sxb = x.s16 ? x.s16[hi >> 4] : sum16(xb);
        const uint32_t q[4] = {p.ql.x, p.ql.y, p.ql.z, p.ql.w}, hb[4] = {p.qh.x, p.qh.y, p.qh.z, p.qh.w};
        const int shl = 2 * bb, shh = 2 * bb + 4;
        uint32_t vl[4], vh[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            vl[m] = (q[m] & 0x0F0F0F0Fu) | (((hb[m] >> shl) & 0x03030303u) << 4);
            vh[m] = ((q[m] >> 4) & 0x0F0F0F0Fu) | (((hb[m] >> shh) & 0x03030303u) << 4);
        }
        const float sl = dot16(vl, xa, 0.f) - 1056.f * sxa, sh = dot16(vh, xb, 0.f) - 1056.f * sxb;
        const float d = __half2float(__ushort_as_half(p.d));
        return d * ((float) (int8_t) (p.sc & 0xFF) * sl + (float) (int8_t) (p.sc >> 8) * sh);
    }
};

// ---- 把 x 转 f16 写进 LDS（块内全部线程参与）。f(i) 给出第 i 个输入值 ----
template <typename F>
__device__ __forceinline__ void stage_x(uint4 * xh, float * s16, int K, F f) {
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) {
        _Float16 h[8]; float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { h[k] = (_Float16) f(8 * i + k); s += (float) h[k]; }
        uint4 u; __builtin_memcpy(&u, h, 16); xh[i] = u;
        s += __shfl_xor(s, 1, 32);
        if ((i & 1) == 0) s16[i >> 1] = s;
    }
}

// 一个波对一行做点积：lane 分成 4 组，每组 8 lane 管一个超级块，U 轮预取
template <int W, int U = 2>
__device__ __forceinline__ float wave_row_dot(const uint8_t * __restrict__ row, int nsb, const uint4 * xh, const float * s16) {
    const int lane = threadIdx.x & 31, l8 = lane & 7, g = lane >> 3;
    using Q = Q2<W>;
    float acc = 0.f;
    for (int sb0 = g; sb0 < nsb; sb0 += 4 * U) {
        typename Q::Pre p[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { const int sb = sb0 + 4 * u; if (sb < nsb) p[u] = Q::load(row + (int64_t) sb * Q::bytes, l8); }
#pragma unroll
        for (int u = 0; u < U; ++u) { const int sb = sb0 + 4 * u; if (sb < nsb) acc += Q::dot(p[u], l8, XSb{xh + sb * 32, s16 ? s16 + sb * 16 : nullptr}); }
    }
    return acc;
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float group8_sum(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

} // namespace hon6

namespace hon6 {
// T 个 token 一起：权重读一次，和 T 份输入（间隔 xstride 个 uint4）分别点积
template <int W, int T, int U = 2>
__device__ __forceinline__ void wave_row_dot_t(const uint8_t * __restrict__ row, int nsb, const uint4 * xh, int xstride, float (&acc)[T]) {
    const int lane = threadIdx.x & 31, l8 = lane & 7, g = lane >> 3;
    using Q = Q2<W>;
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int sb0 = g; sb0 < nsb; sb0 += 4 * U) {
        typename Q::Pre p[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { const int sb = sb0 + 4 * u; if (sb < nsb) p[u] = Q::load(row + (int64_t) sb * Q::bytes, l8); }
#pragma unroll
        for (int u = 0; u < U; ++u) { const int sb = sb0 + 4 * u; if (sb < nsb) {
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += Q::dot(p[u], l8, XSb{xh + t * xstride + sb * 32, nullptr}); } }
    }
}
} // namespace hon6
