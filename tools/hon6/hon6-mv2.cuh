// hon6 矩阵×向量 v2：每 8 个 lane 处理一个超级块（每 lane 32 个权重、16B 量化值整读），
// 输入 x 预先转成 f16 放 LDS（附每 16 个一组的和），点积用 v_dot2_f32_f16；
// nibble → half 用「0x64 拼高字节 = 1024+n」技巧，偏移在最后用分组和扣掉。
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#ifndef HON6_U1T
#define HON6_U1T 4
#endif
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

// 反量化后的一段：lane 管的 32 个权重已是 f16（w[0..7] 对应 x[lo..lo+16)，w[8..15] 对应 x[hi..hi+16)）
struct Deq { uint32_t w[16]; int lo, hi; };
__device__ __forceinline__ uint32_t h2_fma(uint32_t v, h2_t a, h2_t b) { return __builtin_bit_cast(uint32_t, as_h2(v) * a + b); }
// 4 个 0..255 字节 → 两个 half2 的 (n - off)·a + b（先拼 1024+n，再减 1024+off，再 fma）
__device__ __forceinline__ void b4_deq(uint32_t n, h2_t off, h2_t a, h2_t b, uint32_t & lo, uint32_t & hi) {
    uint32_t x, y; b4_to_h2(n, x, y);
    lo = __builtin_bit_cast(uint32_t, (as_h2(x) - off) * a + b);
    hi = __builtin_bit_cast(uint32_t, (as_h2(y) - off) * a + b);
}
__device__ __forceinline__ float deq_dot(const Deq & q, const uint4 * xh) {
    uint32_t xa[8], xb[8]; ld_x16(xh, q.lo, xa); ld_x16(xh, q.hi, xb);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { acc = fdot2(q.w[k], xa[k], acc); acc = fdot2(q.w[8 + k], xb[k], acc); }
    return acc;
}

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
    static __device__ __forceinline__ void deq(const Pre & p, int l8, Deq & o) {
        const int j = l8 >> 1, hf = l8 & 1; o.lo = 64 * j + 16 * hf; o.hi = o.lo + 32;
        int s1, m1, s2, m2; k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j, s1, m1); k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j + 1, s2, m2);
        const h2_t dd = as_h2(p.h.x); const float d = (float) dd.x, dm = (float) dd.y;
        const h2_t off = {(_Float16) 1024, (_Float16) 1024};
        const _Float16 a1 = (_Float16) (d * s1), b1 = (_Float16) (-dm * m1), a2 = (_Float16) (d * s2), b2 = (_Float16) (-dm * m2);
        const uint32_t q[4] = {p.q.x, p.q.y, p.q.z, p.q.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            b4_deq(q[m] & 0x0F0F0F0Fu, off, h2_t{a1, a1}, h2_t{b1, b1}, o.w[2 * m], o.w[2 * m + 1]);
            b4_deq((q[m] >> 4) & 0x0F0F0F0Fu, off, h2_t{a2, a2}, h2_t{b2, b2}, o.w[8 + 2 * m], o.w[8 + 2 * m + 1]);
        }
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
    static __device__ __forceinline__ void deq(const Pre & p, int l8, Deq & o) {
        const int j = l8 >> 1, hf = l8 & 1; o.lo = 64 * j + 16 * hf; o.hi = o.lo + 32;
        int s1, m1, s2, m2; k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j, s1, m1); k_sm_bits(p.h.y, p.h.z, p.h.w, 2 * j + 1, s2, m2);
        const h2_t dd = as_h2(p.h.x); const float d = (float) dd.x, dm = (float) dd.y;
        const h2_t off = {(_Float16) 1024, (_Float16) 1024};
        const _Float16 a1 = (_Float16) (d * s1), b1 = (_Float16) (-dm * m1), a2 = (_Float16) (d * s2), b2 = (_Float16) (-dm * m2);
        const uint32_t q[4] = {p.q.x, p.q.y, p.q.z, p.q.w}, hb[4] = {p.qh.x, p.qh.y, p.qh.z, p.qh.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            b4_deq((q[m] & 0x0F0F0F0Fu) | (((hb[m] >> (2 * j)) & 0x01010101u) << 4), off, h2_t{a1, a1}, h2_t{b1, b1}, o.w[2 * m], o.w[2 * m + 1]);
            b4_deq(((q[m] >> 4) & 0x0F0F0F0Fu) | (((hb[m] >> (2 * j + 1)) & 0x01010101u) << 4), off, h2_t{a2, a2}, h2_t{b2, b2}, o.w[8 + 2 * m], o.w[8 + 2 * m + 1]);
        }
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
    static __device__ __forceinline__ void deq(const Pre & p, int l8, Deq & o) {
        const int ip = l8 >> 2, bb = (l8 >> 1) & 1, a = l8 & 1;
        o.lo = 128 * ip + 32 * bb + 16 * a; o.hi = o.lo + 64;
        const float d = __half2float(__ushort_as_half(p.d));
        const _Float16 a1 = (_Float16) (d * (float) (int8_t) (p.sc & 0xFF)), a2 = (_Float16) (d * (float) (int8_t) (p.sc >> 8));
        const h2_t off = {(_Float16) 1056, (_Float16) 1056}, z = {(_Float16) 0, (_Float16) 0};
        const uint32_t q[4] = {p.ql.x, p.ql.y, p.ql.z, p.ql.w}, hb[4] = {p.qh.x, p.qh.y, p.qh.z, p.qh.w};
        const int shl = 2 * bb, shh = 2 * bb + 4;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            b4_deq((q[m] & 0x0F0F0F0Fu) | (((hb[m] >> shl) & 0x03030303u) << 4), off, h2_t{a1, a1}, z, o.w[2 * m], o.w[2 * m + 1]);
            b4_deq(((q[m] >> 4) & 0x0F0F0F0Fu) | (((hb[m] >> shh) & 0x03030303u) << 4), off, h2_t{a2, a2}, z, o.w[8 + 2 * m], o.w[8 + 2 * m + 1]);
        }
    }
};

// ---- q8_0：一个超级块 = 8 个 34B 小块（d | qs[32] int8），lane l8 管第 l8 个小块 ----
template <> struct Q2<8> {
    static constexpr int bytes = 272;
    struct Pre { uint4 a, b; uint16_t d; };
    static __device__ __forceinline__ Pre load(const uint8_t * b, int l8) {
        const uint8_t * p = b + 34 * l8;
        return Pre{ld16_a2(p + 2), ld16_a2(p + 18), __builtin_nontemporal_load((const uint16_t *) p)};
    }
    static __device__ __forceinline__ float dot(const Pre & p, int l8, XSb x) {
        const int lo = 32 * l8, hi = lo + 16;
        uint32_t xa[8], xb[8]; ld_x16(x.xh, lo, xa); ld_x16(x.xh, hi, xb);
        const float sxa = x.s16 ? x.s16[lo >> 4] : sum16(xa), sxb = x.s16 ? x.s16[hi >> 4] : sum16(xb);
        // int8 异或 0x80 变成 0..255，拼成 1024+u 的 half，最后扣掉 1152·Σx
        const uint32_t va[4] = {p.a.x ^ 0x80808080u, p.a.y ^ 0x80808080u, p.a.z ^ 0x80808080u, p.a.w ^ 0x80808080u};
        const uint32_t vb[4] = {p.b.x ^ 0x80808080u, p.b.y ^ 0x80808080u, p.b.z ^ 0x80808080u, p.b.w ^ 0x80808080u};
        const float r = (dot16(va, xa, 0.f) - 1152.f * sxa) + (dot16(vb, xb, 0.f) - 1152.f * sxb);
        return __half2float(__ushort_as_half(p.d)) * r;
    }
    static __device__ __forceinline__ void deq(const Pre & p, int l8, Deq & o) {
        o.lo = 32 * l8; o.hi = o.lo + 16;
        const _Float16 dh = __builtin_bit_cast(_Float16, p.d);
        const h2_t off = {(_Float16) 1152, (_Float16) 1152}, a = {dh, dh}, z = {(_Float16) 0, (_Float16) 0};
        const uint32_t va[4] = {p.a.x, p.a.y, p.a.z, p.a.w}, vb[4] = {p.b.x, p.b.y, p.b.z, p.b.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            b4_deq(va[m] ^ 0x80808080u, off, a, z, o.w[2 * m], o.w[2 * m + 1]);
            b4_deq(vb[m] ^ 0x80808080u, off, a, z, o.w[8 + 2 * m], o.w[8 + 2 * m + 1]);
        }
    }
};

// ---- iq4_xs：136B = d(f16) | scales_h(u16) | scales_l[4] | qs[128]；lane l8 管第 l8 个 32 元小块 ----
// 码本 kvalues_iq4nl 加 128 后是 0..255 的字节：低 8 项、高 8 项各用一次 v_perm 查，再按半字节第 3 位挑
__device__ __forceinline__ uint32_t iq4nl_lut(uint32_t n) {   // n：4 个半字节（每字节低 4 位）
    const uint32_t lo = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, n & 0x07070707u);   // 79,93,106,118 | 1,24,45,63
    const uint32_t hi = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, n & 0x07070707u);   // 181,197,217,241 | 129,141,153,166
    const uint32_t m = ((n >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hi & m);
}
template <> struct Q2<23> {
    static constexpr int bytes = 136;
    struct Pre { uint32_t q[4]; uint32_t h0, h1; };
    typedef unsigned int u2v_t __attribute__((ext_vector_type(2)));
    static __device__ __forceinline__ Pre load(const uint8_t * b, int l8) {
        Pre p;   // 超级块 136B 只保证 8 字节对齐：qs 用两次 8 字节读，头 8 字节一次读
        const u2v_t a0 = __builtin_nontemporal_load((const u2v_t *) (b + 8 + 16 * l8));
        const u2v_t a1 = __builtin_nontemporal_load((const u2v_t *) (b + 16 + 16 * l8));
        const u2v_t h = __builtin_nontemporal_load((const u2v_t *) b);
        p.q[0] = a0.x; p.q[1] = a0.y; p.q[2] = a1.x; p.q[3] = a1.y; p.h0 = h.x; p.h1 = h.y;
        return p;
    }
    static __device__ __forceinline__ float dot(const Pre & p, int l8, XSb x) {
        const int lo = 32 * l8, hi = lo + 16;
        uint32_t xa[8], xb[8]; ld_x16(x.xh, lo, xa); ld_x16(x.xh, hi, xb);
        const float sxa = x.s16 ? x.s16[lo >> 4] : sum16(xa), sxb = x.s16 ? x.s16[hi >> 4] : sum16(xb);
        uint32_t ul[4], uh[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { ul[m] = iq4nl_lut(p.q[m] & 0x0F0F0F0Fu); uh[m] = iq4nl_lut((p.q[m] >> 4) & 0x0F0F0F0Fu); }
        // 值 = 码本(n)，存的是 码本+128，拼 1024+u 后共扣 1152·Σx
        const float r = (dot16(ul, xa, 0.f) - 1152.f * sxa) + (dot16(uh, xb, 0.f) - 1152.f * sxb);
        const int sh = (p.h0 >> 16) & 0xFFFF;
        const int ls = ((p.h1 >> (4 * l8)) & 0xF) | (((sh >> (2 * l8)) & 3) << 4);
        return __half2float(__ushort_as_half((unsigned short) (p.h0 & 0xFFFF))) * (float) (ls - 32) * r;
    }
};

// 按每超级块字节数选格式（144 q4_K、176 q5_K、210 q6_K、272 q8_0、136 iq4_xs），f 收到 Q2<W> 的空对象
template <typename F>
__device__ __forceinline__ void q2_dispatch(int bpsb, F f) {
    switch (bpsb) {
        case 144: f(Q2<12>{}); break;
        case 176: f(Q2<13>{}); break;
        case 272: f(Q2<8>{}); break;
        case 136: f(Q2<23>{}); break;
        default:  f(Q2<14>{}); break;
    }
}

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
template <int W, int T, int U = (T > HON6_U1T ? 1 : 2)>   // T 大时只预取 1 个超级块，省寄存器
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
#ifndef HON6_DEQ_DOT   // 先反量化再复用：实测更慢（寄存器多），默认走逐 token 解包
#pragma unroll
            for (int t = 0; t < T; ++t) {
#ifdef HON6_SB
                if (T > HON6_SB) __builtin_amdgcn_sched_barrier(0);   // 不让编译器把所有 token 的 x 提前装进寄存器
#endif
                acc[t] += Q::dot(p[u], l8, XSb{xh + t * xstride + sb * 32, nullptr}); } } }
#else
            Deq q; Q::deq(p[u], l8, q);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += deq_dot(q, xh + t * xstride + sb * 32); } }
#endif
    }
}
// R 行 × T 个 token：每个超级块 lane 读一次 x、给 R 行复用（多 token 时 x 的缓存读量降到 1/R）
template <int W, int T, int R>
__device__ __forceinline__ void wave_rows_dot_t(const uint8_t * const (&rows)[R], const bool (&ok)[R], int nsb, const uint4 * xh, int xstride, float (&acc)[R][T]) {
    const int lane = threadIdx.x & 31, l8 = lane & 7, g = lane >> 3;
    using Q = Q2<W>;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int sb = g; sb < nsb; sb += 4) {
        typename Q::Pre p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) if (ok[r]) p[r] = Q::load(rows[r] + (int64_t) sb * Q::bytes, l8);
        Deq q[R];
#pragma unroll
        for (int r = 0; r < R; ++r) if (ok[r]) Q::deq(p[r], l8, q[r]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            uint32_t xa[8], xb[8]; ld_x16(xh + t * xstride + sb * 32, q[0].lo, xa); ld_x16(xh + t * xstride + sb * 32, q[0].hi, xb);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r][t];
#pragma unroll
                for (int k = 0; k < 8; ++k) { a = fdot2(q[r].w[k], xa[k], a); a = fdot2(q[r].w[8 + k], xb[k], a); }
                acc[r][t] = a;
            }
        }
    }
}
template <int T, int R>
__device__ __forceinline__ void wave_rows_dot_tx(const uint8_t * const (&rows)[R], const bool (&ok)[R], int nsb, int bpsb, const uint4 * xh, int xstride, float (&acc)[R][T]) {
    switch (bpsb) {
        case 144: wave_rows_dot_t<12, T, R>(rows, ok, nsb, xh, xstride, acc); break;
        case 176: wave_rows_dot_t<13, T, R>(rows, ok, nsb, xh, xstride, acc); break;
        case 272: wave_rows_dot_t<8, T, R>(rows, ok, nsb, xh, xstride, acc); break;
        default:  wave_rows_dot_t<14, T, R>(rows, ok, nsb, xh, xstride, acc); break;
    }
}
// 同 wave_row_dot_t，但只算 mask 里置位的 token（MoE：只算路由到本专家的 token；mask 在波内一致，分支不发散）
template <int W, int T, int U = (T > HON6_U1T ? 1 : 2)>   // T 大时只预取 1 个超级块，省寄存器
__device__ __forceinline__ void wave_row_dot_tm(const uint8_t * __restrict__ row, int nsb, const uint4 * xh, int xstride, unsigned mask, float (&acc)[T]) {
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
            for (int t = 0; t < T; ++t) if (mask >> t & 1) acc[t] += Q::dot(p[u], l8, XSb{xh + t * xstride + sb * 32, nullptr}); } }
    }
}
template <int T>
__device__ __forceinline__ void wave_row_dot_tmx(const uint8_t * __restrict__ row, int nsb, int bpsb, const uint4 * xh, int xstride, unsigned mask, float (&acc)[T]) {
    switch (bpsb) {
        case 144: wave_row_dot_tm<12, T>(row, nsb, xh, xstride, mask, acc); break;
        case 176: wave_row_dot_tm<13, T>(row, nsb, xh, xstride, mask, acc); break;
        case 272: wave_row_dot_tm<8, T>(row, nsb, xh, xstride, mask, acc); break;
        case 136: wave_row_dot_tm<23, T>(row, nsb, xh, xstride, mask, acc); break;
        default:  wave_row_dot_tm<14, T>(row, nsb, xh, xstride, mask, acc); break;
    }
}
// 同上，格式按每超级块字节数运行时选
template <int T, int U = 2>
__device__ __forceinline__ void wave_row_dot_tx(const uint8_t * __restrict__ row, int nsb, int bpsb, const uint4 * xh, int xstride, float (&acc)[T]) {
    switch (bpsb) {
        case 144: wave_row_dot_t<12, T, U>(row, nsb, xh, xstride, acc); break;
        case 176: wave_row_dot_t<13, T, U>(row, nsb, xh, xstride, acc); break;
        case 272: wave_row_dot_t<8, T, U>(row, nsb, xh, xstride, acc); break;
        case 136: wave_row_dot_t<23, T, U>(row, nsb, xh, xstride, acc); break;
        default:  wave_row_dot_t<14, T, U>(row, nsb, xh, xstride, acc); break;
    }
}
} // namespace hon6
