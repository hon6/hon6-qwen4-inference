// hon6：MoE 读入改走 gufo v0.40 千问4 专用路由专家 GEMM（vendor/gufo40，MIT）
//   gate/up：RoutedGatedF16Gemm（Q4_K/Q5_K，128 行一块，SwiGLU，F16 输出）
//   down：RoutedF16Gemm（Q5_K 直读；Q6_K 首次使用时转成 Q8_0 缓存，同 gufo 的上传时重编码）
#include "hon6-moe40.h"
#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"
#include <hip/hip_fp16.h>
#include <cstdio>
#include <mutex>
#include <unordered_map>
namespace g40 = gufo::models::qwen4_35b_a3b::rocm;
static constexpr int M40_TILE = 128, M40_PAD = 16;

static __global__ void m40_prep(const float * __restrict__ x, int64_t sx, __half * __restrict__ x16, const int32_t * __restrict__ ids, int64_t si,
                                int32_t * __restrict__ ids_c, int H, int U) {
    const int t = blockIdx.x;
    if (x) for (int i = threadIdx.x; i < H; i += blockDim.x) x16[(int64_t) t * H + i] = __float2half(x[t * sx + i]);
    if (threadIdx.x < U) ids_c[t * U + threadIdx.x] = ids[t * si + threadIdx.x];
}
static __global__ void m40_f32_to_h(const float * __restrict__ a, __half * __restrict__ b, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) b[i] = __float2half(a[i]);
}
// 每个专家的块数前缀和 → 块表（expert | j << 16），多余项 -1（读入在 HIP 图里，不能主机同步）
static __global__ void m40_tiles(const uint32_t * __restrict__ counts, int32_t * __restrict__ tiles, int E, int cap) {
    __shared__ int base[1025];
    if (threadIdx.x == 0) {
        int o = 0;
        for (int e = 0; e < E; ++e) { base[e] = o; const int p = (counts[e] + M40_PAD - 1) / M40_PAD * M40_PAD; o += (p + M40_TILE - 1) / M40_TILE; }
        base[E] = o;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        for (int j = 0; j < base[e + 1] - base[e]; ++j) tiles[base[e] + j] = e | (j << 16);
    for (int i = base[E] + threadIdx.x; i < cap; i += blockDim.x) tiles[i] = -1;
}
// Q6_K → Q8_0（每线程一个 Q8_0 块 = Q6_K 超块里的第 c 个 32 值段）
static __global__ void m40_q6k_to_q8(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int64_t nb32) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= nb32) return;
    const int64_t sb = i >> 3; const int c = i & 7, n = c >> 2, m = c & 3;
    const uint8_t * b = src + sb * 210;
    const uint8_t * ql = b + n * 64, * qh = b + 128 + n * 32;
    const int8_t * sc = (const int8_t *) (b + 192) + n * 8;
    const float d = __half2float(*(const __half *) (b + 208));
    float v[32], amax = 0.f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const uint8_t qlv = (m & 1) ? ql[l + 32] : ql[l];
        const int lo = (m < 2) ? (qlv & 0xF) : (qlv >> 4);
        const int q = (lo | (((qh[l] >> (2 * m)) & 3) << 4)) - 32;
        v[l] = d * sc[l / 16 + 2 * m] * q;
        amax = fmaxf(amax, fabsf(v[l]));
    }
    const float dd = amax / 127.f, id = dd > 0.f ? 1.f / dd : 0.f;
    uint8_t * o = dst + i * 34;
    *(__half *) o = __float2half(dd);
#pragma unroll
    for (int l = 0; l < 32; ++l) ((int8_t *) (o + 2))[l] = (int8_t) __float2int_rn(v[l] * id);
}

struct M40Lay { size_t x16, ids, counts, bounds, cursors, rt, rs, tiles, act, total; int64_t rows, tcap; };
static M40Lay m40_lay(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, bool need_x16, int64_t act_cols) {
    M40Lay l{}; size_t o = 0; auto put = [&](size_t b) { size_t r = o; o += (b + 255) / 256 * 256; return r; };
    l.rows = g40::RoutedCompactRows(T * U, E);
    l.tcap = (T * U + E * (M40_PAD - 1)) / M40_PAD + E + 1;
    l.x16 = put(need_x16 ? T * H * 2 : 0); l.ids = put(T * U * 4); l.counts = put(E * 4); l.bounds = put((E + 1) * 4); l.cursors = put(E * 4);
    l.rt = put(l.rows * 4); l.rs = put(l.rows * 4); l.tiles = put(l.tcap * 4); l.act = put(T * U * act_cols * 2); l.total = o;
    return l;
}
size_t hon6_moe40_scratch(int64_t T, int64_t U, int64_t E, int64_t H, int64_t F) {
    return std::max(m40_lay(T, U, E, H, F, true, F).total, m40_lay(T, U, E, H, F, true, std::max(H, F)).total);
}

// 公共：路由排序 + 块表
static void m40_route(const M40Lay & l, char * s, const int32_t * ids, int64_t si, const float * x, int64_t sx, int64_t T, int64_t U, int64_t E, int64_t H,
                      hipStream_t st) {
    __half * x16 = (__half *) (s + l.x16); int32_t * idc = (int32_t *) (s + l.ids); uint32_t * counts = (uint32_t *) (s + l.counts);
    m40_prep<<<T, 256, 0, st>>>(x, sx, x16, ids, si, idc, (int) H, (int) U);
    g40::ExpertCounts(idc, counts, T, E, U, st);
    m40_tiles<<<1, 256, 0, st>>>(counts, (int32_t *) (s + l.tiles), (int) E, (int) l.tcap);
    g40::RoutedCompact(idc, counts, (int32_t *) (s + l.bounds), (int32_t *) (s + l.cursors), (int32_t *) (s + l.rt), (int32_t *) (s + l.rs),
                       T, U, E, st);
}

bool hon6_moe40_gu(int wtype, const void * gate, const void * up, const float * x, int64_t sx, const int32_t * ids, int64_t si,
                   __half * act, int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st) {
    if ((wtype != 12 && wtype != 13) || H % 256 != 0 || U > 64 || E > 1024) return false;
    const M40Lay l = m40_lay(T, U, E, H, F, true, F);
    char * s = (char *) scratch;
    m40_route(l, s, ids, si, x, sx, T, U, E, H, st);
    return g40::RoutedGatedF16Gemm(gate, up, wtype == 12 ? g40::WeightType::kQ4_K : g40::WeightType::kQ5_K, (const __half *) (s + l.x16),
        (const int32_t *) (s + l.tiles), (uint32_t) l.tcap, (const int32_t *) (s + l.bounds), (const int32_t *) (s + l.rt), (const int32_t *) (s + l.rs),
        act, F, H, st);
}

// Q6_K 权重的 Q8_0 副本缓存（按权重地址；只在非捕获时建）
static std::mutex g_m40m;
static std::unordered_map<const void *, void *> g_m40q8;

bool hon6_moe40_down(int wtype, const void * w, const void * x, bool x_h16, const int32_t * ids, int64_t si, __half * yh,
                     int64_t T, int64_t U, int64_t E, int64_t H, int64_t F, void * scratch, hipStream_t st) {
    if (E > 1024 || F % 256 != 0) return false;
    const void * wd = w;
    g40::WeightType wt;
    if (wtype == 13) wt = g40::WeightType::kQ5_K;
    else if (wtype == 8) wt = g40::WeightType::kQ8_0;
    else if (wtype == 14) {
        std::lock_guard<std::mutex> lk(g_m40m);
        auto it = g_m40q8.find(w);
        if (it == g_m40q8.end()) {
            hipStreamCaptureStatus cs;
            if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) return false;
            const int64_t nb32 = E * H * F / 32;
            void * q8 = nullptr;
            if (hipMalloc(&q8, (size_t) nb32 * 34) != hipSuccess) return false;
            m40_q6k_to_q8<<<(unsigned) ((nb32 + 255) / 256), 256, 0, st>>>((const uint8_t *) w, (uint8_t *) q8, nb32);
            it = g_m40q8.emplace(w, q8).first;
        }
        wd = it->second; wt = g40::WeightType::kQ8_0;
    } else return false;
    const M40Lay l = m40_lay(T, U, E, H, F, false, F);
    char * s = (char *) scratch;
    m40_route(l, s, ids, si, nullptr, 0, T, U, E, H, st);
    const __half * xin = (const __half *) x;
    if (!x_h16) {
        __half * xa = (__half *) (s + l.act);
        m40_f32_to_h<<<1024, 256, 0, st>>>((const float *) x, xa, T * U * F);
        xin = xa;
    }
    return g40::RoutedF16Gemm(wd, wt, xin, (const int32_t *) (s + l.tiles), (uint32_t) l.tcap, M40_TILE, (const int32_t *) (s + l.bounds),
        (const int32_t *) (s + l.rs), (const int32_t *) (s + l.rs), nullptr, nullptr, yh, H, F, st);
}

// GDN 读入融合（gufo v0.40 GdnPrefillKernel，经 vendor 补丁的 Hon6GdnPrefill）
bool hon6_gdn40_run(const float * conv, const float * ba, const float * a, const float * dt, const float * z, int64_t z_stride,
                    const float * norm_w, float * state, float * out, int64_t T, int k_heads, int v_heads, float eps, hipStream_t st) {
    return g40::Hon6GdnPrefill(conv, ba, a, dt, z, (uint32_t) z_stride, norm_w, state, out, (uint32_t) T, (uint32_t) k_heads, (uint32_t) v_heads, eps, st);
}

// gufo v0.40 稀疏窗口注意力（Hon6SparseAttention：起始位置从 pos[0] 读）
bool hon6_sa40_run(const float * q, const __half * k, const __half * v, const uint32_t * mask, uint32_t mask_words, float * out,
                   uint32_t n_tok, const int32_t * pos, hipStream_t st) {
    return g40::Hon6SparseAttention(q, k, v, mask, mask_words, out, n_tok, pos, st);
}
