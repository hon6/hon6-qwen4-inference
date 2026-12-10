// hon6t：千问4 多 token 引擎 —— 一次前向 T 个 token（投机验证 / 分块读入），MTP 草稿，贪心投机解码
// 权重直接用 llama.cpp 加载进显存的那份；前向全部是 hon6 自己的内核。
#include "hon6-p.cuh"
#ifndef HON6_DBG_K5OLD
#define HON6_DBG_K5OLD 0
#endif
__global__ void k_empty() {}
// 转置拷贝：dst[a * B + b] = src[b * A + a]（每组 n 个矩阵依次排开）
// 按位置取格子：dst[p * cols + c] = src[cell[p] * ld + c]（half）
__global__ void k_gather_rows_h(const __half * __restrict__ src, int64_t ld, const int32_t * __restrict__ cell, int n, int cols, __half * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * cols) return;
    const int64_t p = i / cols, c = i % cols;
    if (cell[p] < 0) return;   // 源里没有这个位置：保留原值
    dst[i] = src[(int64_t) cell[p] * ld + c];
}
// 索引器缓存（f16，每格 [原始键 D | 池化键槽 D]，行距 ld 个 half）→ hon6t 的 idx_raw（f32）、idx_pool（f32）、idx_pool16
__global__ void k_idx_import(const __half * __restrict__ src, int64_t ld, int D, int n, int kp,
        float * __restrict__ raw, float * __restrict__ pool, _Float16 * __restrict__ pool16, const int32_t * __restrict__ cell) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) n * D) { const int64_t r = i / D, c = i % D; if (cell[r] >= 0) raw[i] = __half2float(src[(int64_t) cell[r] * ld + c]); }
    const int np = n / kp;
    if (i < (int64_t) np * D) {
        const int64_t p = i / D, c = i % D;
        if (cell[p * kp + kp - 1] < 0) return;
        const __half v = src[(int64_t) cell[p * kp + kp - 1] * ld + D + c];
        pool[i] = __half2float(v); pool16[i] = (_Float16) __half2float(v);
    }
}
__global__ void k_transpose_f32(const float * __restrict__ src, float * __restrict__ dst, int A, int B, int nmat) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, per = (int64_t) A * B;
    if (i >= per * nmat) return;
    const int64_t m = i / per, r = i % per, a = r / B, b = r % B;
    dst[m * per + a * B + b] = src[m * per + b * A + a];
}
// ---------- 采样（服务模式）：每行一个块。temperature + min_p + top_p，按前缀和逆变换抽一个 token ----------
// min_p：保留 p ≥ min_p·p_max，即 logit ≥ max + T·ln(min_p)；top_p：二分找 logit 阈值 τ，使 Σ_{l≥τ} p ≥ top_p（保留最少的头部）
__device__ float blk_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f; for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += sh[i];
    return t;
}
__device__ float blk_max(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = -INFINITY; for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, sh[i]);
    return t;
}
__device__ void sample_row_scan(const float * __restrict__ L, int V, float m, float temp, int top_k, float top_p, float min_p, float uu, int32_t * out, float * sh, float * pre) {
    const int n = blockDim.x, tid = threadIdx.x;
    auto count = [&](float tau) { float c = 0.f; for (int i = tid; i < V; i += n) c += L[i] >= tau ? 1.f : 0.f; return blk_sum(c, sh); };
    auto mass = [&](float tau) { float s = 0.f; for (int i = tid; i < V; i += n) { const float l = L[i]; if (l >= tau) s += __expf(l - m); } return blk_sum(s, sh); };
    float thr = -INFINITY;
    if (top_k > 0 && top_k < V) {   // 最大的 τ 使 ≥τ 的个数 ≥ k
        float lo = m - 60.f, hi = m;
        for (int k = 0; k < 30; ++k) { const float mid = 0.5f * (lo + hi); if (count(mid) >= (float) top_k) lo = mid; else hi = mid; }
        thr = lo;
    }
    if (top_p < 1.f) {
        const float Z = mass(thr), want = top_p * Z;
        float lo = fmaxf(thr, m - 60.f), hi = m;
        for (int k = 0; k < 30; ++k) { const float mid = 0.5f * (lo + hi); if (mass(mid) >= want) lo = mid; else hi = mid; }
        thr = fmaxf(thr, lo);
    }
    if (min_p > 0.f) thr = fmaxf(thr, m + logf(min_p));
    const float it = 1.f / temp;
    const int per = (V + n - 1) / n, c0 = tid * per, c1 = min(V, c0 + per);
    float s = 0.f;
    for (int i = c0; i < c1; ++i) { const float l = L[i]; if (l >= thr) s += __expf((l - m) * it); }
    pre[tid] = s;
    __syncthreads();
    for (int o = 1; o < n; o <<= 1) { const float v = tid >= o ? pre[tid - o] : 0.f; __syncthreads(); pre[tid] += v; __syncthreads(); }
    const float Z = pre[n - 1], x = uu * Z;
    const float before = tid ? pre[tid - 1] : 0.f;
    if (x >= before && (x < pre[tid] || tid == n - 1) && s > 0.f) {
        float acc = before; int pick = -1;
        for (int i = c0; i < c1; ++i) { const float l = L[i]; if (l >= thr) { acc += __expf((l - m) * it); pick = i; if (acc > x) break; } }
        *out = pick;
    }
}
// 旧版：每行 60 多遍全词表扫描（二分 top_k / top_p 阈值）
__global__ void __launch_bounds__(1024) k_sample(const float * __restrict__ logits, int V, int ld, float temp, int top_k, float top_p, float min_p,
        const float * __restrict__ u, int32_t * __restrict__ out) {
    // 与 llama.cpp 默认采样链一致：top_k → top_p → min_p 都按原始 logit（温度 1）筛，最后才按温度抽样
    __shared__ float sh[32];
    __shared__ float pre[1024];
    const float * L = logits + (size_t) blockIdx.x * ld;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, L[i]);
    m = blk_max(m, sh);
    sample_row_scan(L, V, m, temp, top_k, top_p, min_p, u[blockIdx.x], out + blockIdx.x, sh, pre);
}
// 新版（top_k ≤ 1024）：一遍直方图定出 top_k 所在的桶，一遍把候选收进共享内存，之后只在候选里算
// 全词表只扫 3 遍；候选超过 SAMP_CAP（极端并列）时退回旧版
#define SAMP_CAP 2048
__global__ void __launch_bounds__(1024) k_sample_k(const float * __restrict__ logits, int V, int ld, float temp, int top_k, float top_p, float min_p,
        const float * __restrict__ u, int32_t * __restrict__ out) {
    __shared__ float sh[32];
    __shared__ float pre[1024];
    __shared__ unsigned hist[1024];
    __shared__ float cv[SAMP_CAP];
    __shared__ int ci[SAMP_CAP];
    __shared__ float cm[SAMP_CAP];
    __shared__ int s_cnt, s_bin, s_over;
    const float * L = logits + (size_t) blockIdx.x * ld;
    const int n = blockDim.x, tid = threadIdx.x;
    float m = -INFINITY;
    for (int i = tid; i < V; i += n) m = fmaxf(m, L[i]);
    m = blk_max(m, sh);
    hist[tid] = 0;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    // 桶宽 1/16：d = m - l ∈ [0, 64)
    for (int i = tid; i < V; i += n) { const float d = m - L[i]; if (d < 64.f) atomicAdd(&hist[min(1023, (int) (d * 16.f))], 1u); }
    __syncthreads();
    if (tid == 0) {
        unsigned c = 0; int B = 1023;
        for (int b = 0; b < 1024; ++b) { c += hist[b]; if (c >= (unsigned) top_k) { B = b; break; } }
        s_bin = B; s_over = c > SAMP_CAP;
    }
    __syncthreads();
    if (s_over) { sample_row_scan(L, V, m, temp, top_k, top_p, min_p, u[blockIdx.x], out + blockIdx.x, sh, pre); return; }
    const int B = s_bin;
    for (int i = tid; i < V; i += n) { const float d = m - L[i]; if (d < 64.f && min(1023, (int) (d * 16.f)) <= B) { const int k = atomicAdd(&s_cnt, 1); cv[k] = L[i]; ci[k] = i; } }
    __syncthreads();
    const int N = s_cnt;
    // top_k 阈值 = 第 k 大的值（并列全保留）：名次 < k 的候选里取最小
    float tk = INFINITY;
    for (int t = tid; t < N; t += n) { const float v = cv[t]; int r = 0; for (int j = 0; j < N; ++j) r += cv[j] > v; if (r < top_k) tk = fminf(tk, v); }
    float thr = -blk_max(-tk, sh);
    if (top_p < 1.f) {   // 按温度 1 的概率质量：最大的 τ 使 ≥τ 的质量 ≥ top_p·Z
        float z = 0.f;
        for (int t = tid; t < N; t += n) { const float v = cv[t]; if (v >= thr) z += __expf(v - m); }
        const float want = top_p * blk_sum(z, sh);
        float best = -INFINITY;
        for (int t = tid; t < N; t += n) {
            const float v = cv[t]; if (v < thr) continue;
            float ms = 0.f; for (int j = 0; j < N; ++j) { const float w = cv[j]; if (w >= v) ms += __expf(w - m); }
            if (ms >= want) best = fmaxf(best, v);
        }
        thr = fmaxf(thr, blk_max(best, sh));
    }
    if (min_p > 0.f) thr = fmaxf(thr, m + logf(min_p));
    const float it = 1.f / temp;
    for (int t = tid; t < N; t += n) cm[t] = cv[t] >= thr ? __expf((cv[t] - m) * it) : 0.f;
    __syncthreads();
    // 按词表下标顺序累加（与旧版一致、可复现）：每个候选算出下标比它小的权重和
    float z = 0.f; for (int t = tid; t < N; t += n) z += cm[t];
    const float x = u[blockIdx.x] * blk_sum(z, sh);
    int hit = -1, last = -1;
    for (int t = tid; t < N; t += n) {
        if (cm[t] <= 0.f) continue;
        const int id = ci[t]; float before = 0.f; bool is_last = true;
        for (int j = 0; j < N; ++j) { if (ci[j] < id) before += cm[j]; else if (ci[j] > id && cm[j] > 0.f) is_last = false; }
        if (x >= before && x < before + cm[t]) hit = id;
        if (is_last) last = id;
    }
    if (last >= 0) out[blockIdx.x] = last;   // 兜底：x 落在浮点误差的缝里时取最后一个
    __syncthreads();
    if (hit >= 0) out[blockIdx.x] = hit;
}
// 连猜：取本次 MTP 的 argmax（子词表下标→原 id）记为第 k 个草稿，并作为下一次的输入 token，位置接在上次末位之后
__global__ void k_chain_take(const int32_t * am, const int32_t * subids, int32_t * chain, int k, int32_t * tok, int32_t * pos, int t_prev) {
    const int id = subids ? subids[am[0]] : am[0];
    chain[k] = id; tok[0] = id; pos[0] = pos[t_prev - 1] + 1;
}
// 融合 MTP：MTP 的输入 token = 主模型各位置的 argmax，位置后移一格
__global__ void k_mtp_shift(const int32_t * am, int32_t * tok, int32_t * pos, int T) { if ((int) threadIdx.x < T) { tok[threadIdx.x] = am[threadIdx.x]; pos[threadIdx.x] += 1; } }
#define HON6_TSW8(T, EXPR) switch (T) { case 1: { constexpr int TT = 1; EXPR; } break; case 2: { constexpr int TT = 2; EXPR; } break; \
                                       case 3: { constexpr int TT = 3; EXPR; } break; case 4: { constexpr int TT = 4; EXPR; } break; \
                                       case 5: { constexpr int TT = 5; EXPR; } break; case 6: { constexpr int TT = 6; EXPR; } break; \
                                       case 7: { constexpr int TT = 7; EXPR; } break; default: { constexpr int TT = 8; EXPR; } break; }
#define HON6_TSW(T, EXPR) switch (T) { case 1: { constexpr int TT = 1; EXPR; } break; case 2: { constexpr int TT = 2; EXPR; } break; \
                                       case 3: { constexpr int TT = 3; EXPR; } break; case 4: { constexpr int TT = 4; EXPR; } break; \
                                       case 5: { constexpr int TT = 5; EXPR; } break; case 6: { constexpr int TT = 6; EXPR; } break; \
                                       case 7: { constexpr int TT = 7; EXPR; } break; case 8: { constexpr int TT = 8; EXPR; } break; \
                                       case 9: { constexpr int TT = 9; EXPR; } break; case 10: { constexpr int TT = 10; EXPR; } break; \
                                       case 11: { constexpr int TT = 11; EXPR; } break; case 12: { constexpr int TT = 12; EXPR; } break; \
                                       case 13: { constexpr int TT = 13; EXPR; } break; case 14: { constexpr int TT = 14; EXPR; } break; \
                                       case 15: { constexpr int TT = 15; EXPR; } break; default: { constexpr int TT = 16; EXPR; } break; }

#include "llama.h"
#include <random>
#include <stdexcept>
#include <mutex>
#include <ctime>
#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"
#include "llama-model.h"
// 状态迁移要读 llama.cpp 内存里的各层张量（KV 缓存的层表是私有成员）
#define private public
#define protected public
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid.h"
#include "llama-context.h"
#undef private
#undef protected
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <array>
#include <chrono>
#include <algorithm>
#include <initializer_list>
#include <map>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP 错误 %s @%s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using namespace hon6;

static int64_t rb(const ggml_tensor * t) { return ggml_row_size(t->type, t->ne[0]); }
// 测速用：伪随机填充（索引键），让选前 k 的代价接近真实
static __global__ void k_fill_rand(float * p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 2654435761u ^ seed; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = ((x & 0xFFFF) / 65536.f - 0.5f) * 0.2f;
    }
}
// 清零走默认流且是异步的，计算流是非阻塞流、不会等它：必须同步，否则清零可能晚于第一次前向，冲掉刚写的状态（12-07 查出的随机错误）
template <typename T> static T * dalloc(size_t n) { void * p; CK(hipMalloc(&p, n * sizeof(T))); CK(hipMemset(p, 0, n * sizeof(T))); CK(hipDeviceSynchronize()); return (T *) p; }

static __global__ void ple_gate_kernel(const float * keyn, const float * qn, const float * val, float * gated, int n) {
    __shared__ float sh[32];
    const int s = blockIdx.x;
    float d = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d += keyn[s * n + i] * qn[s * n + i];
    d = block_sum(d, sh) / sqrtf((float) n);
    const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float g = sigmoidf(d > 0.f ? mag : (d < 0.f ? -mag : 0.f));
    for (int i = threadIdx.x; i < n; i += blockDim.x) gated[s * n + i] = val[i] * g;
}
static __global__ void ple_conv_kernel(const float * x, float * hist, const __half * w, float * out, int ch, int nh, int dil, int kern) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float y = __half2float(w[c * kern + kern - 1]) * x[c];
    for (int k = 0; k < kern - 1; ++k) y += __half2float(w[c * kern + k]) * hist[(int64_t) (k * dil) * ch + c];
    if (out) out[c] = siluf(y);
    for (int k = 0; k < nh - 1; ++k) hist[(int64_t) k * ch + c] = hist[(int64_t) (k + 1) * ch + c];
    hist[(int64_t) (nh - 1) * ch + c] = x[c];
}

// 旧的逐 token 矩阵乘（PLE 的 key/value 用）
template <typename Epi>
static void mv1(hipStream_t st, const ggml_tensor * w, int nrows, const float * x, Epi epi) {
    const int ncols = w->ne[0];
    switch (w->type) {
        case GGML_TYPE_Q4_K: matvec_launch<W_Q4_K, 1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        case GGML_TYPE_Q5_K: matvec_launch<W_Q5_K, 1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        case GGML_TYPE_Q6_K: matvec_launch<W_Q6_K, 1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        case GGML_TYPE_Q8_0: matvec_launch<W_Q8_0, 1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        case GGML_TYPE_BF16: matvec_launch<W_BF16, 1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        case GGML_TYPE_F32:  matvec_launch<W_F32,  1>(st, w->data, rb(w), nrows, ncols, x, ncols, epi); break;
        default: fprintf(stderr, "hon6t：不支持的权重类型 %s\n", ggml_type_name(w->type)); exit(1);
    }
}

struct Hon6T {
    const llama_model & m;
    const llama_hparams & hp;
    hipStream_t st;
    int n_embd, hc, hc_lr, n_layer, n_ctx, n_vocab;
    int n_head, n_head_kv, head_dim, n_rot;
    int idx_heads, idx_dim, kpool, top_pool;
    int ssm_nk, ssm_nv, ssm_d, conv_ch, n_ff;
    float eps, rope_base;
    int ple_layer = -1;
    int il_mtp;              // MTP 层号（= n_layer）

    // 每 token 的缓冲（[TMAX][...]）
    int32_t * d_tok, * d_pos;
    float * res, * res_m, * rmsv, * lo, * mixed, * qkvz, * ba, * gdn_out, * qfull, * kv_k, * kv_v, * qn, * kn, * iq, * iqn, * ikraw;
    float * score, * attn_o, * moe_logit, * moe_w, * sg, * gs, * us, * logits, * emb;
    _Float16 * xn16, * mixed16, * gdn16, * attn16, * h16, * eh16;
    int32_t * sel, * moe_ids, * d_argmax;
    unsigned long long * d_amax;
    MoeRoute * d_route;
    int32_t * d_slot;
    // 预取流
    hipStream_t st2;
    std::vector<hipEvent_t> evs; size_t ev_i = 0;
    int * d_sink;
    int pf_grid = getenv("HON6_PFG") ? atoi(getenv("HON6_PFG")) : 40;
    bool pf_on = getenv("HON6_PF") && atoi(getenv("HON6_PF")) == 1;
    int32_t * pin_tok, * pin_pos, * pin_arg;  // 锁页主机缓冲
    unsigned long long * d_amax2 = nullptr; int32_t * d_argmax2 = nullptr;   // 融合 MTP 的逐行草稿
    float * pin_emb = nullptr;
    // 线性注意力状态：每层 TMAX+1 个槽轮转
    std::vector<std::array<float *, TMAX + 1>> ssm, conv;
    std::vector<float *> gdn_pend;
    // DeltaNet 延迟提交：状态只存一份，每步开头补上一步被接受的 token（每步读写状态各一次，与 T 无关）；HON6_GDN_LAZY=0 退回逐 token 快照
    const bool gdn_lazy = !getenv("HON6_GDN_LAZY") || atoi(getenv("HON6_GDN_LAZY"));
    int npend = 0;
    int slot = 0;
    // 注意力缓存（含 MTP 层）
    std::vector<__half *> kc, vc;
    std::vector<float *> idx_raw, idx_pool;
    std::vector<_Float16 *> idx_pool16;
    // PLE
    _Float16 * ple_emb16 = nullptr; float * ple_keyT = nullptr, * ple_valT = nullptr;
    float * ple_emb, * ple_key, * ple_val, * ple_keyn, * ple_qn, * ple_gated, * ple_norm, * ple_hist, * ple_hist_bak, * ple_conv;
    std::vector<float> h_emb;
    std::vector<int32_t> hist_tok;
    int pos = 0;             // 已提交的 token 数
    float * apart = nullptr; float2 * apml = nullptr; unsigned * acnt = nullptr;   // 生成注意力分段结果
    float * R = nullptr;     // 当前前向作用的残差（res 或 res_m）
    struct Grp { int seq, r0, T; };
    std::vector<Grp> grps;   // 多路前向：每一路占的行段；空 = 单路（当前这一路占全部 T 行）

    explicit Hon6T(const llama_model & model, int ctx) : m(model), hp(model.hparams), n_ctx(ctx) {
        CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        n_embd = hp.n_embd; hc = hp.dsv4_hc_mult; hc_lr = hp.hc_low_rank; n_layer = hp.n_layer(); il_mtp = n_layer;
        n_head = hp.n_head(); n_head_kv = hp.n_head_kv(); head_dim = hp.n_embd_head_k(); n_rot = hp.n_rot();
        idx_heads = hp.indexer_n_head; idx_dim = hp.indexer_head_size; kpool = hp.indexer_kpool; top_pool = hp.indexer_top_k / std::max(1u, hp.indexer_kpool);
        ssm_nk = hp.ssm_n_group; ssm_nv = hp.ssm_dt_rank; ssm_d = hp.ssm_d_state;
        conv_ch = ssm_d * ssm_nk * 2 + ssm_d * ssm_nv; n_ff = hp.n_ff_exp();
        eps = hp.f_norm_rms_eps; rope_base = hp.rope_freq_base_train;
        n_vocab = m.output->ne[1];
        for (int il = 0; il < n_layer; ++il) if (hp.is_ple(il)) ple_layer = il;
        if (n_embd != NE || hc != HC || hc_lr + hc != LOS || n_ff != 512 || (int) hp.n_ff_shexp != n_ff) { throw std::runtime_error("hon6t：维度不符（只支持千问4-35B-A3B）"); }
        // 生成内核按每超级块字节数在内核里选格式（q4_K/q5_K/q6_K/q8_0），dense4 与 Q4_K_XL 等混合配方都能跑
        for (int il = 0; il < n_layer; ++il) {
            const auto & L = m.layers[il];
            auto need = [&](const ggml_tensor * t, std::initializer_list<ggml_type> ok, const char * nm) {
                if (!t) return;
                for (ggml_type ty : ok) if (t->type == ty) return;
                char b[160]; snprintf(b, sizeof b, "hon6t：第 %d 层 %s 是 %s，生成内核不支持", il, nm, ggml_type_name(t->type));
                throw std::runtime_error(b);
            };
            const auto KQ = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS};
            need(L.ffn_gate_exps, KQ, "ffn_gate_exps"); need(L.ffn_up_exps, KQ, "ffn_up_exps"); need(L.ffn_down_exps, KQ, "ffn_down_exps");
            need(L.ffn_down_shexp, KQ, "ffn_down_shexp"); need(L.hc_attn_up, KQ, "hc_attn_up"); need(L.hc_ffn_up, KQ, "hc_ffn_up");
            if (L.ffn_gate_exps && L.ffn_up_exps && L.ffn_gate_exps->type != L.ffn_up_exps->type) { char b[96]; snprintf(b, sizeof b, "hon6t：第 %d 层 gate/up 格式不同", il); throw std::runtime_error(b); }
            // 可选的 k8_moe_gu（HON6_GU8）和 k9_moe_down（HON6_DS）仍写死 dense4 格式
            if ((L.ffn_gate_exps && L.ffn_gate_exps->type != GGML_TYPE_Q5_K) || (L.ffn_down_exps && L.ffn_down_exps->type != GGML_TYPE_Q6_K) ||
                (L.ffn_down_shexp && L.ffn_down_shexp->type != GGML_TYPE_Q4_K)) dense4 = false;
        }
        if (!dense4) { gu8 = false; ds_ok = false; }
        if (m.tok_embd->type != GGML_TYPE_Q4_K && m.tok_embd->type != GGML_TYPE_IQ4_NL && m.tok_embd->type != GGML_TYPE_Q8_0) { char b[96]; snprintf(b, sizeof b, "hon6t：词嵌入格式 %s 不支持", ggml_type_name(m.tok_embd->type)); throw std::runtime_error(b); }
        const bool has_mtp = (int) m.layers.size() > il_mtp && m.layers[il_mtp].nextn.eh_proj != nullptr;
        fprintf(stderr, "hon6t：%d 层 + MTP %s，上下文 %d\n", n_layer, has_mtp ? "有" : "无", n_ctx);
        if (!has_mtp) il_mtp = -1;

        if (!getenv("HON6_R32")) for (int il = 0; il < (int) m.layers.size(); ++il) {
            const ggml_tensor * w = m.layers[il].ffn_gate_inp;
            if (!w || w->type != GGML_TYPE_F32) { router16.push_back(nullptr); continue; }
            const int64_t n = ggml_nelements(w);
            _Float16 * d = dalloc<_Float16>(n);
            CK(hipDeviceSynchronize());
            k_f32_to_f16<<<256, 256, 0, st>>>((const float *) w->data, d, n);
            router16.push_back(d);
        }
        CK(hipStreamSynchronize(st));
        for (const auto & L : m.layers) { to_h16(L.index_q_proj); to_h16(L.index_k_proj); }
        load_sub_vocab();
        const int T = TMAX;
        d_tok = dalloc<int32_t>(T); d_pos = dalloc<int32_t>(T);
        res = dalloc<float>(T * HD); res_m = dalloc<float>(T * HD); rmsv = dalloc<float>(T * HC); lo = dalloc<float>(T * LOS);
        mixed = dalloc<float>(T * NE); xn16 = dalloc<_Float16>(T * HD); mixed16 = dalloc<_Float16>(T * NE);
        qkvz = dalloc<float>(T * (conv_ch + ssm_d * ssm_nv)); ba = dalloc<float>(T * 2 * ssm_nv);
        gdn_out = dalloc<float>(T * ssm_d * ssm_nv); gdn16 = dalloc<_Float16>(T * ssm_d * ssm_nv);
        qfull = dalloc<float>(T * 2 * n_head * head_dim); kv_k = dalloc<float>(T * n_head_kv * head_dim); kv_v = dalloc<float>(T * n_head_kv * head_dim);
        qn = dalloc<float>(T * n_head * head_dim); kn = dalloc<float>(T * n_head_kv * head_dim);
        iq = dalloc<float>(T * idx_heads * idx_dim); iqn = dalloc<float>(T * idx_heads * idx_dim); ikraw = dalloc<float>(T * idx_dim);
        score = dalloc<float>((size_t) T * (n_ctx / kpool + 1)); sel = dalloc<int32_t>(T * top_pool);
        apart = dalloc<float>((size_t) T * n_head * K8_MAXSEG * head_dim); apml = dalloc<float2>((size_t) T * n_head * K8_MAXSEG); acnt = dalloc<unsigned>(64);
        attn_o = dalloc<float>(T * n_head * head_dim); attn16 = dalloc<_Float16>(T * n_head * head_dim);
        moe_logit = dalloc<float>(T * hp.n_expert); moe_w = dalloc<float>(T * 8); moe_ids = dalloc<int32_t>(T * 8);
        sg = dalloc<float>(T); gs = dalloc<float>(T * n_ff); us = dalloc<float>(T * n_ff); h16 = dalloc<_Float16>(T * 9 * n_ff);
        logits = dalloc<float>((size_t) T * n_vocab); d_argmax = dalloc<int32_t>(T); d_amax = dalloc<unsigned long long>(T); d_amax2 = dalloc<unsigned long long>(T); d_argmax2 = dalloc<int32_t>(T); d_chain = dalloc<int32_t>(TMAX); d_route = dalloc<MoeRoute>(1); d_slot = dalloc<int32_t>(2); d_sink = dalloc<int>(1);
        CK(hipStreamCreateWithFlags(&st2, hipStreamNonBlocking));
        CK(hipHostMalloc(&pin_tok, 64)); CK(hipHostMalloc(&pin_pos, 128)); CK(hipHostMalloc(&pin_arg, 128));
        emb = dalloc<float>(T * NE); eh16 = dalloc<_Float16>(T * HC * 2 * NE);
        const int nl = n_layer + 1;
        ssm.resize(nl); conv.resize(nl); gdn_pend.assign(nl, nullptr);
        kc.assign(nl, nullptr); vc.assign(nl, nullptr); idx_raw.assign(nl, nullptr); idx_pool.assign(nl, nullptr); idx_pool16.assign(nl, nullptr);
        for (int il = 0; il < nl; ++il) {
            if (il < n_layer && hp.is_recr(il)) {
                for (int s = 0; s <= TMAX; ++s) { ssm[il][s] = (s == 0 || !gdn_lazy) ? dalloc<float>((size_t) ssm_nv * ssm_d * ssm_d) : nullptr; conv[il][s] = dalloc<float>((size_t) 3 * conv_ch); }
                gdn_pend[il] = dalloc<float>((size_t) TMAX * ssm_nv * 257);
            } else if (il < n_layer || il_mtp >= 0) {
                kc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                vc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                idx_raw[il] = dalloc<float>((size_t) n_ctx * idx_dim);
                idx_pool[il] = dalloc<float>((size_t) (n_ctx / kpool + 1) * idx_dim);
                idx_pool16[il] = dalloc<_Float16>((size_t) (n_ctx / kpool + 1) * idx_dim);
            }
        }
        if (ple_layer >= 0) {
            const int pd = hp.ple_head_dim * hp.ple_n_heads;
            ple_emb = dalloc<float>(T * pd); ple_key = dalloc<float>(HD); ple_val = dalloc<float>(NE);
            ple_emb16 = dalloc<_Float16>((size_t) T * pd); ple_keyT = dalloc<float>((size_t) T * HD); ple_valT = dalloc<float>((size_t) T * NE);
            ple_keyn = dalloc<float>(HD); ple_qn = dalloc<float>(HD); ple_gated = dalloc<float>(HD); ple_norm = dalloc<float>(T * HD);
            const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
            ple_hist = dalloc<float>((size_t) hist * HD); ple_hist_bak = dalloc<float>((size_t) hist * HD); ple_conv = dalloc<float>(HD);
            h_emb.resize((size_t) T * pd);
            CK(hipHostMalloc(&pin_emb, (size_t) T * pd * 4));
        }
    }

    // ---------- 积木 ----------
    Mv3Seg seg(const ggml_tensor * w, int nrows, float * y, int ldy, int epi = EPI_STORE, float scale = 1.f) {
        const int rpw = nrows >= 8192 ? 2 : 1;
        return Mv3Seg{(const uint8_t *) w->data, rb(w), nrows, (int) w->type, epi, y, ldy, scale, rpw};
    }
    // ---------- 持久化融合：可融合阶段攒进 pa，遇到不可融合的内核或攒满时一次发射 ----------
    bool pmode = getenv("HON6_P") && atoi(getenv("HON6_P"));   // 常驻内核：只支持 T≤8，且 TMAX 改大后会卡死，勿开
    PArgs pa{}; int pa_T = 0, pa_nmv = 0, pgrid = 0;
    unsigned * pbar = dalloc<unsigned>(16);
    void p_flush() {
        if (pa.n_op == 0) return;
        pa.bar = pbar;
        HON6_TSW8(pa_T, (k_persist<TT><<<pgrid_for(TT), 256, 0, st>>>(pa)));
        pa = PArgs{}; pa_nmv = 0;
    }
    int pgrid_t[TMAX + 1] = {};
    template <int TT> int pgrid_calc() {
        int nb = 0; CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_persist<TT>, 256, 0));
        hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
        int g = nb * pr.multiProcessorCount;
        if (getenv("HON6_PG")) g = std::min(g, atoi(getenv("HON6_PG")));
        fprintf(stderr, "hon6t：持久内核 T=%d 每 WGP %d 块，网格 %d\n", TT, nb, g);
        return g;
    }
    int pgrid_for(int TT) {
        if (!pgrid_t[TT]) { HON6_TSW8(TT, (pgrid_t[TT] = pgrid_calc<TT>())); }
        return pgrid_t[TT];
    }
    POp & p_push(int T, int kind, int nb, bool mv = false) {
        if (pa.n_op && (pa_T != T || pa.n_op == PMAX_OP || (mv && pa_nmv == PMAX_MV))) p_flush();
        pa_T = T;
        POp & o = pa.op[pa.n_op++];
        o = POp{}; o.op = kind; o.nb = nb;
        return o;
    }
    template <int T>
    void mv_group_t(std::initializer_list<Mv3Seg> segs, const float * x, const _Float16 * x16, int K) {
        mv_group_v<T>(std::vector<Mv3Seg>(segs), x, x16, K);
    }
    template <int T>
    void mv_group_v(const std::vector<Mv3Seg> & segs, const float * x, const _Float16 * x16, int K) {
        Mv3Group g{}; int blk = 0;
        static const bool mvr = getenv("HON6_MVR") && atoi(getenv("HON6_MVR"));   // 多行版：寄存器溢出，实测不快，默认关
        static const bool wmv = !getenv("HON6_WMV") || atoi(getenv("HON6_WMV"));   // 多 token q4_K 稠密走 WMMA（每块 16 行）
        bool all12 = true; int n12 = 0; for (const auto & s : segs) { all12 = all12 && s.type == 12; n12 += s.type == 12; }
        // 混合格式组（如路由 f16 + 共享专家 q4_K、注意力 q4_K + q5_K + bf16）：q4_K 段拆出去走 WMMA，其余段另发一次
        static const bool wsplit = !getenv("HON6_WSPLIT") || atoi(getenv("HON6_WSPLIT"));
        if (wsplit && wmv && !all12 && n12 > 0 && T >= (getenv("HON6_WMV_T") ? atoi(getenv("HON6_WMV_T")) : 4) && !pmode && x16 && K % 256 == 0) {
            std::vector<Mv3Seg> a, b;
            for (const auto & s : segs) (s.type == 12 ? a : b).push_back(s);
            mv_group_v<T>(a, x, x16, K);
            mv_group_v<T>(b, x, x16, K);
            return;
        }
        static const int wmv_t = getenv("HON6_WMV_T") ? atoi(getenv("HON6_WMV_T")) : 4;   // T 达到这个数才走 WMMA（小 T 逐 token 点积更快）
        const bool use_wmv = wmv && (!getenv("HON6_MVW") || atoi(getenv("HON6_MVW"))) && T >= wmv_t && !pmode && x16 && all12 && K % 256 == 0 && (getenv("HON6_WMV_K") ? K >= atoi(getenv("HON6_WMV_K")) : true);
        for (auto s : segs) {
            if (T > 1 && mvr && !pmode && (s.type == 12 || s.type == 13 || s.type == 14 || s.type == 8)) s.rpw = MVR;
            if (use_wmv) s.rpw = 16;
            g.s[g.n] = s; g.blk_start[g.n] = blk; blk += s.rpw == 16 ? (s.nrows + 15) / 16 : (s.nrows + 8 * s.rpw - 1) / (8 * s.rpw); ++g.n;
        }
        g.blk_start[g.n] = blk; g.res = R; g.inj = lo + hc_lr; g.amax = d_amax;
        if (pmode) {
            POp & o = p_push(T, PO_MV, blk, true);
            pa.mg[pa_nmv] = g; o.ia = pa_nmv++; o.ib = K; o.p[0] = x; o.p[1] = x16;
            return;
        }
        static const int mvb = getenv("HON6_MVB") ? atoi(getenv("HON6_MVB")) : 0;
        const size_t shm = (size_t) T * K * 2;
        if (T > 1 && mvb > 0 && x16 && shm <= 60 * 1024 && blk > mvb) {
            k3_mv_group_s<T><<<mvb, 256, shm, st>>>(g, x, x16, K, blk);
            return;
        }
        static const bool mvw = !getenv("HON6_MVW") || atoi(getenv("HON6_MVW"));   // 同格式组走专用内核
        int wf = g.s[0].type;
        for (int i = 1; i < g.n; ++i) if (g.s[i].type != wf) wf = 0;
        if (g.s[0].rpw == 16) { k_wmv<T><<<blk, 256, 0, st>>>(g, x16, K); return; }   // WMMA 段（mv_group 里已按 16 行一块分好）
        if (mvw && T > 1 && x16) switch (wf) {
            case 12: k3_mv_group<T, 12><<<blk, 256, 0, st>>>(g, x, x16, K); return;
            case 13: k3_mv_group<T, 13><<<blk, 256, 0, st>>>(g, x, x16, K); return;
            case 14: k3_mv_group<T, 14><<<blk, 256, 0, st>>>(g, x, x16, K); return;
            case 8:  k3_mv_group<T, 8><<<blk, 256, 0, st>>>(g, x, x16, K); return;
        }
        k3_mv_group<T><<<blk, 256, 0, st>>>(g, x, x16, K);
    }
    void mv_group(int T, std::initializer_list<Mv3Seg> segs, const float * x, const _Float16 * x16, int K) {
        HON6_TSW(T, (mv_group_t<TT>(segs, x, x16, K)));
    }

    // MTP 草稿输出头只算高频词：子表 sub_out（行按 sub_ids 收集），argmax 后映射回原 id
    uint8_t * sub_out = nullptr; std::vector<int32_t> sub_ids; int n_sub = 0;
    int32_t * d_subids = nullptr; int32_t * d_chain = nullptr;   // 设备端连猜：子词表映射、每步草稿
    void load_sub_vocab() {
        static const std::string def = std::string(getenv("HOME")) + "/hon6/vocab/mix.txt.ids";
        const char * fp = getenv("HON6_MTP_VOCAB") ? getenv("HON6_MTP_VOCAB") : def.c_str();
        if (!strcmp(fp, "0") || il_mtp < 0) return;
        FILE * f = fopen(fp, "rb"); if (!f) return;
        n_sub = getenv("HON6_MTP_NV") ? atoi(getenv("HON6_MTP_NV")) : 65536;
        sub_ids.resize(n_sub);
        n_sub = (int) fread(sub_ids.data(), 4, n_sub, f); fclose(f);
        CK(hipMalloc(&d_subids, (size_t) n_sub * 4)); CK(hipMemcpy(d_subids, sub_ids.data(), (size_t) n_sub * 4, hipMemcpyHostToDevice));
        const int64_t rbo = rb(m.output);
        CK(hipMalloc(&sub_out, (size_t) n_sub * rbo));
        for (int i = 0; i < n_sub; ++i)
            CK(hipMemcpyAsync(sub_out + (size_t) i * rbo, (const uint8_t *) m.output->data + (size_t) sub_ids[i] * rbo, rbo, hipMemcpyDeviceToDevice, st));
        CK(hipStreamSynchronize(st));
        fprintf(stderr, "hon6t：MTP 草稿词表截到 %d\n", n_sub);
    }
    // f32/bf16 权重转 f16 副本（T 个 token 共用一次读取）
    std::map<const ggml_tensor *, _Float16 *> h16w;
    void to_h16(const ggml_tensor * w) {
        if (!w || getenv("HON6_R32") || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) || w->ne[1] < 8) return;
        const int64_t n = ggml_nelements(w);
        _Float16 * d = dalloc<_Float16>(n);
        CK(hipDeviceSynchronize());
        if (w->type == GGML_TYPE_F32) k_f32_to_f16<<<256, 256, 0, st>>>((const float *) w->data, d, n);
        else k_bf16_to_f16<<<256, 256, 0, st>>>((const uint16_t *) w->data, d, n);
        CK(hipStreamSynchronize(st));
        h16w[w] = d;
    }
    Mv3Seg segh(const ggml_tensor * w, int nrows, float * y, int ldy) {
        auto it = h16w.find(w);
        if (it == h16w.end()) return seg(w, nrows, y, ldy);
        return Mv3Seg{(const uint8_t *) it->second, w->ne[0] * 2, nrows, 1, EPI_STORE, y, ldy, 1.f, 1};
    }
    std::vector<_Float16 *> router16;
    Mv3Seg seg_router(int il) {
        const ggml_tensor * w = m.layers[il].ffn_gate_inp;
        if (il < (int) router16.size() && router16[il]) return Mv3Seg{(const uint8_t *) router16[il], w->ne[0] * 2, (int) hp.n_expert, 1, EPI_STORE, moe_logit, (int) hp.n_expert, 1.f, 1};
        return seg(w, hp.n_expert, moe_logit, hp.n_expert);
    }
    int n_empty = getenv("HON6_EMPTY") ? atoi(getenv("HON6_EMPTY")) : 0;
    bool hc5 = !getenv("HON6_HC4");
    bool attn7 = !getenv("HON6_ATTN6");
    bool gu6 = !getenv("HON6_GU3");
    bool lb10 = getenv("HON6_LB") && atoi(getenv("HON6_LB"));
    int gu_grid10 = getenv("HON6_GU") ? atoi(getenv("HON6_GU")) : 512;
    unsigned * lbcnt = dalloc<unsigned>(4);
    bool gu8 = getenv("HON6_GU8") && atoi(getenv("HON6_GU8"));
    bool dense4 = true, ds_ok = true;   // 全部是 dense4 配方时才允许写死格式的可选内核
    float * gu_buf = dalloc<float>(2 * 8 * TMAX * 512 * TMAX);
    float * lo4 = dalloc<float>(HC * TMAX * LOS);
    void hc_mix(int T, const ggml_tensor * w_norm, const ggml_tensor * w_down, const ggml_tensor * w_up, bool inject) {
        static const int upm_grid = getenv("HON6_UPM") ? atoi(getenv("HON6_UPM")) : 64;   // up_mix 块数（块内跨步循环；256 块时每块都重复 silu 暂存，64 最快）
        const int nlo = inject ? LOS : hc_lr;
        if (hc5 && pmode) {
            POp & d = p_push(T, PO_HC_DOWN, (nlo + 8 * HC_RPW - 1) / (8 * HC_RPW) * HC);
            d.p[0] = R; d.p[1] = w_norm->data; d.p[2] = w_down->data; d.p[3] = lo4; d.p[4] = rmsv; d.ia = nlo; d.la = rb(w_down); d.f = eps;
            POp & u = p_push(T, PO_HC_UP, NE / 8);
            u.p[0] = lo; u.p[1] = w_up->data; u.p[2] = R; u.p[3] = rmsv; u.p[4] = w_norm->data; u.p[5] = mixed; u.p[6] = mixed16; u.p[7] = lo4; u.p[8] = lo;
            u.la = rb(w_up); u.ia = nlo;
            return;
        }
        if (hc5) {
            // k5 的 LDS 按 T 份输入定尺寸，T>8 放不下：每 8 个 token 发射一次
            for (int t0 = 0; t0 < T; t0 += 8) { const int tn = std::min(8, T - t0);
                // T≥3 时每波 4 行：块数少、每块重复的前段（读残差、RMS、转 f16）少（写代码 +2.6%）；T≤2 每波 1 行并行度更好
                if (tn >= 3 && !HON6_DBG_K5OLD) { HON6_TSW8(tn, (k5_hc_down<TT, 4><<<dim3((nlo + 31) / 32, HC), 256, 0, st>>>(R + (size_t) t0 * HD, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo4 + (size_t) t0 * LOS, rmsv + (size_t) t0 * HC, eps))); }
                else { HON6_TSW8(tn, (k5_hc_down<TT, 1><<<dim3((nlo + 7) / 8, HC), 256, 0, st>>>(R + (size_t) t0 * HD, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo4 + (size_t) t0 * LOS, rmsv + (size_t) t0 * HC, eps))); } }
            // T>8 时寄存器溢出：每 8 个 token 发射一次（升维权重小，重复读命中缓存）
            for (int t0 = 0; t0 < T; t0 += 8) { const int tn = std::min(8, T - t0);
                HON6_TSW8(tn, (k3_hc_up_mix<TT><<<upm_grid, 256, 0, st>>>(lo + (size_t) t0 * LOS, (const uint8_t *) w_up->data, rb(w_up), R + (size_t) t0 * HD, rmsv + (size_t) t0 * HC, (const float *) w_norm->data,
                    mixed + (size_t) t0 * NE, mixed16 + (size_t) t0 * NE, lo4 + (size_t) t0 * LOS, lo + (size_t) t0 * LOS, nlo))); }
            return;
        }
        if (T == 1) k4_hc_down<1><<<(nlo + 7) / 8, 256, 0, st>>>(R, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        else if (T == 2) k4_hc_down<2><<<(nlo + 7) / 8, 256, 0, st>>>(R, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        else {
            k3_hc_prep<<<T, 256, 0, st>>>(R, (const float *) w_norm->data, xn16, rmsv, eps);
            HON6_TSW(T, (k3_hc_down<TT><<<(nlo + 7) / 8, 256, 0, st>>>(xn16, (const uint8_t *) w_down->data, rb(w_down), nlo, lo)));
        }
        HON6_TSW(T, (k3_hc_up_mix<TT><<<upm_grid, 256, 0, st>>>(lo, (const uint8_t *) w_up->data, rb(w_up), R, rmsv, (const float *) w_norm->data, mixed, mixed16)));
    }

    void layer_linear(int T, int il) {
        const auto & L = m.layers[il];
        const int nz = ssm_d * ssm_nv, qs = conv_ch + nz;
        mv_group(T, {seg(L.wqkv_z, qs, qkvz, qs), seg(L.ssm_beta_alpha_cat, 2 * ssm_nv, ba, 2 * ssm_nv)}, mixed, mixed16, NE);
        if (pf_next >= 0) prefetch(pf_next);
        const int ng = grps.empty() ? 1 : (int) grps.size();
        for (int gi = 0; gi < ng; ++gi) {
        int r0 = 0, Tg = T;
        if (!grps.empty()) { use_seq(grps[gi].seq); r0 = grps[gi].r0; Tg = grps[gi].T; }
        GdnT a{};
        a.qkvz = qkvz + (size_t) r0 * qs; a.qs = qs; a.ba = ba + (size_t) r0 * 2 * ssm_nv; a.bs = 2 * ssm_nv;
        a.conv_w = (const float *) L.ssm_conv1d->data;
        for (int s = 0; s <= TMAX; ++s) { a.conv_base[s] = conv[il][s]; a.s_base[s] = ssm[il][s]; }
        a.slot = d_slot;
        a.dt_bias = (const float *) L.ssm_dt->data; a.ssm_a = (const float *) L.ssm_a->data; a.norm_w = (const float *) L.ssm_norm->data;
        a.out = gdn_out + (size_t) r0 * nz; a.out16 = gdn16 + (size_t) r0 * nz;
        a.n_k = ssm_nk; a.n_v = ssm_nv; a.conv_ch = conv_ch; a.T = Tg; a.eps = eps;
        a.S = ssm[il][0]; a.pend = gdn_pend[il];
        p_flush();
        static const int gdn_nr = getenv("HON6_GDN_NR") ? atoi(getenv("HON6_GDN_NR")) : 4;
        if (gdn_lazy) k4_gdn<<<ssm_nv, 512, 0, st>>>(a);
        else if (gdn_nr == 8) k8_gdn<8><<<ssm_nv, 1024, 0, st>>>(a);
        else k3_gdn<<<ssm_nv, 512, 0, st>>>(a);
        }
        mv_group(T, {seg(L.ssm_out, NE, nullptr, 0, EPI_HCPOST)}, gdn_out, gdn16, nz);
    }

    // p0：第一个 token 的位置
    void layer_attn(int T_all, int il) {
        const int T = T_all;
        const auto & L = m.layers[il];
        const int qd = n_head * head_dim, kvd = n_head_kv * head_dim, iqd = idx_heads * idx_dim;
        mv_group(T, {seg(L.wq, 2 * qd, qfull, 2 * qd), seg(L.wk, kvd, kv_k, kvd), seg(L.wv, kvd, kv_v, kvd),
                     segh(L.index_q_proj, iqd, iq, iqd), segh(L.index_k_proj, idx_dim, ikraw, idx_dim)}, mixed, mixed16, NE);
        if (pf_next >= 0) prefetch(pf_next);
        const int sgrid = std::min(512, n_ctx / kpool / 8 + 1);
        const int64_t sstr = n_ctx / kpool + 1;
        p_flush();
        if (attn7) {
        const int ng = grps.empty() ? 1 : (int) grps.size();
        for (int gi = 0; gi < ng; ++gi) {
            int r0 = 0, T = T_all;
            if (!grps.empty()) { use_seq(grps[gi].seq); r0 = grps[gi].r0; T = grps[gi].T; }
            const int32_t * d_pos = this->d_pos + r0;
            float * qfull = this->qfull + (size_t) r0 * 2 * qd, * qn = this->qn + (size_t) r0 * qd, * kv_k = this->kv_k + (size_t) r0 * kvd, * kn = this->kn + (size_t) r0 * kvd;
            float * kv_v = this->kv_v + (size_t) r0 * kvd, * iq = this->iq + (size_t) r0 * iqd, * iqn = this->iqn + (size_t) r0 * iqd, * ikraw = this->ikraw + (size_t) r0 * idx_dim;
            float * score = this->score + (size_t) r0 * sstr; int32_t * sel = this->sel + (size_t) r0 * top_pool;
            float * attn_o = this->attn_o + (size_t) r0 * qd; _Float16 * attn16 = this->attn16 + (size_t) r0 * qd;
            AttnB ab{qfull, (const float *) L.attn_q_norm->data, qn, kv_k, (const float *) L.attn_k_norm->data, kn, kc[il], kv_v, vc[il],
                     iq, (const float *) L.index_q_norm->data, iqn, ikraw, idx_raw[il], idx_pool[il], (const float *) L.index_k_norm->data, d_pos,
                     n_head, n_head_kv, head_dim, n_rot, idx_heads, idx_dim, kpool, rope_base, eps};
            ab.idx_pool16 = idx_pool16[il];
            k7_attn_prep<<<dim3(n_head + n_head_kv + 1 + idx_heads + 1, T), 256, 0, st>>>(ab);
            if (!getenv("HON6_IDX7") && idx_dim == 128 && idx_heads == 4)
            {
                const dim3 g(std::min(1024, n_ctx / kpool / 32 + 1), T == 1 ? 1 : (T + 1) / 2);
                if (T == 1) k8_idx_score<1><<<g, 256, 0, st>>>(iqn, idx_pool16[il], score, sstr, d_pos, T, kpool, 1.f / sqrtf((float) idx_dim));
                else        k8_idx_score<2><<<g, 256, 0, st>>>(iqn, idx_pool16[il], score, sstr, d_pos, T, kpool, 1.f / sqrtf((float) idx_dim));
            }
            else
            k7_idx_score<<<dim3(sgrid, T), 256, 0, st>>>(iqn, idx_pool[il], score, sstr, d_pos, kpool, idx_heads, idx_dim, 1.f / sqrtf((float) idx_dim));
            static const bool v8 = !getenv("HON6_ATTN7");
            if (v8 && head_dim == 256 && n_head == 8 * n_head_kv) {
                k8_topk<<<T, 1024, 0, st>>>(score, sstr, d_pos, kpool, top_pool, sel);
                const int nseg = std::min(K8_MAXSEG, (top_pool * kpool + kpool + K8_SEG - 1) / K8_SEG);
                static const bool as2 = !getenv("HON6_AS1");
                static const bool afu = getenv("HON6_AFU") && atoi(getenv("HON6_AFU"));   // 融合合并：实测略慢，默认关
                if (afu) { k8_attn_fused<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart + (size_t) r0 * n_head * nseg * head_dim, apml + (size_t) r0 * n_head * nseg, n_head, n_head_kv, 1.f / sqrtf((float) head_dim),
                                 acnt, qfull, attn_o, attn16); }
                else if (as2) k8_attn_seg2<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart + (size_t) r0 * n_head * nseg * head_dim, apml + (size_t) r0 * n_head * nseg, n_head, n_head_kv, 1.f / sqrtf((float) head_dim));
                else k8_attn_seg<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart + (size_t) r0 * n_head * nseg * head_dim, apml + (size_t) r0 * n_head * nseg, n_head, n_head_kv, 1.f / sqrtf((float) head_dim));
                if (!afu) k8_attn_merge<<<dim3(n_head, T), 256, 0, st>>>(apart + (size_t) r0 * n_head * nseg * head_dim, apml + (size_t) r0 * n_head * nseg, nseg, qfull, attn_o, attn16, n_head);
            } else {
            k7_topk<<<T, 256, 0, st>>>(score, sstr, d_pos, kpool, top_pool, sel);
            k7_attn<<<dim3(n_head, T), head_dim, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, qfull, attn_o, attn16, n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim));
            }
        }
        } else {
        for (int t = 0; t < T; ++t) {
            const int32_t * dp = d_pos + t;
            k_norm_rope<<<n_head, 256, 0, st>>>(qfull + t * 2 * qd, 2 * head_dim, (const float *) L.attn_q_norm->data, qn + t * qd, head_dim, n_rot, dp, rope_base, eps);
            k_norm_rope<<<n_head_kv, 256, 0, st>>>(kv_k + t * kvd, head_dim, (const float *) L.attn_k_norm->data, kn + t * kvd, head_dim, n_rot, dp, rope_base, eps);
            k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kn + t * kvd, kc[il], dp, kvd);
            k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kv_v + t * kvd, vc[il], dp, kvd);
            k_norm_rope<<<idx_heads, 128, 0, st>>>(iq + t * iqd, idx_dim, (const float *) L.index_q_norm->data, iqn + t * iqd, idx_dim, n_rot, dp, rope_base, eps);
            k_idx_store<<<1, 128, 0, st>>>(ikraw + t * idx_dim, idx_raw[il], idx_pool[il], (const float *) L.index_k_norm->data, dp, idx_dim, kpool, n_rot, rope_base, eps);
        }
        for (int t = 0; t < T; ++t) {
            const int32_t * dp = d_pos + t;
            k_idx_score_p<<<sgrid, 256, 0, st>>>(iqn + t * iqd, idx_pool[il], score, dp, kpool, idx_heads, idx_dim, 1.f / sqrtf((float) idx_dim));
            k_topk_pools_p<<<1, 256, 0, st>>>(score, dp, kpool, top_pool, sel + t * top_pool);
            k_attn_decode<<<n_head, head_dim, 0, st>>>(qn + t * qd, kc[il], vc[il], sel + t * top_pool, -top_pool, kpool, dp, qfull + t * 2 * qd + head_dim, 2 * head_dim,
                                                       attn_o + t * qd, n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim), attn16 + t * qd);
        }
        }
        mv_group(T, {seg(L.wo, NE, nullptr, 0, EPI_HCPOST)}, attn_o, attn16, qd);
    }

    int pf_next = -1;   // 本层 FFN 路由之后要预取的层
    void layer_ffn(int T, int il) {
        const auto & L = m.layers[il];
        if (lb10 && !pmode) {
            Mv3Group g{}; int blk = 0;
            for (const auto & s : std::initializer_list<Mv3Seg>{seg_router(il), seg(L.ffn_gate_inp_shexp, 1, sg, 1),
                     seg(L.ffn_gate_shexp, n_ff, gs, n_ff), seg(L.ffn_up_shexp, n_ff, us, n_ff)}) { g.s[g.n] = s; g.blk_start[g.n] = blk; blk += (s.nrows + 8 * s.rpw - 1) / (8 * s.rpw); ++g.n; }
            g.blk_start[g.n] = blk; g.res = R; g.inj = lo + hc_lr; g.amax = d_amax;
            HON6_TSW(T, (k10_mv_route<TT><<<blk, 256, 0, st>>>(g, mixed, mixed16, NE, lbcnt, moe_logit, d_route, gs, us, sg, h16, n_ff)));
            HON6_TSW(T, (k10_moe_gu<TT><<<gu_grid10, 256, 0, st>>>(d_route, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                    rb(L.ffn_gate_exps), n_ff, mixed16, gu_buf, h16, lbcnt + 1)));
            HON6_TSW(T, (k3_moe_down<TT><<<256, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                    (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr)));
            return;
        }
        mv_group(T, {seg_router(il), seg(L.ffn_gate_inp_shexp, 1, sg, 1),
                     seg(L.ffn_gate_shexp, n_ff, gs, n_ff), seg(L.ffn_up_shexp, n_ff, us, n_ff)}, mixed, mixed16, NE);
        static const int gu_grid = getenv("HON6_GU") ? atoi(getenv("HON6_GU")) : 512;
        static const int dn_grid = getenv("HON6_DN") ? atoi(getenv("HON6_DN")) : 256;
        if (pmode && gu6) {
            POp & r = p_push(T, PO_ROUTE, 1); r.p[0] = moe_logit; r.p[1] = d_route; r.p[2] = gs; r.p[3] = us; r.p[4] = sg; r.p[5] = h16; r.ia = n_ff;
            POp & g = p_push(T, PO_GU, 0); g.p[0] = d_route; g.p[1] = L.ffn_gate_exps->data; g.p[2] = L.ffn_up_exps->data; g.p[3] = mixed16; g.p[4] = gu_buf;
            g.la = rb(L.ffn_gate_exps); g.ia = n_ff;
            POp & a = p_push(T, PO_ACT, 0); a.p[0] = d_route; a.p[1] = gu_buf; a.p[2] = h16; a.ia = n_ff;
            POp & d = p_push(T, PO_DOWN, 0); d.p[0] = L.ffn_down_exps->data; d.p[1] = d_route; d.p[2] = h16; d.p[3] = L.ffn_down_shexp->data; d.p[4] = R; d.p[5] = lo + hc_lr;
            d.la = rb(L.ffn_down_exps); d.lb = rb(L.ffn_down_shexp); d.ia = n_ff;
            return;
        }
        HON6_TSW(T, (k3_route<TT><<<1, 256, 0, st>>>(moe_logit, d_route, gs, us, sg, h16, n_ff)));
        if (gu8 && T <= 2) {
            HON6_TSW(T, (k8_moe_gu<TT><<<gu_grid, 256, 0, st>>>(d_route, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                    rb(L.ffn_gate_exps), n_ff, mixed16, h16)));
        } else if (gu6) {
            HON6_TSW(T, (k6_moe_gu<TT><<<gu_grid, 256, 0, st>>>(d_route, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                    rb(L.ffn_gate_exps), n_ff, mixed16, gu_buf)));
            HON6_TSW(T, (k6_moe_act<TT><<<8 * TMAX * n_ff / 256, 256, 0, st>>>(d_route, gu_buf, n_ff, h16)));
        } else
        HON6_TSW(T, (k3_moe_gu<TT><<<gu_grid, 256, 0, st>>>(d_route, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                rb(L.ffn_gate_exps), n_ff, mixed16, h16)));
        static const int dsplit = getenv("HON6_DS") ? atoi(getenv("HON6_DS")) : 1;
        if (ds_ok && (dsplit == 2 || dsplit == 4)) {
            const int nb = NE / (8 / dsplit);
            if (dsplit == 2) { HON6_TSW(T, (k9_moe_down<TT, 2><<<nb, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr))); }
            else { HON6_TSW(T, (k9_moe_down<TT, 4><<<nb, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr))); }
            return;
        }
        // T>8 时寄存器溢出：每 8 个 token 发射一次（第二批重读的专家权重多半还在缓存里）
        for (int t0 = 0; t0 < T; t0 += 8) { const int tn = std::min(8, T - t0);
            HON6_TSW8(tn, (k3_moe_down<TT><<<dn_grid, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16 + (size_t) t0 * 9 * n_ff, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R + (size_t) t0 * HD, lo + hc_lr + (size_t) t0 * LOS, t0))); }
    }


    // ---------- 预取 ----------
    hipEvent_t next_ev() {
        if (ev_i == evs.size()) { hipEvent_t e; CK(hipEventCreateWithFlags(&e, hipEventDisableTiming)); evs.push_back(e); }
        return evs[ev_i++];
    }
    // 第 il 层（il == n_layer 表示输出头的超连接，il == il_mtp 表示 MTP 层）的稠密权重，按使用顺序
    int pf_mode = getenv("HON6_PFM") ? atoi(getenv("HON6_PFM")) : 0;   // 0：只取层开头（hc + 大矩阵）；1：整层
    void dense_ranges(int il, PrefList & pl) {
        auto add = [&](const ggml_tensor * t) { if (t && pl.cnt < 24) { pl.p[pl.cnt] = (const uint8_t *) t->data; pl.n[pl.cnt] = ggml_nbytes(t); ++pl.cnt; } };
        if (il == n_layer && il_mtp != n_layer) { add(m.hc_head_down); add(m.hc_head_up); return; }
        const auto & L = m.layers[il];
        if (il == il_mtp) { add(L.nextn.eh_proj); }
        add(L.hc_attn_down_inject); add(L.hc_attn_up);
        if (il < n_layer && hp.is_recr(il)) { add(L.wqkv_z); add(L.ssm_beta_alpha_cat); if (pf_mode == 0) return; add(L.ssm_out); }
        else { add(L.wq); add(L.wk); add(L.wv); add(L.index_q_proj); add(L.index_k_proj); if (pf_mode == 0) return; add(L.wo); }
        add(L.hc_ffn_down_inject); add(L.hc_ffn_up);
        add(L.ffn_gate_inp); add(L.ffn_gate_inp_shexp); add(L.ffn_gate_shexp); add(L.ffn_up_shexp); add(L.ffn_down_shexp);
        if (il == il_mtp) { add(L.nextn.hc_head_down); add(L.nextn.hc_head_up); }
    }
    // 主流走到这里之后，预取流开始读 il 层
    void prefetch(int il) {
        p_flush();
        if (!pf_on) return;
        PrefList pl{}; dense_ranges(il, pl);
        hipEvent_t e = next_ev();
        CK(hipEventRecord(e, st));
        CK(hipStreamWaitEvent(st2, e, 0));
        k_prefetch<<<pf_grid, 256, 0, st2>>>(pl, d_sink);
    }
    void join_prefetch() {
        if (!pf_on) return;
        hipEvent_t e = next_ev();
        CK(hipEventRecord(e, st2));
        CK(hipStreamWaitEvent(st, e, 0));
    }
    // ---------- PLE ----------
    void ple_rows(const int32_t * toks, int T, int r0 = 0) {
        const int n_gram = hp.ple_ngram_size, per = hp.ple_heads_per_ngram, pd = hp.ple_head_dim * hp.ple_n_heads;
        const int64_t eos = hp.ple_eos_token_id;
        const ggml_tensor * tab = m.per_layer_tok_embd;
        const int64_t rbt = rb(tab);
        const auto * tr = ggml_get_type_traits(tab->type);
        std::vector<int32_t> seq(hist_tok.end() - std::min<size_t>(hist_tok.size(), 8), hist_tok.end());
        const int base = (int) seq.size();
        seq.insert(seq.end(), toks, toks + T);
        for (int t = 0; t < T; ++t) {
            int64_t ctx[8]; ctx[0] = seq[base + t];
            bool cut = false;
            for (int s = 1; s < n_gram; ++s) {
                const int idx = base + t - s;
                const int64_t v = cut || idx < 0 ? -1 : seq[idx];
                cut = cut || v < 0 || v == eos;
                ctx[s] = cut ? eos : v;
            }
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mh = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
                for (int j = 1; j < n; ++j) mh ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
                for (int g = 0; g < per; ++g) {
                    const int h = (n - 2) * per + g;
                    const int64_t row = (int64_t) (mh % hp.ple_head_vocab_sizes[h] + hp.ple_head_offsets[h]);
                    tr->to_float((const uint8_t *) tab->data + row * rbt, h_emb.data() + (size_t) t * pd + (size_t) h * hp.ple_head_dim, hp.ple_head_dim);
                }
            }
        }
        if (m.per_layer_tok_embd_s) for (int i = 0; i < T * pd; ++i) h_emb[i] *= m.per_layer_tok_embd_scale;
        memcpy(pin_emb + (size_t) r0 * pd, h_emb.data(), (size_t) T * pd * 4);
        CK(hipMemcpyAsync(ple_emb + (size_t) r0 * pd, pin_emb + (size_t) r0 * pd, (size_t) T * pd * 4, hipMemcpyHostToDevice, st));
    }
    void ple_apply(int T, int il) {
        p_flush();
        const auto & L = m.layers[il];
        const int pd = hp.ple_head_dim * hp.ple_n_heads;
        const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        static const bool ple_b = !getenv("HON6_PLE_B") || atoi(getenv("HON6_PLE_B"));   // key/value 对 T 个 token 一次算（逐 token 会重读权重 T 次）
        const bool batch = ple_b && T > 1 && pd % 256 == 0;
        if (batch) {
            k_f32_to_f16<<<(T * pd + 255) / 256, 256, 0, st>>>(ple_emb, ple_emb16, (int64_t) T * pd);
            mv_group(T, {seg(L.ple_key, HD, ple_keyT, HD), seg(L.ple_value, NE, ple_valT, NE)}, ple_emb, ple_emb16, pd);
        }
        const int ng = grps.empty() ? 1 : (int) grps.size();
        for (int gi = 0; gi < ng; ++gi) {
        int g0 = 0, g1 = T;
        if (!grps.empty()) { use_seq(grps[gi].seq); g0 = grps[gi].r0; g1 = g0 + grps[gi].T; }
        CK(hipMemcpyAsync(ple_hist_bak, ple_hist, (size_t) hist * HD * 4, hipMemcpyDeviceToDevice, st));
        for (int t = g0; t < g1; ++t) {
            float * rt = R + (size_t) t * HD;
            float * pk = ple_key, * pv = ple_val;
            if (batch) { pk = ple_keyT + (size_t) t * HD; pv = ple_valT + (size_t) t * NE; }
            else {
            mv1(st, L.ple_key, HD, ple_emb + t * pd, EpiStore{ple_key, HD});
            mv1(st, L.ple_value, NE, ple_emb + t * pd, EpiStore{ple_val, NE});
            }
            k_rms_norm<<<hc, 256, 0, st>>>(pk, (const float *) L.ple_norm_key->data, ple_keyn, NE, HD, eps);
            k_rms_norm<<<hc, 256, 0, st>>>(rt, (const float *) L.ple_norm_query->data, ple_qn, NE, HD, eps);
            ple_gate_kernel<<<hc, 256, 0, st>>>(ple_keyn, ple_qn, pv, ple_gated, NE);
            k_rms_norm<<<hc, 256, 0, st>>>(ple_gated, (const float *) L.ple_norm_conv->data, ple_norm + (size_t) t * HD, NE, HD, eps);
            ple_conv_kernel<<<(HD + 255) / 256, 256, 0, st>>>(ple_norm + (size_t) t * HD, ple_hist, (const __half *) L.ple_conv1d->data, ple_conv, HD, hist, hp.ple_ngram_size, hp.ple_conv_kernel);
            k_add2<<<(HD + 255) / 256, 256, 0, st>>>(rt, ple_gated, ple_conv, HD);
        }
        }
    }
    // 只接受了前 n 个：把 PLE 卷积历史退回去重放
    void ple_rollback(int n, int r0 = 0) {
        const auto & L = m.layers[ple_layer];
        const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        CK(hipMemcpyAsync(ple_hist, ple_hist_bak, (size_t) hist * HD * 4, hipMemcpyDeviceToDevice, st));
        for (int t = 0; t < n; ++t)
            ple_conv_kernel<<<(HD + 255) / 256, 256, 0, st>>>(ple_norm + (size_t) (r0 + t) * HD, ple_hist, (const __half *) L.ple_conv1d->data, nullptr, HD, hist, hp.ple_ngram_size, hp.ple_conv_kernel);
    }

    // ---------- HIP 图：同一个 key 的内核序列固定，录一次反复用 ----------
    std::map<int64_t, hipGraphExec_t> graphs;
    bool use_graph = !getenv("HON6_NOGRAPH");
    template <typename F> void run(int64_t key, F body) {
        if (!use_graph) { body(); p_flush(); return; }
        if (key < (1LL << 40)) key += (int64_t) cur_ms * 10000000;   // 多路前向的编号自带各路的路号   // 图里记的是缓冲地址：每一路的 MTP 缓存不同，分开录
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            hipGraph_t g;
            CK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
            body();
            p_flush();
            CK(hipStreamEndCapture(st, &g));
            hipGraphExec_t ex;
            CK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CK(hipGraphDestroy(g));
            it = graphs.emplace(key, ex).first;
        }
        CK(hipGraphLaunch(it->second, st));
    }
    void upload(const int32_t * toks, int T, int p0) {
        for (int t = 0; t < T; ++t) { pin_tok[t] = toks[t]; pin_pos[t] = p0 + t; }
        pin_pos[TMAX] = slot;   // 顺带传槽号、待补个数
        pin_pos[TMAX + 1] = npend;
        CK(hipMemcpyAsync(d_tok, pin_tok, T * 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_pos, pin_pos, T * 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_slot, pin_pos + TMAX, 8, hipMemcpyHostToDevice, st));
    }

    // ---------- 主模型前向：toks[0..T) 放在位置 pos..pos+T-1；结果 argmax → h_arg，残差留在 res ----------
    double th_up = 0, th_launch = 0, th_wait = 0; int th_n = 0;
    // fuse_mtp：主前向后在同一个图里接着对 T 个位置都算 MTP 草稿（草稿写 mtp_arg[0..T)），省一次发射+同步
    int32_t mtp_arg[TMAX];
    void forward(const int32_t * toks, int T, int32_t * h_arg, bool fuse_mtp = false) {
        auto c0 = std::chrono::high_resolution_clock::now();
        upload(toks, T, pos);
        if (ple_layer >= 0) ple_rows(toks, T);
        auto c1 = std::chrono::high_resolution_clock::now();
        run(fuse_mtp ? 500 + T : T, [&] {
            R = res; ev_i = 0;
            if (il_mtp < 0) prefetch(0);
            if (m.tok_embd->type == GGML_TYPE_IQ4_NL) k_embed_iq4nl<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            else if (m.tok_embd->type == GGML_TYPE_Q8_0) k_embed_q80<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            else k_embed_q4K<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            for (int il = 0; il < n_layer; ++il) {
                const auto & L = m.layers[il];
                pf_next = il + 1 < n_layer ? il + 1 : (il_mtp >= 0 ? il_mtp : -1);
                if (il == ple_layer) ple_apply(T, il);
                for (int e = 0; e < n_empty; ++e) k_empty<<<1, 32, 0, st>>>();
                hc_mix(T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
                if (hp.is_recr(il)) layer_linear(T, il); else layer_attn(T, il);
                hc_mix(T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
                layer_ffn(T, il);
            }
            pf_next = -1;
            hc_mix(T, m.hc_head_norm, m.hc_head_down, m.hc_head_up, false);
            p_flush();
            k3_amax_reset<<<1, 32, 0, st>>>(d_amax, T);
            mv_group(T, {seg(m.output, n_vocab, logits, n_vocab, EPI_ARGMAX)}, mixed, mixed16, NE);
            p_flush();
            k3_amax_read<<<1, 32, 0, st>>>(d_amax, d_argmax, T);
            if (fuse_mtp) {
                join_prefetch();
                k_mtp_shift<<<1, 32, 0, st>>>(d_argmax, d_tok, d_pos, T);
                mtp_core(res, T, true);
            }
            join_prefetch();
        });
        CK(hipMemcpyAsync(pin_arg, d_argmax, T * 4, hipMemcpyDeviceToHost, st));
        if (fuse_mtp) CK(hipMemcpyAsync(pin_arg + 16, d_argmax2, T * 4, hipMemcpyDeviceToHost, st));
        auto c2 = std::chrono::high_resolution_clock::now();
        CK(hipStreamSynchronize(st));
        auto c3 = std::chrono::high_resolution_clock::now();
        th_up += std::chrono::duration<double, std::milli>(c1 - c0).count();
        th_launch += std::chrono::duration<double, std::milli>(c2 - c1).count();
        th_wait += std::chrono::duration<double, std::milli>(c3 - c2).count(); ++th_n;
        for (int t = 0; t < T; ++t) h_arg[t] = pin_arg[t];
        if (fuse_mtp) for (int t = 0; t < T; ++t) mtp_arg[t] = sub_out ? sub_ids[pin_arg[16 + t]] : pin_arg[16 + t];
    }
    // ---------- 多路前向：ns 路各自的 Ts[k] 个 token 拼成一批（总行数 ≤ TMAX），读权重的部分一起算，注意力 / DeltaNet / PLE 按路分开 ----------
    int32_t * pin_sl = nullptr;
    void forward_multi(int ns, const int * sid, const int32_t * const * toks, const int * Ts, int32_t * h_arg) {
        if (!pin_sl) CK(hipHostMalloc(&pin_sl, 64 * 4));
        grps.clear(); int Tt = 0; int64_t key = 1;
        for (int k = 0; k < ns; ++k) {
            use_seq(sid[k]);
            for (int t = 0; t < Ts[k]; ++t) { pin_tok[Tt + t] = toks[k][t]; pin_pos[Tt + t] = pos + t; }
            pin_sl[2 * k] = slot; pin_sl[2 * k + 1] = npend;
            CK(hipMemcpyAsync(d_slot, pin_sl + 2 * k, 8, hipMemcpyHostToDevice, st));
            if (ple_layer >= 0) ple_rows(toks[k], Ts[k], Tt);
            grps.push_back({sid[k], Tt, Ts[k]});
            key = key * 128 + sid[k] * 17 + Ts[k];
            Tt += Ts[k];
        }
        key |= 1LL << 50;
        CK(hipMemcpyAsync(d_tok, pin_tok, Tt * 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_pos, pin_pos, Tt * 4, hipMemcpyHostToDevice, st));
        const int T = Tt;
        run(key, [&] {
            R = res; ev_i = 0;
            if (il_mtp < 0) prefetch(0);
            if (m.tok_embd->type == GGML_TYPE_IQ4_NL) k_embed_iq4nl<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            else if (m.tok_embd->type == GGML_TYPE_Q8_0) k_embed_q80<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            else k_embed_q4K<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
            for (int il = 0; il < n_layer; ++il) {
                const auto & L = m.layers[il];
                pf_next = il + 1 < n_layer ? il + 1 : (il_mtp >= 0 ? il_mtp : -1);
                if (il == ple_layer) ple_apply(T, il);
                hc_mix(T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
                if (hp.is_recr(il)) layer_linear(T, il); else layer_attn(T, il);
                hc_mix(T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
                layer_ffn(T, il);
            }
            pf_next = -1;
            hc_mix(T, m.hc_head_norm, m.hc_head_down, m.hc_head_up, false);
            p_flush();
            k3_amax_reset<<<1, 32, 0, st>>>(d_amax, T);
            mv_group(T, {seg(m.output, n_vocab, logits, n_vocab, EPI_ARGMAX)}, mixed, mixed16, NE);
            p_flush();
            k3_amax_read<<<1, 32, 0, st>>>(d_amax, d_argmax, T);
            join_prefetch();
        });
        grps.clear();
        CK(hipMemcpyAsync(pin_arg, d_argmax, T * 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        for (int t = 0; t < T; ++t) h_arg[t] = pin_arg[t];
    }
    // 服务模式：对本次前向的 T 行 logits 采样（u 为每行的均匀随机数）
    float * d_u = nullptr; int32_t * d_samp = nullptr; float * pin_u = nullptr; int32_t * pin_samp = nullptr;
    void sample(int T, float temp, int top_k, float top_p, float min_p, const float * u, int32_t * outv, int r0 = 0) {
        if (!d_u) { d_u = dalloc<float>(TMAX); d_samp = dalloc<int32_t>(TMAX); CK(hipHostMalloc(&pin_u, 64 * 4)); CK(hipHostMalloc(&pin_samp, 64 * 4)); }
        for (int t = 0; t < T; ++t) pin_u[t] = u[t];
        CK(hipMemcpyAsync(d_u, pin_u, T * 4, hipMemcpyHostToDevice, st));
        static const bool old_samp = getenv("HON6_SAMP_OLD") && atoi(getenv("HON6_SAMP_OLD"));
        if (!old_samp && top_k > 0 && top_k <= 1024) k_sample_k<<<T, 1024, 0, st>>>(logits + (size_t) r0 * n_vocab, n_vocab, n_vocab, temp, top_k, top_p, min_p, d_u, d_samp);
        else k_sample<<<T, 1024, 0, st>>>(logits + (size_t) r0 * n_vocab, n_vocab, n_vocab, temp, top_k, top_p, min_p, d_u, d_samp);
        CK(hipMemcpyAsync(pin_samp, d_samp, T * 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        for (int t = 0; t < T; ++t) outv[t] = pin_samp[t];
    }
    // 服务模式：新请求开始前把所有跨步状态清零（KV、索引器、DeltaNet 状态/卷积/待补记录、PLE 历史）
    void reset(bool keep_mtp = false) {
        CK(hipDeviceSynchronize());
        for (size_t il = 0; il < ssm.size(); ++il) {
            for (int s = 0; s <= TMAX; ++s) {
                if (ssm[il][s]) CK(hipMemsetAsync(ssm[il][s], 0, (size_t) ssm_nv * ssm_d * ssm_d * 4, st));
                if (conv[il][s]) CK(hipMemsetAsync(conv[il][s], 0, (size_t) 3 * conv_ch * 4, st));
            }
            if (gdn_pend[il]) CK(hipMemsetAsync(gdn_pend[il], 0, (size_t) TMAX * ssm_nv * 257 * 4, st));
        }
        for (size_t il = 0; il < kc.size(); ++il) {
            if (keep_mtp && (int) il == il_mtp) continue;
            if (kc[il]) CK(hipMemsetAsync(kc[il], 0, (size_t) n_ctx * n_head_kv * head_dim * 2, st));
            if (vc[il]) CK(hipMemsetAsync(vc[il], 0, (size_t) n_ctx * n_head_kv * head_dim * 2, st));
            if (il < idx_raw.size() && idx_raw[il]) CK(hipMemsetAsync(idx_raw[il], 0, (size_t) n_ctx * idx_dim * 4, st));
            if (il < idx_pool.size() && idx_pool[il]) CK(hipMemsetAsync(idx_pool[il], 0, (size_t) (n_ctx / kpool + 1) * idx_dim * 4, st));
            if (il < idx_pool16.size() && idx_pool16[il]) CK(hipMemsetAsync(idx_pool16[il], 0, (size_t) (n_ctx / kpool + 1) * idx_dim * 2, st));
        }
        if (ple_layer >= 0) {
            const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
            CK(hipMemsetAsync(ple_hist, 0, (size_t) hist * HD * 4, st)); CK(hipMemsetAsync(ple_hist_bak, 0, (size_t) hist * HD * 4, st));
        }
        CK(hipStreamSynchronize(st));
        hist_tok.clear(); pos = 0; slot = 0; npend = 0;
    }
    // 从 llama.cpp 上下文迁移状态（它已读完 toks 这 n 个 token，单序列、从位置 0 开始）。
    // 布局不确定的三处用开关：xs 1=DeltaNet 状态按头转置，2=卷积历史转置，4=PLE 历史转置
    // 从 llama.cpp 上下文迁移序列 seq 的状态（它已读完 toks 这 n 个 token，位置 0..n-1）。
    // 布局（12-07 用拆分 PPL 验证）：KV/索引器按「位置→格子」收集；DeltaNet 状态直接拷；卷积历史要转置（xs&2）；PLE 历史直接拷
    int32_t * d_cellmap = nullptr; int cellmap_cap = 0;
    int import_llama(llama_context * lctx, const std::vector<int32_t> & toks, int xs = 2, int seq = 0) {
        reset(true);   // MTP 层的 KV 由读入时的 mtp_fill 填，迁移不动它
        const int n = (int) toks.size();
        if (n >= n_ctx) { fprintf(stderr, "hon6t：迁移 %d 个超过上下文 %d\n", n, n_ctx); return -1; }
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(lctx));
        if (!mem) { fprintf(stderr, "hon6t：上下文内存不是 hybrid_idx\n"); return -1; }
        const int kvd = n_head_kv * head_dim;
        auto * kv = mem->get_mem_attn();
        // 位置 → 格子
        const auto & cells = kv->get_cells(seq);
        std::vector<int32_t> cmap(n, -1);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || !cells.seq_has(i, seq)) continue;
            const llama_pos p = cells.pos_get(i);
            if (p >= 0 && p < n) cmap[p] = (int32_t) i;
        }
        for (int p = 0; p < n; ++p) if (cmap[p] < 0) { fprintf(stderr, "hon6t：位置 %d 在 KV 里找不到\n", p); return -1; }
        if (n > cellmap_cap) { if (d_cellmap) CK(hipFree(d_cellmap)); cellmap_cap = std::max(n, 4096) * 2; CK(hipMalloc(&d_cellmap, (size_t) cellmap_cap * 4)); }
        CK(hipMemcpyAsync(d_cellmap, cmap.data(), (size_t) n * 4, hipMemcpyHostToDevice, st));
        const uint32_t strm = kv->seq_to_stream[seq];
        int n_attn = 0;
        for (auto & L : kv->layers) {
            const int il = (int) L.il;
            if (il >= (int) kc.size() || !kc[il] || il == il_mtp) continue;
            ggml_tensor * K = L.k_stream.empty() ? L.k : L.k_stream[strm], * Vt = L.v_stream.empty() ? L.v : L.v_stream[strm];
            if (!K || !Vt || K->type != GGML_TYPE_F16 || Vt->type != GGML_TYPE_F16) { fprintf(stderr, "hon6t：KV 不是 f16\n"); return -1; }
            if (kv->v_trans) { fprintf(stderr, "hon6t：V 是转置存的，暂不支持（请开 flash attention）\n"); return -1; }
            const int64_t blocks = ((int64_t) n * kvd + 255) / 256;
            k_gather_rows_h<<<blocks, 256, 0, st>>>((const __half *) K->data, (int64_t) (K->nb[1] / 2), d_cellmap, n, kvd, kc[il]);
            k_gather_rows_h<<<blocks, 256, 0, st>>>((const __half *) Vt->data, (int64_t) (Vt->nb[1] / 2), d_cellmap, n, kvd, vc[il]);
            ++n_attn;
        }
        auto * ic = mem->get_mem_idx();
        int n_idx = 0;
        if (ic) for (auto & L : ic->layers) {
            const int il = (int) L.il;
            if (il >= (int) idx_raw.size() || !idx_raw[il] || il == il_mtp) continue;
            ggml_tensor * K = L.k_stream.empty() ? L.k : L.k_stream[ic->seq_to_stream[seq]];
            if (!K || K->type != GGML_TYPE_F16) { fprintf(stderr, "hon6t：索引器缓存类型 %s 暂不支持\n", K ? ggml_type_name(K->type) : "空"); return -1; }
            k_idx_import<<<((int64_t) n * idx_dim + 255) / 256, 256, 0, st>>>((const __half *) K->data, (int64_t) (K->nb[1] / 2), idx_dim, n, kpool,
                                                                           idx_raw[il], idx_pool[il], idx_pool16[il], d_cellmap);
            ++n_idx;
        }
        auto * rc = mem->get_mem_recr();
        const int row = rc->cells[seq].tail;
        if (row < 0) { fprintf(stderr, "hon6t：递归状态找不到序列 %d\n", seq); return -1; }
        int n_rs = 0;
        for (int il = 0; il < (int) ssm.size() && il < (int) rc->s_l.size(); ++il) {
            if (!ssm[il][0] || !rc->s_l[il]) continue;
            const ggml_tensor * S = rc->s_l[il], * Rt = rc->r_l[il];
            if (S->type != GGML_TYPE_F32 || Rt->type != GGML_TYPE_F32) { fprintf(stderr, "hon6t：递归状态不是 f32\n"); return -1; }
            const int64_t ns = (int64_t) ssm_nv * ssm_d * ssm_d;
            const float * sp = (const float *) ((const char *) S->data + (size_t) row * S->nb[1]);
            const float * rp = (const float *) ((const char *) Rt->data + (size_t) row * Rt->nb[1]);
            if (xs & 1) k_transpose_f32<<<(ns + 255) / 256, 256, 0, st>>>(sp, ssm[il][0], ssm_d, ssm_d, ssm_nv);
            else CK(hipMemcpyAsync(ssm[il][0], sp, ns * 4, hipMemcpyDeviceToDevice, st));
            if (xs & 2) k_transpose_f32<<<(3 * conv_ch + 255) / 256, 256, 0, st>>>(rp, conv[il][0], 3, conv_ch, 1);
            else CK(hipMemcpyAsync(conv[il][0], rp, (size_t) 3 * conv_ch * 4, hipMemcpyDeviceToDevice, st));
            ++n_rs;
        }
        if (ple_layer >= 0 && ple_layer < (int) rc->p_l.size() && rc->p_l[ple_layer]) {
            const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
            const ggml_tensor * P = rc->p_l[ple_layer];
            const float * pp = (const float *) ((const char *) P->data + (size_t) row * P->nb[1]);
            if (xs & 4) k_transpose_f32<<<((int64_t) hist * HD + 255) / 256, 256, 0, st>>>(pp, ple_hist, hist, HD, 1);
            else CK(hipMemcpyAsync(ple_hist, pp, (size_t) hist * HD * 4, hipMemcpyDeviceToDevice, st));
        }
        CK(hipStreamSynchronize(st));
        hist_tok = toks; pos = n; slot = 0; npend = 0;
        if (getenv("HON6_VERBOSE")) fprintf(stderr, "hon6t：迁移 %d 个位置（序列 %d），注意力 %d 层、索引器 %d 层、递归 %d 层\n", n, seq, n_attn, n_idx, n_rs);
        return 0;
    }
    // 从 llama.cpp 的 MTP 草稿上下文迁移 MTP 层的 KV / 索引器缓存（位置 0..n-1 中它有的格子；没有的位置保留 hon6t 自己算的）
    int import_mtp(llama_context * dctx, int seq, int n) {
        if (il_mtp < 0 || !dctx) return -1;
        llama_memory_t mm = llama_get_memory(dctx);
        llama_kv_cache * kv = nullptr, * ic = nullptr;
        if (auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(mm)) { kv = hy->get_mem_attn(); ic = hy->get_mem_idx(); }
        else if (auto * hb = dynamic_cast<llama_memory_hybrid *>(mm)) kv = hb->get_mem_attn();
        else kv = dynamic_cast<llama_kv_cache *>(mm);
        if (!kv) { fprintf(stderr, "hon6t：草稿上下文的内存类型不认识\n"); return -1; }
        const auto & cells = kv->get_cells(seq);
        std::vector<int32_t> cmap(n, -1); int have = 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || !cells.seq_has(i, seq)) continue;
            const llama_pos p = cells.pos_get(i);
            if (p >= 0 && p < n) { cmap[p] = (int32_t) i; ++have; }
        }
        if (n > cellmap_cap) { if (d_cellmap) CK(hipFree(d_cellmap)); cellmap_cap = std::max(n, 4096) * 2; CK(hipMalloc(&d_cellmap, (size_t) cellmap_cap * 4)); }
        CK(hipMemcpyAsync(d_cellmap, cmap.data(), (size_t) n * 4, hipMemcpyHostToDevice, st));
        const int kvd = n_head_kv * head_dim;
        int done = 0;
        for (auto & L : kv->layers) {
            if ((int) L.il != il_mtp && kv->layers.size() != 1) continue;
            ggml_tensor * K = L.k_stream.empty() ? L.k : L.k_stream[kv->seq_to_stream[seq]], * Vt = L.v_stream.empty() ? L.v : L.v_stream[kv->seq_to_stream[seq]];
            if (!K || !Vt || K->type != GGML_TYPE_F16 || Vt->type != GGML_TYPE_F16 || kv->v_trans) { fprintf(stderr, "hon6t：MTP 层 KV 格式不支持\n"); return -1; }
            const int64_t blocks = ((int64_t) n * kvd + 255) / 256;
            k_gather_rows_h<<<blocks, 256, 0, st>>>((const __half *) K->data, (int64_t) (K->nb[1] / 2), d_cellmap, n, kvd, kc[il_mtp]);
            k_gather_rows_h<<<blocks, 256, 0, st>>>((const __half *) Vt->data, (int64_t) (Vt->nb[1] / 2), d_cellmap, n, kvd, vc[il_mtp]);
            ++done;
        }
        if (ic) for (auto & L : ic->layers) {
            if ((int) L.il != il_mtp && ic->layers.size() != 1) continue;
            ggml_tensor * K = L.k_stream.empty() ? L.k : L.k_stream[ic->seq_to_stream[seq]];
            if (!K || K->type != GGML_TYPE_F16) continue;
            k_idx_import<<<((int64_t) n * idx_dim + 255) / 256, 256, 0, st>>>((const __half *) K->data, (int64_t) (K->nb[1] / 2), idx_dim, n, kpool,
                                                                           idx_raw[il_mtp], idx_pool[il_mtp], idx_pool16[il_mtp], d_cellmap);
            ++done;
        }
        CK(hipStreamSynchronize(st));
        if (getenv("HON6_VERBOSE")) fprintf(stderr, "hon6t：MTP 层迁移 %d/%d 个位置，%d 份缓存\n", have, n, done);
        return 0;
    }
    // 读入时给 MTP 层填 KV：hrows 是 llama.cpp 这批每个位置的残差（[n][HD]，设备指针），pos0 是第一行的位置，
    // nexttok[j] 是位置 pos0+j+1 的 token（<0 表示还没有，即提示词末尾）。最后一行的残差留在 h_last 给生成第一步用
    float * h_last = nullptr; int h_last_pos = -1;
    void mtp_fill(const float * hrows, int pos0, int n, const int32_t * nexttok) {
        if (il_mtp < 0 || n <= 0) return;
        if (!h_last) h_last = dalloc<float>(HD);
        if (getenv("HON6_VERBOSE")) { int nv = 0; while (nv < n && nexttok[nv] >= 0) ++nv; fprintf(stderr, "hon6t：mtp_fill 位置 %d..%d（有下一个 token 的 %d 个）\n", pos0, pos0 + n - 1, nv); }
        for (int j0 = 0; j0 < n; j0 += TMAX) {
            int T = std::min(TMAX, n - j0), Tv = 0;
            while (Tv < T && nexttok[j0 + Tv] >= 0) ++Tv;
            if (Tv > 0) {
                CK(hipMemcpyAsync(res, hrows + (size_t) j0 * HD, (size_t) Tv * HD * 4, hipMemcpyDeviceToDevice, st));
                mtp(res, nexttok + j0, Tv, pos0 + j0 + 1);
            }
        }
        CK(hipMemcpyAsync(h_last, hrows + (size_t) (n - 1) * HD, (size_t) HD * 4, hipMemcpyDeviceToDevice, st));
        CK(hipStreamSynchronize(st));
        h_last_pos = pos0 + n - 1;
    }
    // 多路服务：每一路一份完整状态（注意力 KV / 索引器 / DeltaNet / 卷积 / PLE 历史 / MTP / 已提交 token），切换路时整体交换（都是指针和 vector，交换不拷数据）
    struct SeqSt {
        bool init = false;
        std::vector<__half *> kc, vc; std::vector<float *> idx_raw, idx_pool; std::vector<_Float16 *> idx_pool16;
        std::vector<std::array<float *, TMAX + 1>> ssm, conv; std::vector<float *> gdn_pend;
        int npend = 0, slot = 0, pos = 0; std::vector<int32_t> hist_tok;
        float * ple_hist = nullptr, * ple_hist_bak = nullptr, * h_last = nullptr; int h_last_pos = -1;
        int32_t * d_slot = nullptr;
    };
    std::vector<SeqSt> seqs; int cur_ms = 0;
    void swap_st(SeqSt & o) {
        std::swap(kc, o.kc); std::swap(vc, o.vc); std::swap(idx_raw, o.idx_raw); std::swap(idx_pool, o.idx_pool); std::swap(idx_pool16, o.idx_pool16);
        std::swap(ssm, o.ssm); std::swap(conv, o.conv); std::swap(gdn_pend, o.gdn_pend);
        std::swap(npend, o.npend); std::swap(slot, o.slot); std::swap(pos, o.pos); std::swap(hist_tok, o.hist_tok);
        std::swap(ple_hist, o.ple_hist); std::swap(ple_hist_bak, o.ple_hist_bak); std::swap(h_last, o.h_last); std::swap(h_last_pos, o.h_last_pos);
        std::swap(d_slot, o.d_slot);
    }
    // 给当前（空的）成员分配一路新状态，尺寸同构造函数
    void alloc_state() {
        const int nl = n_layer + 1;
        ssm.assign(nl, {}); conv.assign(nl, {}); gdn_pend.assign(nl, nullptr);
        kc.assign(nl, nullptr); vc.assign(nl, nullptr); idx_raw.assign(nl, nullptr); idx_pool.assign(nl, nullptr); idx_pool16.assign(nl, nullptr);
        for (int il = 0; il < nl; ++il) {
            for (int s = 0; s <= TMAX; ++s) { ssm[il][s] = nullptr; conv[il][s] = nullptr; }
            if (il < n_layer && hp.is_recr(il)) {
                for (int s = 0; s <= TMAX; ++s) { ssm[il][s] = (s == 0 || !gdn_lazy) ? dalloc<float>((size_t) ssm_nv * ssm_d * ssm_d) : nullptr; conv[il][s] = dalloc<float>((size_t) 3 * conv_ch); }
                gdn_pend[il] = dalloc<float>((size_t) TMAX * ssm_nv * 257);
            } else if (il < n_layer || il_mtp >= 0) {
                kc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                vc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                idx_raw[il] = dalloc<float>((size_t) n_ctx * idx_dim);
                idx_pool[il] = dalloc<float>((size_t) (n_ctx / kpool + 1) * idx_dim);
                idx_pool16[il] = dalloc<_Float16>((size_t) (n_ctx / kpool + 1) * idx_dim);
            }
        }
        if (ple_layer >= 0) {
            const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
            ple_hist = dalloc<float>((size_t) hist * HD); ple_hist_bak = dalloc<float>((size_t) hist * HD);
        }
        d_slot = dalloc<int32_t>(2);
        npend = 0; slot = 0; pos = 0; hist_tok.clear(); h_last = nullptr; h_last_pos = -1;
    }
    void use_seq(int s) {
        if (s < 0 || s == cur_ms) return;
        if ((int) seqs.size() <= std::max(s, cur_ms)) seqs.resize(std::max(s, cur_ms) + 1);
        swap_st(seqs[cur_ms]); seqs[cur_ms].init = true;   // 当前这路停到 seqs[]，成员换成 seqs[cur_ms] 原来的空壳
        if (seqs[s].init) { swap_st(seqs[s]); seqs[s].init = false; }
        else alloc_state();
        cur_ms = s;
    }
    void use_mtp_slot(int s) { use_seq(s); }
    // 提交前 n 个 token（n ≤ 本次前向的 T）
    void commit(const int32_t * toks, int n, int T, int r0 = 0) {
        slot = (slot + n) % (TMAX + 1);
        npend = n;
        if (ple_layer >= 0 && n < T) ple_rollback(n, r0);
        hist_tok.insert(hist_tok.end(), toks, toks + n);
        pos += n;
    }

    // ---------- MTP：h[t]（残差，hc*n_embd）+ 下一个 token tok[t]，位置 p0+t；返回最后一个的贪心草稿，残差留在 res_m ----------
    // MTP 主体（在 run 的图里调用）：per_row 时对 T 行都出草稿（d_argmax2），否则只出最后一行（d_argmax[0]）
    void mtp_core(const float * h, int T, bool per_row) {
        const int il = il_mtp;
        const auto & L = m.layers[il];
        pf_next = 0;
        if (m.tok_embd->type == GGML_TYPE_IQ4_NL) k_embed_iq4nl<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, emb, 1);
            else if (m.tok_embd->type == GGML_TYPE_Q8_0) k_embed_q80<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, emb, 1);
        else k_embed_q4K<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, emb, 1);
        p_flush();
        k3_mtp_in<<<T, 256, 0, st>>>(emb, h, (const float *) L.nextn.enorm->data, (const float *) L.nextn.hnorm->data, eh16, eps);
        R = res_m;
        for (int t = 0; t < T; ++t)
            mv_group(4, {seg(L.nextn.eh_proj, NE, res_m + (size_t) t * HD, NE)}, nullptr, eh16 + (size_t) t * HC * 2 * NE, 2 * NE);
        hc_mix(T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
        layer_attn(T, il);
        hc_mix(T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
        layer_ffn(T, il);
        const int TH = per_row ? T : 1;
        R = per_row ? res_m : res_m + (size_t) (T - 1) * HD;
        hc_mix(TH, L.nextn.hc_head_norm, L.nextn.hc_head_down, L.nextn.hc_head_up, false);
        R = res_m; pf_next = -1;
        p_flush();
        unsigned long long * am = d_amax;
        if (per_row) d_amax = d_amax2;
        k3_amax_reset<<<1, 32, 0, st>>>(d_amax, TH);
        if (sub_out) mv_group(TH, {Mv3Seg{sub_out, rb(m.output), n_sub, (int) m.output->type, EPI_ARGMAX, logits, n_sub, 1.f, 2}}, mixed, mixed16, NE);
        else mv_group(TH, {seg(m.output, n_vocab, logits, n_vocab, EPI_ARGMAX)}, mixed, mixed16, NE);
        p_flush();
        k3_amax_read<<<1, 32, 0, st>>>(d_amax, per_row ? d_argmax2 : d_argmax, TH);
        d_amax = am;
    }
    // 设备端连猜 n 个草稿：第一次用 h 的 T 行 + toks，之后每次用上一次的草稿和末行残差，整条链一个图、只同步一次
    void mtp_chain(const float * h, const int32_t * toks, int T, int p0, int n, int32_t * out) {
        upload(toks, T, p0);
        const bool hm = h >= res_m && h < res_m + (size_t) TMAX * HD;
        const int key = 100000 + n * 10000 + T * 100 + (hm ? 50 : 0) + (int) ((h - (hm ? res_m : res)) / HD);
        run(key, [&] {
            ev_i = 0;
            mtp_core(h, T, false);
            k_chain_take<<<1, 1, 0, st>>>(d_argmax, d_subids, d_chain, 0, d_tok, d_pos, T);
            for (int k = 1; k < n; ++k) {
                mtp_core(res_m + (size_t) (k == 1 ? T - 1 : 0) * HD, 1, false);
                k_chain_take<<<1, 1, 0, st>>>(d_argmax, d_subids, d_chain, k, d_tok, d_pos, 1);
            }
            join_prefetch();
        });
        CK(hipMemcpyAsync(pin_arg, d_chain, n * 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        for (int k = 0; k < n; ++k) out[k] = pin_arg[k];
    }
    int32_t mtp(const float * h, const int32_t * toks, int T, int p0) {
        upload(toks, T, p0);
        const bool hm = h >= res_m && h < res_m + (size_t) TMAX * HD;
        const int key = 1000 + T * 100 + (hm ? 50 : 0) + (int) ((h - (hm ? res_m : res)) / HD);
        run(key, [&] {
            ev_i = 0;
            mtp_core(h, T, false);
            join_prefetch();
        });
        CK(hipMemcpyAsync(pin_arg, d_argmax, 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        return sub_out ? sub_ids[pin_arg[0]] : pin_arg[0];
    }
};

#define HON6_TSW_MAIN(T, EXPR) HON6_TSW(T, EXPR)

// ================= 服务模式：生成函数（读入 + 自适应草稿 + 采样验证） =================
struct GenOpts { int max_tokens = 1024; float temp = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0; };
struct GenResult { std::vector<int32_t> toks; std::string finish = "length"; int n_prompt = 0, steps = 0, accepted = 0; double prompt_ms = 0, gen_ms = 0; };
// 投机生成循环：状态里已有 h.pos 个位置，next 是已经交出、尚未进状态的 token；每产出一个 token 调 cb，cb 返回 false 停止。
// has_res：h.res 最后一行是 next 前一个位置的残差（自己读入时有；从 llama.cpp 迁移时没有，第一步不出 MTP 草稿）
struct LoopStats { int steps = 0, accepted = 0; };
template <typename CB>
static LoopStats hon6_decode_loop(Hon6T & h, int32_t next, bool has_res, const GenOpts & o, CB cb) {
    LoopStats S;
    const bool samp = o.temp > 0.f, has_mtp = h.il_mtp >= 0;
    std::mt19937_64 rng(o.seed ? o.seed : std::random_device{}());
    std::uniform_real_distribution<float> U(0.f, 1.f);
    auto pick = [&](int T, const int32_t * argmax, int32_t * y) {
        if (!samp) { for (int t = 0; t < T; ++t) y[t] = argmax[t]; return; }
        float u[TMAX]; for (int t = 0; t < T; ++t) u[t] = U(rng);
        h.sample(T, o.temp, o.top_k, o.top_p, o.min_p, u, y);
    };
    int32_t draft[TMAX] = {0}; int nd = 0;
    if (has_mtp && has_res) { draft[0] = h.mtp(h.res + (size_t) ((h.pos - 1) % TMAX) * HD, &next, 1, h.pos); nd = 1; }
    else if (has_mtp && h.h_last && h.h_last_pos == h.pos - 1) {   // 迁移来的状态：用读入时留下的最后一个位置的残差
        CK(hipMemcpyAsync(h.res, h.h_last, (size_t) HD * 4, hipMemcpyDeviceToDevice, h.st));
        draft[0] = h.mtp(h.res, &next, 1, h.pos); nd = 1;
    }
    const int pld_min = 4, pld_max = 8; int pld_g = 0;
    auto pld = [&](int32_t nxt, int32_t * d) -> int {
        const auto & H = h.hist_tok; const int L = (int) H.size() + 1;
        auto at = [&](int i) { return i == L - 1 ? nxt : H[i]; };
        for (int g = std::min(pld_max, L - 1); g >= pld_min; --g)
            for (int i = L - 1 - g; i >= 0; --i) {
                bool ok = true;
                for (int j = 0; j < g && ok; ++j) ok = at(i + j) == at(L - g + j);
                if (!ok) continue;
                int k = 0; while (k < TMAX - 1 && i + g + k < L) { d[k] = at(i + g + k); ++k; }
                if (k > 0) { pld_g = g; return k; }
            }
        return 0;
    };
    double st_ms[TMAX + 1] = {0, 13.7, 16.8, 20.0, 23.7, 27.0, 30.3, 33.6, 36.9, 40.0, 43.0, 46.0, 49.0, 52.0, 55.0, 58.0, 61.0}; int st_n[TMAX + 1] = {0};
    double bk_prop[9][TMAX] = {}, bk_acc[9][TMAX] = {};
    auto prior = [&](int b) { return b == 0 ? 0.7 : (b % 2 == 1 ? 0.97 : 0.35); };
    auto pacc = [&](int b, int j) { return (bk_acc[b][j] + prior(b)) / (bk_prop[b][j] + 1.0); };
    auto choose = [&](int b, int kmax, int & kbest) {
        double best = 1.0 / st_ms[1], e = 1.0, pr = 1.0; kbest = 0;
        for (int k = 1; k <= kmax; ++k) { pr *= pacc(b, k - 1); e += pr; const double v = e / st_ms[k + 1]; if (v > best) { best = v; kbest = k; } }
        return best;
    };
    auto plan = [&](int & cur_b) {   // 选草稿：猜词 vs MTP
        cur_b = 0;
        int32_t pd[TMAX]; const int k = pld(next, pd);
        int km = 0, kp = 0; double vm = -1, vp = -1;
        if (nd > 0) vm = choose(0, nd, km);
        int bp = 0;
        if (k > 0) { bp = std::max(1, std::min(1 + 2 * (std::min(pld_g, 5) - pld_min > 3 ? 3 : std::min(pld_g, 5) - pld_min) + (nd > 0 && pd[0] == draft[0] ? 0 : 1), 7)); vp = choose(bp, k, kp); }
        if (vp > vm && kp > 0) { for (int j = 0; j < kp; ++j) draft[j] = pd[j]; nd = kp; cur_b = bp; }
        else nd = nd > 0 ? km : 0;
    };
    int cur_b = 0;
    plan(cur_b);
    for (;;) {
        if (h.pos + 1 + nd >= h.n_ctx - 1) break;
        int32_t in[TMAX]; in[0] = next;
        for (int k = 0; k < nd; ++k) in[1 + k] = draft[k];
        const int T = 1 + nd, p0 = h.pos;
        int32_t arg[TMAX], y[TMAX];
        auto q0 = std::chrono::high_resolution_clock::now();
        h.forward(in, T, arg);
        pick(T, arg, y);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - q0).count() + (has_mtp ? 0.85 : 0);
        // 采样验证：逐位置从目标分布抽 y[t]，等于草稿才接受（草稿确定，输出分布与不投机一致）
        int a = 0; while (a < nd && draft[a] == y[a]) ++a;
        st_ms[T] = st_n[T] < 8 ? (st_ms[T] * (st_n[T] + 2) + ms) / (st_n[T] + 3) : 0.9 * st_ms[T] + 0.1 * ms; ++st_n[T];
        for (int j = 0; j < nd && j <= a; ++j) { bk_prop[cur_b][j] += 1; if (j < a) bk_acc[cur_b][j] += 1; }
        h.commit(in, a + 1, T);
        S.accepted += a; ++S.steps;
        bool going = true;
        for (int k = 0; k <= a && going; ++k) going = cb(y[k]);
        if (!going) break;
        next = y[a];
        nd = 0;
        if (has_mtp) { int32_t nt[TMAX]; for (int k = 0; k <= a; ++k) nt[k] = y[k]; draft[0] = h.mtp(h.res, nt, a + 1, p0 + 1); nd = 1; }
        plan(cur_b);
    }
    return S;
}

// ---------- 多路生成：几路各自猜词 + MTP，拼成一批一起验证 ----------
// cb(tok, k) 返回 1 继续、0 这一路停、-1 全部停
struct MSeq {
    int sid = 0; int32_t next = 0; GenOpts o; std::mt19937_64 rng; int32_t draft[TMAX] = {0}; int nd = 0, pld_g = 0, cur_b = 0;
    double bk_prop[9][TMAX] = {}, bk_acc[9][TMAX] = {}; bool done = false; int steps = 0, acc = 0, n_out = 0;
};
template <typename CB>
static void hon6_decode_multi(Hon6T & h, std::vector<MSeq> & Q, CB cb) {
    const bool has_mtp = h.il_mtp >= 0;
    std::uniform_real_distribution<float> U(0.f, 1.f);
    const double st_ms[TMAX + 1] = {0, 13.7, 16.8, 20.0, 23.7, 27.0, 30.3, 33.6, 36.9, 40.0, 43.0, 46.0, 49.0, 52.0, 55.0, 58.0, 61.0};
    const int pld_min = 4, pld_max = 8;
    auto pld = [&](MSeq & q, int32_t nxt, int32_t * d) -> int {
        const auto & H = h.hist_tok; const int L = (int) H.size() + 1;
        auto at = [&](int i) { return i == L - 1 ? nxt : H[i]; };
        for (int g = std::min(pld_max, L - 1); g >= pld_min; --g)
            for (int i = L - 1 - g; i >= 0; --i) {
                bool ok = true;
                for (int j = 0; j < g && ok; ++j) ok = at(i + j) == at(L - g + j);
                if (!ok) continue;
                int k = 0; while (k < TMAX - 1 && i + g + k < L) { d[k] = at(i + g + k); ++k; }
                if (k > 0) { q.pld_g = g; return k; }
            }
        return 0;
    };
    auto prior = [&](int b) { return b == 0 ? 0.7 : (b % 2 == 1 ? 0.97 : 0.35); };
    auto choose = [&](MSeq & q, int b, int kmax, int & kbest) {
        double best = 1.0 / st_ms[1], e = 1.0, pr = 1.0; kbest = 0;
        for (int k = 1; k <= kmax; ++k) { pr *= (q.bk_acc[b][k - 1] + prior(b)) / (q.bk_prop[b][k - 1] + 1.0); e += pr; const double v = e / st_ms[k + 1]; if (v > best) { best = v; kbest = k; } }
        return best;
    };
    auto plan = [&](MSeq & q) {   // 需先 use_seq(q.sid)
        q.cur_b = 0;
        int32_t pd[TMAX]; const int k = pld(q, q.next, pd);
        int km = 0, kp = 0; double vm = -1, vp = -1;
        if (q.nd > 0) vm = choose(q, 0, q.nd, km);
        int bp = 0;
        if (k > 0) { bp = std::max(1, std::min(1 + 2 * (std::min(q.pld_g, 5) - pld_min > 3 ? 3 : std::min(q.pld_g, 5) - pld_min) + (q.nd > 0 && pd[0] == q.draft[0] ? 0 : 1), 7)); vp = choose(q, bp, k, kp); }
        if (vp > vm && kp > 0) { for (int j = 0; j < kp; ++j) q.draft[j] = pd[j]; q.nd = kp; q.cur_b = bp; }
        else q.nd = q.nd > 0 ? km : 0;
    };
    for (auto & q : Q) {
        h.use_seq(q.sid);
        q.rng.seed(q.o.seed ? q.o.seed : std::random_device{}());
        q.nd = 0;
        if (has_mtp && h.h_last && h.h_last_pos == h.pos - 1) {
            CK(hipMemcpyAsync(h.res, h.h_last, (size_t) HD * 4, hipMemcpyDeviceToDevice, h.st));
            q.draft[0] = h.mtp(h.res, &q.next, 1, h.pos); q.nd = 1;
        }
        plan(q);
    }
    for (;;) {
        std::vector<int> act;
        for (int k = 0; k < (int) Q.size(); ++k) {
            if (Q[k].done) continue;
            h.use_seq(Q[k].sid);
            if (h.pos + 2 + Q[k].nd >= h.n_ctx - 1) { Q[k].done = true; continue; }
            act.push_back(k);
        }
        if (act.empty()) break;
        // 总行数不超过 TMAX：从草稿最长的那路往下砍
        for (;;) {
            int tot = 0, big = -1; for (int k : act) { tot += 1 + Q[k].nd; if (big < 0 || Q[k].nd > Q[big].nd) big = k; }
            if (tot <= TMAX) break;
            Q[big].nd--;
        }
        int sid[8], Ts[8], r0[8]; int32_t in[8][TMAX]; const int32_t * tp[8]; int ns = 0, Tt = 0;
        for (int k : act) {
            in[ns][0] = Q[k].next; for (int j = 0; j < Q[k].nd; ++j) in[ns][1 + j] = Q[k].draft[j];
            sid[ns] = Q[k].sid; Ts[ns] = 1 + Q[k].nd; r0[ns] = Tt; tp[ns] = in[ns]; Tt += Ts[ns]; ++ns;
        }
        int32_t arg[TMAX], y[TMAX];
        auto q0 = std::chrono::high_resolution_clock::now();
        h.forward_multi(ns, sid, tp, Ts, arg);
        auto q1 = std::chrono::high_resolution_clock::now();
        bool stop_all = false;
        // 先把各路都采完（之后的 MTP 会覆盖 logits）
        bool same = true;   // 各路采样参数相同就一次采完（少一次同步）
        for (int i = 0; i < ns; ++i) { const auto & o0 = Q[act[0]].o, & o1 = Q[act[i]].o;
            same &= o1.temp > 0.f && o1.temp == o0.temp && o1.top_k == o0.top_k && o1.top_p == o0.top_p && o1.min_p == o0.min_p; }
        if (same) {
            float u[TMAX]; for (int i = 0; i < ns; ++i) for (int t = 0; t < Ts[i]; ++t) u[r0[i] + t] = U(Q[act[i]].rng);
            const auto & o = Q[act[0]].o; h.sample(Tt, o.temp, o.top_k, o.top_p, o.min_p, u, y, 0);
        } else
        for (int i = 0; i < ns; ++i) {
            MSeq & q = Q[act[i]];
            const int T = Ts[i];
            if (q.o.temp > 0.f) { float u[TMAX]; for (int t = 0; t < T; ++t) u[t] = U(q.rng); h.sample(T, q.o.temp, q.o.top_k, q.o.top_p, q.o.min_p, u, y + r0[i], r0[i]); }
            else for (int t = 0; t < T; ++t) y[r0[i] + t] = arg[r0[i] + t];
        }
        auto q2 = std::chrono::high_resolution_clock::now();
        double t_mtp = 0;
        for (int i = 0; i < ns; ++i) {
            MSeq & q = Q[act[i]];
            const int T = Ts[i];
            const int32_t * yy = y + r0[i];
            int a = 0; while (a < q.nd && q.draft[a] == yy[a]) ++a;
            for (int j = 0; j < q.nd && j <= a; ++j) { q.bk_prop[q.cur_b][j] += 1; if (j < a) q.bk_acc[q.cur_b][j] += 1; }
            h.use_seq(q.sid);
            const int p0 = h.pos;
            h.commit(in[i], a + 1, T, r0[i]);
            q.acc += a; ++q.steps;
            int rc = 1;
            for (int k = 0; k <= a && rc == 1; ++k) { rc = cb(yy[k], act[i]); if (rc >= 0) ++q.n_out; }
            if (rc < 0) { stop_all = true; q.done = true; continue; }
            if (rc == 0) { q.done = true; continue; }
            q.next = yy[a];
            q.nd = 0;
            auto m0 = std::chrono::high_resolution_clock::now();
            if (has_mtp) { int32_t nt[TMAX]; for (int k = 0; k <= a; ++k) nt[k] = yy[k]; q.draft[0] = h.mtp(h.res + (size_t) r0[i] * HD, nt, a + 1, p0 + 1); q.nd = 1; }
            t_mtp += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - m0).count();
            plan(q);
        }
        auto q3 = std::chrono::high_resolution_clock::now();
        static double a_f = 0, a_s = 0, a_m = 0, a_all = 0, a_rows = 0; static int a_n = 0;
        a_f += std::chrono::duration<double, std::milli>(q1 - q0).count(); a_s += std::chrono::duration<double, std::milli>(q2 - q1).count();
        a_m += t_mtp; a_all += std::chrono::duration<double, std::milli>(q3 - q0).count(); a_rows += Tt; ++a_n;
        if (getenv("HON6_MSTAT") && a_n % 200 == 0) { fprintf(stderr, "hon6t 多路：平均每步 %.1f 行，前向 %.2f ms、采样 %.2f、MTP %.2f、合计 %.2f ms\n", a_rows / a_n, a_f / a_n, a_s / a_n, a_m / a_n, a_all / a_n); a_f = a_s = a_m = a_all = a_rows = 0; a_n = 0; }
        if (stop_all) break;
    }
}

static GenResult hon6_generate(Hon6T & h, const llama_vocab * vocab, const std::vector<int32_t> & toks, const GenOpts & o) {
    GenResult R; R.n_prompt = (int) toks.size();
    const int n = (int) toks.size(), TP = TMAX;
    std::mt19937_64 rng(o.seed ? o.seed + 1 : std::random_device{}());
    std::uniform_real_distribution<float> U(0.f, 1.f);
    h.reset();
    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t next = 0;
    for (int i = 0; i < n; i += TP) {
        const int T = std::min(TP, n - i);
        int32_t arg[TMAX], y[TMAX];
        h.forward(&toks[i], T, arg);
        h.commit(&toks[i], T, T);
        if (i + T >= n) {
            if (o.temp > 0.f) { float u[TMAX]; for (int t = 0; t < T; ++t) u[t] = U(rng); h.sample(T, o.temp, o.top_k, o.top_p, o.min_p, u, y); }
            else for (int t = 0; t < T; ++t) y[t] = arg[t];
            next = y[T - 1];
        }
        if (h.il_mtp >= 0) {
            int32_t nt[TMAX];
            for (int t = 0; t < T; ++t) nt[t] = i + t + 1 < n ? toks[i + t + 1] : next;
            h.mtp(h.res, nt, T, i + 1);
        }
    }
    R.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    auto emit = [&](int32_t tk) -> bool {
        if (llama_vocab_is_eog(vocab, tk)) { R.finish = "stop"; return false; }
        R.toks.push_back(tk);
        if ((int) R.toks.size() >= o.max_tokens) { R.finish = "length"; return false; }
        return true;
    };
    auto g0 = std::chrono::high_resolution_clock::now();
    if (emit(next)) { const LoopStats L = hon6_decode_loop(h, next, true, o, emit); R.steps = L.steps; R.accepted = L.accepted; }
    R.gen_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - g0).count();
    return R;
}

// ================= C 接口（hon6rt 共享库，给 llama-server 用） =================
extern "C" {
struct hon6rt_sampling { float temp; int top_k; float top_p; float min_p; uint64_t seed; };
void * hon6rt_create(const llama_model * model, int n_ctx) {
    try { return new Hon6T(*model, n_ctx); } catch (const std::exception & e) { fprintf(stderr, "hon6rt：创建失败 %s\n", e.what()); return nullptr; }
}
int hon6rt_n_ctx(void * h) { return ((Hon6T *) h)->n_ctx; }
int hon6rt_import(void * h, llama_context * lctx, int seq, const int32_t * toks, int n) {
    return ((Hon6T *) h)->import_llama(lctx, std::vector<int32_t>(toks, toks + n), 2, seq);
}
// 从迁移来的状态接着生成：first 已交出；每产出一个 token 调 cb(tok, ud)，返回 false 停止。返回产出个数，stats 可空（步数、接受数）
int hon6rt_generate(void * hp, int32_t first, const hon6rt_sampling * s, bool (*cb)(int32_t, void *), void * ud, int * steps, int * accepted) {
    Hon6T & h = *(Hon6T *) hp;
    GenOpts o; o.temp = s->temp; o.top_k = s->top_k; o.top_p = s->top_p; o.min_p = s->min_p; o.seed = s->seed;
    int cnt = 0;
    const LoopStats L = hon6_decode_loop(h, first, false, o, [&](int32_t t) { ++cnt; return cb(t, ud); });
    if (steps) *steps = L.steps;
    if (accepted) *accepted = L.accepted;
    return cnt;
}
// 读入时填 MTP 层 KV：rows 是 h_nextn 设备缓冲里这批的起始行
void hon6rt_mtp_fill(void * hp, llama_context * lctx, int row0, int pos0, int n, const int32_t * nexttok) {
    ggml_tensor * t = lctx->get_h_nextn_dev();
    if (!t || !t->data) { static int w = 0; if (w++ < 3) fprintf(stderr, "hon6rt：h_nextn 设备缓冲为空（t=%p）\n", (void *) t); return; }
    ((Hon6T *) hp)->mtp_fill((const float *) t->data + (size_t) row0 * t->ne[0], pos0, n, nexttok);
}
// 多路生成：n 路（seqs 为路号，已各自 import），firsts 为各路已交出的第一个 token；cb(tok, k, ud) 返回 1 继续 / 0 这路停 / -1 全停
int hon6rt_generate_multi(void * hp, int n, const int * seqs, const int32_t * firsts, const hon6rt_sampling * s, int (*cb)(int32_t, int, void *), void * ud, int * steps, int * accepted) {
    Hon6T & h = *(Hon6T *) hp;
    std::vector<MSeq> Q(n);
    for (int k = 0; k < n; ++k) {
        Q[k].sid = seqs[k]; Q[k].next = firsts[k];
        Q[k].o.temp = s[k].temp; Q[k].o.top_k = s[k].top_k; Q[k].o.top_p = s[k].top_p; Q[k].o.min_p = s[k].min_p; Q[k].o.seed = s[k].seed;
    }
    hon6_decode_multi(h, Q, [&](int32_t t, int k) { return cb(t, k, ud); });
    int tot = 0;
    for (int k = 0; k < n; ++k) { if (steps) steps[k] = Q[k].steps; if (accepted) accepted[k] = Q[k].acc; tot += Q[k].n_out; }
    return tot;
}
void hon6rt_mtp_slot(void * h, int s) { ((Hon6T *) h)->use_mtp_slot(s); }
int hon6rt_import_mtp(void * h, llama_context * dctx, int seq, int n) { return ((Hon6T *) h)->import_mtp(dctx, seq, n); }
void hon6rt_free(void * h) { delete (Hon6T *) h; }
}

static std::string hon6_detok(const llama_vocab * vocab, const std::vector<int32_t> & t) {
    std::string s;
    for (int32_t k : t) { char buf[512]; const int l = llama_token_to_piece(vocab, k, buf, sizeof buf, 0, false); if (l > 0) s.append(buf, l); }
    return s;
}

// ================= 服务模式：OpenAI 兼容接口（写作服务用：非流式、system+user、温度/top_p/min_p、关思维链） =================
static int hon6_serve(Hon6T & h, const llama_vocab * vocab, int port, const std::string & model_id) {
    using json = nlohmann::json;
    httplib::Server svr;
    std::mutex mu;   // 单槽：请求串行
    auto err = [](httplib::Response & res, int code, const std::string & msg) {
        res.status = code;
        res.set_content(json{{"error", {{"message", msg}, {"type", code == 400 ? "invalid_request_error" : "server_error"}}}}.dump(), "application/json");
    };
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"object", "list"}, {"data", json::array({json{{"id", model_id}, {"object", "model"}, {"owned_by", "hon6"}}})}}.dump(), "application/json");
    });
    auto chat = [&](const httplib::Request & req, httplib::Response & res) {
        json b;
        try { b = json::parse(req.body); } catch (...) { return err(res, 400, "请求体不是合法 JSON"); }
        if (b.value("stream", false)) return err(res, 400, "hon6t 服务暂不支持 stream=true");
        bool think = true;
        if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].contains("enable_thinking") && b["chat_template_kwargs"]["enable_thinking"].is_boolean())
            think = b["chat_template_kwargs"]["enable_thinking"].get<bool>();
        // 千问4 模板：先加推理强度 system，再逐条消息，最后 assistant + <think>（关思考时直接闭合）
        std::string prompt = std::string("<|im_start|>system\nReasoning effort is set to ") + (think ? "high" : "off") + ".<|im_end|>\n";
        if (!b.contains("messages") || !b["messages"].is_array()) return err(res, 400, "缺少 messages");
        for (const auto & m : b["messages"]) {
            const std::string role = m.value("role", "user");
            std::string content;
            const auto & c = m.contains("content") ? m["content"] : json();
            if (c.is_string()) content = c.get<std::string>();
            else if (c.is_array()) {
                for (const auto & part : c) {
                    const std::string ty = part.value("type", "");
                    if (ty == "text") content += part.value("text", "");
                    else return err(res, 400, "hon6t 服务不支持图片输入（视觉请求请改派别的提供商）");
                }
            }
            prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
        prompt += think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
        GenOpts o;
        o.max_tokens = b.value("max_tokens", b.value("max_completion_tokens", 4096));
        o.temp = b.value("temperature", 0.8f); o.top_p = b.value("top_p", 1.f); o.min_p = b.value("min_p", 0.f);
        if (b.contains("seed") && b["seed"].is_number_integer()) o.seed = b["seed"].get<uint64_t>();
        std::lock_guard<std::mutex> lk(mu);
        std::vector<llama_token> toks(prompt.size() + 16);
        const int nt = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), false, true);
        if (nt < 0) return err(res, 400, "分词失败");
        toks.resize(nt);
        if (nt + 16 >= h.n_ctx) return err(res, 400, "提示词 " + std::to_string(nt) + " token 超过上下文 " + std::to_string(h.n_ctx));
        o.max_tokens = std::max(1, std::min(o.max_tokens, h.n_ctx - nt - 32));
        GenResult R;
        try { R = hon6_generate(h, vocab, std::vector<int32_t>(toks.begin(), toks.end()), o); }
        catch (const std::exception & e) { return err(res, 500, e.what()); }
        std::string text = hon6_detok(vocab, R.toks), reasoning;
        if (think) {
            const size_t e = text.find("</think>");
            if (e != std::string::npos) { reasoning = text.substr(0, e); text = text.substr(e + 8); }
            else { reasoning = text; text.clear(); }
        }
        while (!text.empty() && (text[0] == '\n')) text.erase(0, 1);
        json msg{{"role", "assistant"}, {"content", text}};
        if (think) msg["reasoning_content"] = reasoning;
        const int nc = (int) R.toks.size();
        json out{{"id", "chatcmpl-hon6-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count())},
                 {"object", "chat.completion"}, {"created", (long long) std::time(nullptr)}, {"model", b.value("model", model_id)},
                 {"choices", json::array({json{{"index", 0}, {"message", msg}, {"finish_reason", R.finish}}})},
                 {"usage", {{"prompt_tokens", R.n_prompt}, {"completion_tokens", nc}, {"total_tokens", R.n_prompt + nc}}},
                 {"timings", {{"prompt_n", R.n_prompt}, {"prompt_ms", R.prompt_ms}, {"prompt_per_second", R.n_prompt / std::max(1e-3, R.prompt_ms / 1e3)},
                              {"predicted_n", nc}, {"predicted_ms", R.gen_ms}, {"predicted_per_second", nc / std::max(1e-3, R.gen_ms / 1e3)},
                              {"draft_n", R.steps}, {"draft_n_accepted", R.accepted}}}};
        fprintf(stderr, "hon6s：提示 %d（%.0f tok/s），生成 %d（%.1f tok/s，%d 步），结束 %s\n", R.n_prompt, R.n_prompt / std::max(1e-3, R.prompt_ms / 1e3),
                nc, nc / std::max(1e-3, R.gen_ms / 1e3), R.steps, R.finish.c_str());
        res.set_content(out.dump(), "application/json");
    };
    svr.Post("/v1/chat/completions", chat);
    svr.Post("/chat/completions", chat);
    svr.new_task_queue = [] { return new httplib::ThreadPool(4); };
    fprintf(stderr, "hon6s：监听 127.0.0.1:%d，模型名 %s，上下文 %d\n", port, model_id.c_str(), h.n_ctx);
    return svr.listen("127.0.0.1", port) ? 0 : 1;
}

#ifndef HON6RT_LIB
int main(int argc, char ** argv) {
    const char * path = getenv("HON6_MODEL");
    if (!path || !*path) { fprintf(stderr, "请用环境变量 HON6_MODEL 指定 GGUF 模型路径 / set HON6_MODEL=/path/to/model.gguf\n"); return 1; }
    std::string prompt = argc > 1 ? argv[1] : "大家好，今天我们来聊聊本地大模型在家用电脑上的表现。首先";
    const int n_gen = argc > 2 ? atoi(argv[2]) : 128;
    const int n_draft = getenv("HON6_NDRAFT") ? atoi(getenv("HON6_NDRAFT")) : 1;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mtp = true;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "per_layer_token_embd.weight";
    ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr;
    mp.tensor_buft_overrides = ov;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, true);
    toks.resize(n);

    if (const char * fs = getenv("HON6_TOKSTAT")) {   // 统计词频：HON6_TOKSTAT=输入文件，结果写 输入文件.ids（按频次降序的 int32）
        FILE * f = fopen(fs, "rb"); std::string all; char buf[1 << 16]; size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, r);
        fclose(f);
        std::vector<int64_t> cnt(llama_vocab_n_tokens(vocab), 0);
        std::vector<llama_token> tk(1 << 20);
        for (size_t i = 0; i < all.size(); ) {
            size_t e = std::min(all.size(), i + 200000);
            while (e < all.size() && (all[e] & 0xC0) == 0x80) ++e;   // 不切断 UTF-8
            const int k = llama_tokenize(vocab, all.data() + i, e - i, tk.data(), tk.size(), false, true);
            for (int j = 0; j < k; ++j) ++cnt[tk[j]];
            i = e;
        }
        std::vector<int32_t> ids(cnt.size());
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        int nz = 0; for (auto c : cnt) nz += c > 0;
        FILE * o = fopen((std::string(fs) + ".ids").c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), o); fclose(o);
        printf("词表 %zu，出现过 %d 个\n", ids.size(), nz);
        return 0;
    }
    Hon6T h(*model, getenv("HON6_CTX") ? atoi(getenv("HON6_CTX")) : 8192);
    if (getenv("HON6_MULTI_PPL")) {   // 多路前向验证：两段文本各读前 PRE 个，再逐步打分；单路逐路前向 vs 两路拼一批前向，PPL 应一致
        const int nv = h.n_vocab, half = (int) toks.size() / 2, PRE = atoi(getenv("HON6_MULTI_PPL"));
        std::vector<int32_t> S[2] = { std::vector<int32_t>(toks.begin(), toks.begin() + half), std::vector<int32_t>(toks.begin() + half, toks.begin() + 2 * half) };
        if (getenv("HON6_MULTI_SAME")) S[1] = S[0];   // 两路同一段：拼批后两路逐位应相同
        std::vector<float> lg((size_t) TMAX * nv);
        auto lp = [&](const float * x, int tgt) { double mx = -1e30; for (int v = 0; v < nv; ++v) mx = std::max(mx, (double) x[v]); double se = 0; for (int v = 0; v < nv; ++v) se += exp(x[v] - mx); return -(x[tgt] - mx - log(se)); };
        const int pat[] = {1, 3, 5, 2, 8, 4, 6, 1, 7, 2};   // 每步前向行数；只提交其中一部分（练回退）
        if (getenv("HON6_REF_LLAMA")) {   // llama.cpp 参照
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = getenv("HON6_REF_UB") ? atoi(getenv("HON6_REF_UB")) : 4096; cp.n_seq_max = 1;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
            for (int q = 0; q < 2; ++q) {
                llama_context * lc = llama_init_from_model(model, cp);
                llama_batch b = llama_batch_init(half, 0, 1);
                for (int i = 0; i < half - 1; ++i) { b.token[i] = S[q][i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= PRE; }
                b.n_tokens = half - 1;
                if (llama_decode(lc, b)) { fprintf(stderr, "llama 读入失败\n"); return 1; }
                double nl = 0; int cn = 0; FILE * fd = getenv("HON6_REF_DUMP") ? fopen((std::string(getenv("HON6_REF_DUMP")) + "_llama_" + char('A' + q)).c_str(), "w") : nullptr;
                for (int i = PRE; i < half - 1; ++i) { const double v = lp(llama_get_logits_ith(lc, i), S[q][i + 1]); nl += v; ++cn; if (fd) fprintf(fd, "%d %.6f\n", i, v); }
                if (fd) fclose(fd);
                printf("llama.cpp 参照 %c 段 %d 个 PPL %.5f\n", 'A' + q, cn, exp(nl / cn));
                llama_batch_free(b); llama_free(lc);
            }
        }
        static const int RT = getenv("HON6_REF_T") ? atoi(getenv("HON6_REF_T")) : TMAX;
        for (int q = 0; q < 2; ++q) {   // 参照：每路单独、每次 RT 个全部提交
            h.use_seq(q); h.reset(); double nl = 0; int cn = 0;
            FILE * fd = getenv("HON6_REF_DUMP") ? fopen((std::string(getenv("HON6_REF_DUMP")) + "_T" + std::to_string(RT) + "_" + char('A' + q)).c_str(), "w") : nullptr;
            for (int i = 0; i < half - 1; i += RT) {
                const int T = std::min(RT, half - 1 - i); int32_t a2[TMAX]; h.forward(&S[q][i], T, a2);
                if (i + T > PRE) { CK(hipMemcpy(lg.data(), h.logits, (size_t) T * nv * 4, hipMemcpyDeviceToHost));
                    for (int t = std::max(0, PRE - i); t < T; ++t) { const double v = lp(lg.data() + (size_t) t * nv, S[q][i + t + 1]); nl += v; ++cn; if (fd) fprintf(fd, "%d %.6f\n", i + t, v); } }
                h.commit(&S[q][i], T, T);
            }
            if (fd) fclose(fd);
            printf("参照 T=%d %c 段 %d 个 PPL %.5f\n", RT, 'A' + q, cn, exp(nl / cn));
        }
        if (getenv("HON6_REF_ONLY")) return 0;
        const int mode_only = getenv("HON6_MULTI_MODE") ? atoi(getenv("HON6_MULTI_MODE")) : -1;
        for (int mode = 0; mode < 2; ++mode) {
            if (mode_only >= 0 && mode != mode_only) continue;
            int cur[2]; double nll[2] = {0, 0}; int cnt[2] = {0, 0};
            for (int q = 0; q < 2; ++q) {
                h.use_seq(q); h.reset();
                for (int i = 0; i < PRE; i += TMAX) { const int T = std::min(TMAX, PRE - i); int32_t a2[TMAX]; h.forward(&S[q][i], T, a2); h.commit(&S[q][i], T, T); }
                cur[q] = PRE;
            }
            for (int step = 0; ; ++step) {
                int Ts[2], r0[2], sid[2] = {0, 1}; const int32_t * tp[2];
                bool any = false;
                static const int qoff = getenv("HON6_MULTI_SAME") ? 0 : 3;
                for (int q = 0; q < 2; ++q) { Ts[q] = std::min(pat[(step + qoff * q) % 10], half - 1 - cur[q]); any |= Ts[q] > 0; }
                if (!any || Ts[0] <= 0 || Ts[1] <= 0) break;
                int32_t arg[TMAX];
                if (mode == 1) {
                    for (int q = 0; q < 2; ++q) tp[q] = &S[q][cur[q]];
                    h.forward_multi(2, sid, tp, Ts, arg);
                    CK(hipMemcpy(lg.data(), h.logits, (size_t) (Ts[0] + Ts[1]) * nv * 4, hipMemcpyDeviceToHost));
                    r0[0] = 0; r0[1] = Ts[0];
                } else {
                    for (int q = 0; q < 2; ++q) {
                        h.use_seq(q); h.forward(&S[q][cur[q]], Ts[q], arg);
                        CK(hipMemcpy(lg.data() + (size_t) (q ? Ts[0] : 0) * nv, h.logits, (size_t) Ts[q] * nv * 4, hipMemcpyDeviceToHost));
                    }
                    r0[0] = 0; r0[1] = Ts[0];
                }
                static int nsame = 0, ndiff = 0;
                if (getenv("HON6_MULTI_SAME") && mode == 1 && Ts[0] == Ts[1]) {
                    bool same = memcmp(lg.data(), lg.data() + (size_t) Ts[0] * nv, (size_t) Ts[0] * nv * 4) == 0;
                    (same ? nsame : ndiff)++;
                    if (!same && ndiff <= 3) { double md = 0; for (size_t z = 0; z < (size_t) Ts[0] * nv; ++z) md = std::max(md, (double) fabs(lg[z] - lg[z + (size_t) Ts[0] * nv])); printf("  第 %d 步两路 logits 不同，最大差 %.5f\n", step, md); }
                }
                if (getenv("HON6_MULTI_SAME") && mode == 1 && step % 50 == 49) printf("  到第 %d 步：同长步 %d 次逐位相同、%d 次不同\n", step, nsame, ndiff);
                for (int q = 0; q < 2; ++q) {
                    static const bool nopart = getenv("HON6_MULTI_FULL");
                    const int c = nopart ? Ts[q] : std::max(1, (Ts[q] + 1) / 2 + (step % 2));   // 提交前 c 个
                    const int cc = std::min(c, Ts[q]);
                    for (int t = 0; t < cc; ++t) { nll[q] += lp(lg.data() + (size_t) (r0[q] + t) * nv, S[q][cur[q] + t + 1]); ++cnt[q]; }
                    h.use_seq(q); h.commit(&S[q][cur[q]], cc, Ts[q], mode ? r0[q] : 0);
                    cur[q] += cc;
                }
            }
            printf("%s：A 段 %d 个 PPL %.5f，B 段 %d 个 PPL %.5f\n", mode ? "两路拼批" : "逐路单独", cnt[0], exp(nll[0] / cnt[0]), cnt[1], exp(nll[1] / cnt[1]));
        }
        return 0;
    }
    if (getenv("HON6_XFER_TEST")) {   // 状态迁移验证：llama.cpp 读前 n-1 个，迁移，两边各算最后一个 token 的输出比较
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = h.n_ctx; cp.n_batch = 4096; cp.n_ubatch = 4096; cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
        llama_context * lctx = llama_init_from_model(model, cp);
        if (!lctx) { fprintf(stderr, "建上下文失败\n"); return 1; }
        const int ksplit = getenv("HON6_XFER_SPLIT") ? atoi(getenv("HON6_XFER_SPLIT")) : (int) toks.size() - 1;
        std::vector<int32_t> pre(toks.begin(), toks.begin() + ksplit);
        auto c0 = std::chrono::high_resolution_clock::now();
        if (llama_decode(lctx, llama_batch_get_one(pre.data(), (int32_t) pre.size()))) { fprintf(stderr, "读入失败\n"); return 1; }
        llama_synchronize(lctx);
        auto c1 = std::chrono::high_resolution_clock::now();
        fprintf(stderr, "llama.cpp 读入 %zu 个：%.0f tok/s\n", pre.size(), pre.size() / std::chrono::duration<double>(c1 - c0).count());
        const int xs = atoi(getenv("HON6_XFER_TEST"));
        if (xs < 0) {   // 基准：hon6t 自己读入
            h.reset();
            for (size_t i = 0; i < pre.size(); i += TMAX) { const int T = (int) std::min<size_t>(TMAX, pre.size() - i); int32_t ar2[TMAX]; h.forward(&pre[i], T, ar2); h.commit(&pre[i], T, T); }
        } else if (h.import_llama(lctx, pre, xs, 0)) return 1;
        if (getenv("HON6_XFER_PPL")) {   // 读入的是前 k 个（pre），hon6t 接着前向 toks[k..n-2]，给 toks[k+1..n-1] 打分
            const int k = (int) pre.size(), nv = h.n_vocab;
            std::vector<float> lg((size_t) TMAX * nv);
            double nll = 0; int cnt = 0;
            for (int i = k; i < (int) toks.size() - 1; i += TMAX) {
                const int T = std::min(TMAX, (int) toks.size() - 1 - i);
                int32_t a2[TMAX]; h.forward(&toks[i], T, a2);
                CK(hipMemcpy(lg.data(), h.logits, (size_t) T * nv * 4, hipMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    const float * x = lg.data() + (size_t) t * nv; double mx = -1e30; for (int v = 0; v < nv; ++v) mx = std::max(mx, (double) x[v]);
                    double se = 0; for (int v = 0; v < nv; ++v) se += exp(x[v] - mx);
                    nll += -(x[toks[i + t + 1]] - mx - log(se)); ++cnt;
                }
                h.commit(&toks[i], T, T);
            }
            printf("拆分 PPL xs=%d：前 %d 个读入，后 %d 个 PPL %.4f\n", xs, k, cnt, exp(nll / cnt));
            return 0;
        }
        int32_t last = toks.back();
        if (llama_decode(lctx, llama_batch_get_one(&last, 1))) return 1;
        const float * ref = llama_get_logits_ith(lctx, -1);
        int32_t arg[TMAX];
        h.forward(&last, 1, arg);
        std::vector<float> got(h.n_vocab);
        CK(hipMemcpy(got.data(), h.logits, (size_t) h.n_vocab * 4, hipMemcpyDeviceToHost));
        int ar = 0, ag = 0; double md = 0, mr = 0;
        for (int v = 0; v < h.n_vocab; ++v) { if (ref[v] > ref[ar]) ar = v; if (got[v] > got[ag]) ag = v; md = std::max(md, (double) fabs(ref[v] - got[v])); mr = std::max(mr, (double) fabs(ref[v])); }
        // 概率 KL(ref‖got)
        double mx1 = ref[ar], mx2 = got[ag], z1 = 0, z2 = 0;
        for (int v = 0; v < h.n_vocab; ++v) { z1 += exp(ref[v] - mx1); z2 += exp(got[v] - mx2); }
        double kl = 0; for (int v = 0; v < h.n_vocab; ++v) { const double p = exp(ref[v] - mx1) / z1, q = exp(got[v] - mx2) / z2; if (p > 1e-12) kl += p * log(p / std::max(q, 1e-30)); }
        printf("迁移验证 xs=%d：argmax llama %d / hon6t %d，最大差 %.4f（logit 量级 %.2f），KL %.6f\n", xs, ar, ag, md, mr, kl);
        return 0;
    }
    if (const char * sp = getenv("HON6_SERVE")) {   // 服务模式：HON6_SERVE=端口，HON6_MODEL_ID=模型名
        const int rc = hon6_serve(h, vocab, atoi(sp), getenv("HON6_MODEL_ID") ? getenv("HON6_MODEL_ID") : "qwen4-35b");
        llama_model_free(model);
        return rc;
    }
    // 长上下文测速：假定前面已有 P 个位置（K/V 为零，索引键随机），提示词接在后面
    if (const char * fp = getenv("HON6_FAKEPOS")) {
        const int P = atoi(fp);
        for (size_t il = 0; il < h.idx_pool.size(); ++il) if (h.idx_pool[il]) {
            k_fill_rand<<<1024, 256>>>(h.idx_pool[il], (size_t) (P / h.kpool + 1) * h.idx_dim, 1234u + il);
            k_f32_to_f16<<<1024, 256>>>(h.idx_pool[il], h.idx_pool16[il], (size_t) (P / h.kpool + 1) * h.idx_dim);
            k_fill_rand<<<1024, 256>>>(h.idx_raw[il], (size_t) P * h.idx_dim, 777u + il);
        }
        CK(hipDeviceSynchronize());
        h.pos = P;
        fprintf(stderr, "hon6t：假定已有 %d 个位置\n", P);
    }
    const int TP = getenv("HON6_TP") ? atoi(getenv("HON6_TP")) : TMAX;   // 读入分块大小

    // 困惑度：按 TP 分块前向，取每个位置的 logits
    if (getenv("HON6_PPL")) {
        const int nv = h.n_vocab;
        std::vector<float> lg((size_t) TMAX * nv);
        double nll = 0; int cnt = 0;
        for (int i = 0; i < n - 1; i += TP) {
            const int T = std::min(TP, n - 1 - i);
            int32_t arg[TMAX];
            h.forward(&toks[i], T, arg);
            CK(hipMemcpy(lg.data(), h.logits, (size_t) T * nv * 4, hipMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                const float * x = lg.data() + (size_t) t * nv;
                double mx = -1e30; for (int v = 0; v < nv; ++v) mx = std::max(mx, (double) x[v]);
                double se = 0; for (int v = 0; v < nv; ++v) se += exp(x[v] - mx);
                nll += -(x[toks[i + t + 1]] - mx - log(se)); ++cnt;
                if (getenv("HON6_PPL_DUMP")) fprintf(stderr, "位 %d %.6f\n", i + t, -(x[toks[i + t + 1]] - mx - log(se)));
                if (getenv("HON6_GDN_DBG") && t == T - 1 && i < 4) {
                    int il0 = 0; while (il0 < h.n_layer && !h.gdn_pend[il0]) ++il0;
                    std::vector<float> sb((size_t) h.ssm_nv * h.ssm_d * h.ssm_d), pb((size_t) TMAX * h.ssm_nv * 257);
                    CK(hipMemcpy(sb.data(), h.ssm[il0][0], sb.size() * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(pb.data(), h.gdn_pend[il0], pb.size() * 4, hipMemcpyDeviceToHost));
                    double cs = 0, cp = 0; for (float v : sb) cs += v; for (size_t q = 0; q < (size_t) h.ssm_nv * 257; ++q) cp += pb[q];
                    fprintf(stderr, "步 %d 层 %d S和 %.9g 记录0和 %.9g decay0 %.9g\n", i, il0, cs, cp, pb[256]);
                }
            }
            h.commit(&toks[i], T, T);
        }
        printf("hon6t 分块 %d：%d 个位置 PPL %.4f\n", TP, cnt, exp(nll / cnt));
        return 0;
    }

    // 读入提示词（分块），同时给 MTP 层填缓存
    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t next = 0;
    for (int i = 0; i < n; i += TP) {
        const int T = std::min(TP, n - i);
        int32_t arg[TMAX];
        h.forward(&toks[i], T, arg);
        h.commit(&toks[i], T, T);
        next = arg[T - 1];
        if (getenv("HON6_DBG") && (next < 0 || next >= h.n_vocab)) { fprintf(stderr, "读入块 %d（T=%d）argmax 非法：", i, T); for (int t = 0; t < T; ++t) fprintf(stderr, " %d", arg[t]); fprintf(stderr, "\n"); }
        if (h.il_mtp >= 0 && n_draft > 0) {
            int32_t nt[TMAX];
            for (int t = 0; t < T; ++t) nt[t] = i + t + 1 < n ? toks[i + t + 1] : next;
            h.mtp(h.res, nt, T, i + 1);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "读入 %d 个 token：%.1f tok/s\n", n, n / std::chrono::duration<double>(t1 - t0).count());



    if (getenv("HON6_SAMP_TEST")) {   // 新旧采样内核对比：同一组 logits、同一批随机数，选中的词是否一致 + 耗时
        int32_t in[TMAX], y[TMAX]; for (int i = 0; i < 8; ++i) in[i] = toks[std::min((int) toks.size() - 1, 10 + i * 37)];
        h.forward(in, 8, y);
        float * du; int32_t * da, * db; CK(hipMalloc(&du, 8 * 4)); CK(hipMalloc(&da, 8 * 4)); CK(hipMalloc(&db, 8 * 4));
        std::mt19937 rg(1); std::uniform_real_distribution<float> U(0.f, 1.f);
        struct Cf { float t; int k; float p, mp; } cfs[] = { {1.f, 40, 0.95f, 0.05f}, {0.7f, 20, 0.8f, 0.f}, {1.f, 1000, 1.f, 0.f}, {1.3f, 64, 0.9f, 0.01f} };
        for (auto c : cfs) {
            int same = 0, tot = 0; double ta = 0, tb = 0;
            for (int r = 0; r < 300; ++r) {
                float uu[8], A[8], Bv[8]; int32_t a8[8], b8[8]; (void) A; (void) Bv;
                for (int t = 0; t < 8; ++t) uu[t] = U(rg);
                CK(hipMemcpy(du, uu, 32, hipMemcpyHostToDevice));
                auto t0 = std::chrono::high_resolution_clock::now();
                k_sample<<<8, 1024, 0, h.st>>>(h.logits, h.n_vocab, h.n_vocab, c.t, c.k, c.p, c.mp, du, da); CK(hipStreamSynchronize(h.st));
                auto t1 = std::chrono::high_resolution_clock::now();
                k_sample_k<<<8, 1024, 0, h.st>>>(h.logits, h.n_vocab, h.n_vocab, c.t, c.k, c.p, c.mp, du, db); CK(hipStreamSynchronize(h.st));
                auto t2 = std::chrono::high_resolution_clock::now();
                ta += std::chrono::duration<double, std::milli>(t1 - t0).count(); tb += std::chrono::duration<double, std::milli>(t2 - t1).count();
                CK(hipMemcpy(a8, da, 32, hipMemcpyDeviceToHost)); CK(hipMemcpy(b8, db, 32, hipMemcpyDeviceToHost));
                for (int t = 0; t < 8; ++t) { same += a8[t] == b8[t]; ++tot; }
            }
            printf("温度 %.1f top_k %d top_p %.2f min_p %.2f：一致 %d/%d，旧 %.3f ms，新 %.3f ms（8 行）\n", c.t, c.k, c.p, c.mp, same, tot, ta / 300, tb / 300);
        }
        return 0;
    }
    if (getenv("HON6_BENCH_STEP")) {
        int32_t in[TMAX], y[TMAX]; for (int i = 0; i < TMAX; ++i) in[i] = next;
        auto tm = [&](const char * name, auto fn) {
            fn(); fn();
            const int reps = 30;
            auto a = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < reps; ++i) fn();
            auto b = std::chrono::high_resolution_clock::now();
            printf("%-14s %.2f ms\n", name, std::chrono::duration<double, std::milli>(b - a).count() / reps);
        };
        for (int T = 1; T <= TMAX; ++T) { char nm[32]; snprintf(nm, 32, "主前向 T=%d", T); tm(nm, [&] { h.forward(in, T, y); }); }
        for (int T = 1; T <= 3; ++T) { char nm[32]; snprintf(nm, 32, "MTP T=%d", T); tm(nm, [&] { h.mtp(h.res, in, T, h.pos); }); }
        return 0;
    }
    // MoE 微基准：用读入最后一块的路由输入，轮换 40 层权重
    if (getenv("HON6_BENCH_MOE")) {
        const int T = atoi(getenv("HON6_BENCH_MOE"));
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        const auto & L0 = model->layers[0];
        HON6_TSW_MAIN(T, (k3_route<TT><<<1, 256, 0, h.st>>>(h.moe_logit, h.d_route, h.gs, h.us, h.sg, h.h16, h.n_ff)));
        MoeRoute hr; CK(hipMemcpy(&hr, h.d_route, sizeof hr, hipMemcpyDeviceToHost));
        const double gu_bytes = (double) hr.nu * 2 * 512 * rb(L0.ffn_gate_exps), dn_bytes = (double) hr.nu * 2048 * rb(L0.ffn_down_exps) + 2048.0 * rb(L0.ffn_down_shexp);
        for (int grid : {32, 64, 128, 256, 512}) {
            for (int kind = 0; kind < 3; ++kind) {
                CK(hipEventRecord(e0, h.st));
                const int reps = 5;
                for (int r = 0; r < reps; ++r) for (int il = 0; il < h.n_layer; ++il) {
                    const auto & L = model->layers[il];
                    if (kind == 0) { HON6_TSW_MAIN(T, (k3_moe_gu<TT><<<grid, 256, 0, h.st>>>(h.d_route, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                            rb(L.ffn_gate_exps), h.n_ff, h.mixed16, h.h16))); }
                    else if (kind == 1) { HON6_TSW_MAIN(T, (k3_moe_down<TT><<<grid, 256, 0, h.st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), h.d_route, h.h16, h.n_ff,
                            (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), h.res_m, h.lo + h.hc_lr))); }
                    else { HON6_TSW_MAIN(T, (k3_route<TT><<<1, 256, 0, h.st>>>(h.moe_logit, h.d_route, h.gs, h.us, h.sg, h.h16, h.n_ff))); }
                }
                CK(hipEventRecord(e1, h.st)); CK(hipEventSynchronize(e1));
                float ms; CK(hipEventElapsedTime(&ms, e0, e1));
                const double us = ms * 1e3 / (reps * h.n_layer);
                if (kind == 2) { if (grid == 32) printf("T=%d 路由内核 %.1f us\n", T, us); continue; }
                printf("T=%d 并集 %d 专家 %s 网格 %d：%.1f us，%.1f GB/s\n", T, hr.nu, kind ? "down" : "gate/up", grid, us, (kind ? dn_bytes : gu_bytes) / (us * 1e3));
            }
        }
        return 0;
    }

    // 生成
    std::vector<int32_t> out;
    int32_t draft[TMAX] = {0};
    int nd = 0;
    if (h.il_mtp >= 0 && n_draft > 0) {
        // 最后一个提示词位置的草稿：MTP 在位置 n 用 h_{n-1} 和 next
        nd = 0;
        // h.mtp 在读入最后一块时已经算过位置 n 的 MTP，返回的就是草稿；这里重算一次最简单
        draft[0] = h.mtp(h.res + (size_t) ((n - 1) % TP) * HD, &next, 1, n);
        nd = 1;
        for (int k = 1; k < n_draft; ++k) { draft[k] = h.mtp(h.res_m, &draft[k - 1], 1, n + k); ++nd; }
    }
    // 提示词查找（n-gram 猜词）：HON6_PLD=最短匹配,最长匹配（默认 2,6；0 关）。历史里找尾部 n 元组最近一次出现，
    // 用它后面的 token 当草稿（最多 TMAX-1 个），没命中再用 MTP 草稿
    int pld_min = 4, pld_max = 8;   // 12-07 扫过：4,8 最好，2,6 写作掉 8%
    if (const char * e = getenv("HON6_PLD")) { pld_min = atoi(e); const char * c = strchr(e, ','); if (c) pld_max = atoi(c + 1); }
    int pld_hits = 0, pld_acc = 0;
    const bool pld_mc = getenv("HON6_PLD_MC") && atoi(getenv("HON6_PLD_MC"));   // MTP 草稿接 n-gram 续猜：实测不快，默认关
    int pld_g = 0;   // 最近一次命中的匹配长度
    auto pld = [&](int32_t nxt, int32_t * d) -> int {
        if (pld_min <= 0) return 0;
        const auto & H = h.hist_tok;
        const int L = (int) H.size() + 1;
        auto at = [&](int i) { return i == L - 1 ? nxt : H[i]; };
        for (int g = std::min(pld_max, L - 1); g >= pld_min; --g) {
            for (int i = L - 1 - g; i >= 0; --i) {   // 候选结尾 i+g-1 < L-1
                bool ok = true;
                for (int j = 0; j < g && ok; ++j) ok = at(i + j) == at(L - g + j);
                if (!ok) continue;
                int k = 0;
                while (k < TMAX - 1 && i + g + k < L) { d[k] = at(i + g + k); ++k; }
                if (k > 0) { pld_g = g; return k; }
            }
        }
        return 0;
    };
    // 自适应：桶 = 草稿来源（0 MTP；1..8 = n-gram 匹配长度档 × 首词是否与 MTP 一致），按位置统计条件接受率；
    // 步时按 T 在线平均。选使「期望产出 / 步时」最大的来源和长度（HON6_PLD_ADAPT=0 关，退回「命中就用满」）
    const bool adapt = !getenv("HON6_PLD_ADAPT") || atoi(getenv("HON6_PLD_ADAPT"));
    double st_ms[TMAX + 1] = {0, 13.7, 16.8, 20.0, 23.7, 27.0, 30.3, 33.6, 36.9, 40.0, 43.0, 46.0, 49.0, 52.0, 55.0, 58.0, 61.0}; int st_n[TMAX + 1] = {0};   // 步时初值故意偏乐观：让长草稿先被试到、学到接受率，实测步时在线修正
    double bk_prop[9][TMAX] = {}, bk_acc[9][TMAX] = {};
    static const double pr_pld = getenv("HON6_PR_PLD") ? atof(getenv("HON6_PR_PLD")) : 0.97, pr_n = getenv("HON6_PR_N") ? atof(getenv("HON6_PR_N")) : 1;   // 猜词草稿几乎全中：先验 0.97、伪计数 1（原 0.85/4 偏保守，写代码 +4%）
    auto prior = [&](int b) { return b == 0 ? 0.7 : (b % 2 == 1 ? pr_pld : 0.35); };
    auto pacc = [&](int b, int j) { return (bk_acc[b][j] + pr_n * prior(b)) / (bk_prop[b][j] + pr_n); };
    int cur_b = 0;
    auto choose = [&](int b, int kmax, int & kbest) {   // 返回该来源的最佳收益，kbest 为长度（0 表示不投机）
        double best = 1.0 / st_ms[1], e = 1.0, pr = 1.0; kbest = 0;
        for (int k = 1; k <= kmax; ++k) { pr *= pacc(b, k - 1); e += pr; const double v = e / st_ms[k + 1]; if (v > best) { best = v; kbest = k; } }
        return best;
    };
    const bool chain_dev = !getenv("HON6_CHAIN_DEV") || atoi(getenv("HON6_CHAIN_DEV"));   // 多草稿时设备端连猜
    const bool fuse_mtp = getenv("HON6_FUSE_MTP") && atoi(getenv("HON6_FUSE_MTP"));   // MTP 接在主前向的图里：每行都要算 MTP，实测不快，默认关
    int steps = 0, acc_total = 0;
    double tf = 0, tm_ = 0;
    out.push_back(next);
    bool from_pld = false;
    auto g0 = std::chrono::high_resolution_clock::now();
    while ((int) out.size() < n_gen) {
        int32_t in[TMAX]; in[0] = next;
        for (int k = 0; k < nd; ++k) in[1 + k] = draft[k];
        const int T = 1 + nd;
        const int p0 = h.pos;
        int32_t y[TMAX];
        auto q0 = std::chrono::high_resolution_clock::now();
        const bool fuse = fuse_mtp && h.il_mtp >= 0 && n_draft == 1;
        h.forward(in, T, y, fuse);
        auto q1 = std::chrono::high_resolution_clock::now();
        tf += std::chrono::duration<double, std::milli>(q1 - q0).count();
        int a = 0;
        while (a < nd && draft[a] == y[a]) ++a;
        if (from_pld) { ++pld_hits; pld_acc += a; }
        if (getenv("HON6_HIST")) fprintf(stderr, "步 草稿%d 接受%d 来源%s\n", nd, a, from_pld ? "猜词" : "MTP");
        { const double ms = std::chrono::duration<double, std::milli>(q1 - q0).count() + (h.il_mtp >= 0 && n_draft > 0 ? 0.85 : 0);
          st_ms[T] = st_n[T] < 8 ? (st_ms[T] * (st_n[T] + 2) + ms) / (st_n[T] + 3) : 0.9 * st_ms[T] + 0.1 * ms; ++st_n[T];
          for (int j = 0; j < nd && j <= a; ++j) { bk_prop[cur_b][j] += 1; if (j < a) bk_acc[cur_b][j] += 1; } }
        h.commit(in, a + 1, T);
        for (int k = 0; k <= a; ++k) out.push_back(y[k]);
        acc_total += a; ++steps;
        next = y[a];
        if (h.il_mtp >= 0 && n_draft > 0) {
            int32_t nt[TMAX];
            for (int k = 0; k <= a; ++k) nt[k] = y[k];
            auto q2 = std::chrono::high_resolution_clock::now();
            if (n_draft > 1 && chain_dev && !fuse) {
                h.mtp_chain(h.res, nt, a + 1, p0 + 1, n_draft, draft);
                tm_ += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - q2).count();
                nd = n_draft;
            } else {
            draft[0] = fuse ? h.mtp_arg[a] : h.mtp(h.res, nt, a + 1, p0 + 1);
            tm_ += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - q2).count();
            nd = 1;
            }
            for (int k = nd; k < n_draft; ++k) {
                const float * hl = h.res_m + (size_t) (k == 1 ? a : 0) * HD;   // 上一次 MTP 最后一个 token 的残差
                draft[k] = h.mtp(hl, &draft[k - 1], 1, p0 + a + 1 + k); ++nd;
            }
        }
        from_pld = false; cur_b = 0;
        {
            int32_t pd[TMAX]; int k = pld(next, pd);
            const bool has_mtp = h.il_mtp >= 0 && n_draft > 0;
            // 猜词没接上时：把 MTP 猜的 token 接在末尾再查一次，查到就用「MTP 草稿 + 照抄后续」（桶 8）
            int bucket_mc = -1;
            if (k == 0 && has_mtp && pld_mc) {
                h.hist_tok.push_back(next);
                int32_t pc[TMAX]; const int k2 = pld(draft[0], pc);
                h.hist_tok.pop_back();
                if (k2 > 0) { pd[0] = draft[0]; for (int j = 0; j < k2 && j + 1 < TMAX - 1; ++j) pd[j + 1] = pc[j]; k = std::min(k2 + 1, TMAX - 1); bucket_mc = 8; }
            }
            if (k > 0 && !adapt) { for (int j = 0; j < k; ++j) draft[j] = pd[j]; nd = k; from_pld = true; }
            else if (adapt) {
                int km = 0, kp = 0; double vm = -1, vp = -1;
                if (has_mtp) vm = choose(0, nd, km);
                int bp = 0;
                if (k > 0) { bp = bucket_mc >= 0 ? bucket_mc : std::min(1 + 2 * (std::min(pld_g, 5) - pld_min > 3 ? 3 : std::min(pld_g, 5) - pld_min) + (has_mtp && pd[0] == draft[0] ? 0 : 1), 7); vp = choose(bp, k, kp); }
                if (vp > vm && kp > 0) { for (int j = 0; j < kp; ++j) draft[j] = pd[j]; nd = kp; from_pld = true; cur_b = bp; }
                else if (has_mtp) { nd = km; cur_b = 0; }
                else nd = 0;
            }
        }
    }
    auto g1 = std::chrono::high_resolution_clock::now();
    std::string text;
    for (int k = 0; k < n_gen; ++k) { char buf[256]; int l = llama_token_to_piece(vocab, out[k], buf, sizeof buf, 0, true); text.append(buf, std::max(0, l)); }
    printf("hon6t 续写：%s\n", text.c_str());
    const double sec = std::chrono::duration<double>(g1 - g0).count();
    printf("主机：上传+PLE %.3f ms，发射 %.3f ms，等待 %.3f ms（%d 次）\n", h.th_up / h.th_n, h.th_launch / h.th_n, h.th_wait / h.th_n, h.th_n);
    printf("每步：主前向 %.2f ms，MTP %.2f ms，合计 %.2f ms\n", tf / steps, tm_ / steps, sec * 1e3 / steps);
    printf("猜词命中 %d 步，接受 %.2f 个/步\n", pld_hits, pld_hits ? (double) pld_acc / pld_hits : 0.0);
    printf("hon6t 生成 %.1f tok/s（%d 步，平均每步接受草稿 %.2f 个，草稿数 %d）\n", out.size() / sec, steps, steps ? (double) acc_total / steps : 0.0, n_draft);
    llama_model_free(model);
    return 0;
}
#endif // HON6RT_LIB
