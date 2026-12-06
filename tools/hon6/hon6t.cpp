// hon6t：千问4 多 token 引擎 —— 一次前向 T 个 token（投机验证 / 分块读入），MTP 草稿，贪心投机解码
// 权重直接用 llama.cpp 加载进显存的那份；前向全部是 hon6 自己的内核。
#include "hon6-p.cuh"
__global__ void k_empty() {}
#define HON6_TSW(T, EXPR) switch (T) { case 1: { constexpr int TT = 1; EXPR; } break; case 2: { constexpr int TT = 2; EXPR; } break; \
                                       case 3: { constexpr int TT = 3; EXPR; } break; default: { constexpr int TT = 4; EXPR; } break; }

#include "llama.h"
#include "llama-model.h"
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
template <typename T> static T * dalloc(size_t n) { void * p; CK(hipMalloc(&p, n * sizeof(T))); CK(hipMemset(p, 0, n * sizeof(T))); return (T *) p; }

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
    float * pin_emb = nullptr;
    // 线性注意力状态：每层 TMAX+1 个槽轮转
    std::vector<std::array<float *, TMAX + 1>> ssm, conv;
    int slot = 0;
    // 注意力缓存（含 MTP 层）
    std::vector<__half *> kc, vc;
    std::vector<float *> idx_raw, idx_pool;
    std::vector<_Float16 *> idx_pool16;
    // PLE
    float * ple_emb, * ple_key, * ple_val, * ple_keyn, * ple_qn, * ple_gated, * ple_norm, * ple_hist, * ple_hist_bak, * ple_conv;
    std::vector<float> h_emb;
    std::vector<int32_t> hist_tok;
    int pos = 0;             // 已提交的 token 数
    float * apart = nullptr; float2 * apml = nullptr; unsigned * acnt = nullptr;   // 生成注意力分段结果
    float * R = nullptr;     // 当前前向作用的残差（res 或 res_m）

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
        if (n_embd != NE || hc != HC || hc_lr + hc != LOS || n_ff != 512 || (int) hp.n_ff_shexp != n_ff) { fprintf(stderr, "hon6t：维度不符\n"); exit(1); }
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
        logits = dalloc<float>((size_t) T * n_vocab); d_argmax = dalloc<int32_t>(T); d_amax = dalloc<unsigned long long>(T); d_route = dalloc<MoeRoute>(1); d_slot = dalloc<int32_t>(1); d_sink = dalloc<int>(1);
        CK(hipStreamCreateWithFlags(&st2, hipStreamNonBlocking));
        CK(hipHostMalloc(&pin_tok, 64)); CK(hipHostMalloc(&pin_pos, 64)); CK(hipHostMalloc(&pin_arg, 64));
        emb = dalloc<float>(T * NE); eh16 = dalloc<_Float16>(T * HC * 2 * NE);
        const int nl = n_layer + 1;
        ssm.resize(nl); conv.resize(nl);
        kc.assign(nl, nullptr); vc.assign(nl, nullptr); idx_raw.assign(nl, nullptr); idx_pool.assign(nl, nullptr); idx_pool16.assign(nl, nullptr);
        for (int il = 0; il < nl; ++il) {
            if (il < n_layer && hp.is_recr(il)) {
                for (int s = 0; s <= TMAX; ++s) { ssm[il][s] = dalloc<float>((size_t) ssm_nv * ssm_d * ssm_d); conv[il][s] = dalloc<float>((size_t) 3 * conv_ch); }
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
    bool pmode = getenv("HON6_P") && atoi(getenv("HON6_P"));
    PArgs pa{}; int pa_T = 0, pa_nmv = 0, pgrid = 0;
    unsigned * pbar = dalloc<unsigned>(16);
    void p_flush() {
        if (pa.n_op == 0) return;
        pa.bar = pbar;
        HON6_TSW(pa_T, (k_persist<TT><<<pgrid_for(TT), 256, 0, st>>>(pa)));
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
        if (!pgrid_t[TT]) { HON6_TSW(TT, (pgrid_t[TT] = pgrid_calc<TT>())); }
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
        Mv3Group g{}; int blk = 0;
        for (const auto & s : segs) { g.s[g.n] = s; g.blk_start[g.n] = blk; blk += (s.nrows + 8 * s.rpw - 1) / (8 * s.rpw); ++g.n; }
        g.blk_start[g.n] = blk; g.res = R; g.inj = lo + hc_lr; g.amax = d_amax;
        if (pmode) {
            POp & o = p_push(T, PO_MV, blk, true);
            pa.mg[pa_nmv] = g; o.ia = pa_nmv++; o.ib = K; o.p[0] = x; o.p[1] = x16;
            return;
        }
        k3_mv_group<T><<<blk, 256, 0, st>>>(g, x, x16, K);
    }
    void mv_group(int T, std::initializer_list<Mv3Seg> segs, const float * x, const _Float16 * x16, int K) {
        switch (T) {
            case 1: mv_group_t<1>(segs, x, x16, K); break;
            case 2: mv_group_t<2>(segs, x, x16, K); break;
            case 3: mv_group_t<3>(segs, x, x16, K); break;
            default: mv_group_t<4>(segs, x, x16, K); break;
        }
    }

    // MTP 草稿输出头只算高频词：子表 sub_out（行按 sub_ids 收集），argmax 后映射回原 id
    uint8_t * sub_out = nullptr; std::vector<int32_t> sub_ids; int n_sub = 0;
    void load_sub_vocab() {
        static const std::string def = std::string(getenv("HOME")) + "/hon6/vocab/mix.txt.ids";
        const char * fp = getenv("HON6_MTP_VOCAB") ? getenv("HON6_MTP_VOCAB") : def.c_str();
        if (!strcmp(fp, "0") || il_mtp < 0) return;
        FILE * f = fopen(fp, "rb"); if (!f) return;
        n_sub = getenv("HON6_MTP_NV") ? atoi(getenv("HON6_MTP_NV")) : 65536;
        sub_ids.resize(n_sub);
        n_sub = (int) fread(sub_ids.data(), 4, n_sub, f); fclose(f);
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
    float * gu_buf = dalloc<float>(2 * 32 * 512 * TMAX);
    float * lo4 = dalloc<float>(HC * TMAX * LOS);
    void hc_mix(int T, const ggml_tensor * w_norm, const ggml_tensor * w_down, const ggml_tensor * w_up, bool inject) {
        const int nlo = inject ? LOS : hc_lr;
        if (hc5 && pmode) {
            POp & d = p_push(T, PO_HC_DOWN, (nlo + 7) / 8 * HC);
            d.p[0] = R; d.p[1] = w_norm->data; d.p[2] = w_down->data; d.p[3] = lo4; d.p[4] = rmsv; d.ia = nlo; d.la = rb(w_down); d.f = eps;
            POp & u = p_push(T, PO_HC_UP, NE / 8);
            u.p[0] = lo; u.p[1] = w_up->data; u.p[2] = R; u.p[3] = rmsv; u.p[4] = w_norm->data; u.p[5] = mixed; u.p[6] = mixed16; u.p[7] = lo4; u.p[8] = lo;
            u.la = rb(w_up); u.ia = nlo;
            return;
        }
        if (hc5) {
            HON6_TSW(T, (k5_hc_down<TT><<<dim3((nlo + 7) / 8, HC), 256, 0, st>>>(R, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo4, rmsv, eps)));
            HON6_TSW(T, (k3_hc_up_mix<TT><<<NE / 8, 256, 0, st>>>(lo, (const uint8_t *) w_up->data, rb(w_up), R, rmsv, (const float *) w_norm->data, mixed, mixed16, lo4, lo, nlo)));
            return;
        }
        if (T == 1) k4_hc_down<1><<<(nlo + 7) / 8, 256, 0, st>>>(R, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        else if (T == 2) k4_hc_down<2><<<(nlo + 7) / 8, 256, 0, st>>>(R, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        else {
            k3_hc_prep<<<T, 256, 0, st>>>(R, (const float *) w_norm->data, xn16, rmsv, eps);
            HON6_TSW(T, (k3_hc_down<TT><<<(nlo + 7) / 8, 256, 0, st>>>(xn16, (const uint8_t *) w_down->data, rb(w_down), nlo, lo)));
        }
        HON6_TSW(T, (k3_hc_up_mix<TT><<<NE / 8, 256, 0, st>>>(lo, (const uint8_t *) w_up->data, rb(w_up), R, rmsv, (const float *) w_norm->data, mixed, mixed16)));
    }

    void layer_linear(int T, int il) {
        const auto & L = m.layers[il];
        const int nz = ssm_d * ssm_nv, qs = conv_ch + nz;
        mv_group(T, {seg(L.wqkv_z, qs, qkvz, qs), seg(L.ssm_beta_alpha_cat, 2 * ssm_nv, ba, 2 * ssm_nv)}, mixed, mixed16, NE);
        if (pf_next >= 0) prefetch(pf_next);
        GdnT a{};
        a.qkvz = qkvz; a.qs = qs; a.ba = ba; a.bs = 2 * ssm_nv;
        a.conv_w = (const float *) L.ssm_conv1d->data;
        for (int s = 0; s <= TMAX; ++s) { a.conv_base[s] = conv[il][s]; a.s_base[s] = ssm[il][s]; }
        a.slot = d_slot;
        a.dt_bias = (const float *) L.ssm_dt->data; a.ssm_a = (const float *) L.ssm_a->data; a.norm_w = (const float *) L.ssm_norm->data;
        a.out = gdn_out; a.out16 = gdn16;
        a.n_k = ssm_nk; a.n_v = ssm_nv; a.conv_ch = conv_ch; a.T = T; a.eps = eps;
        p_flush();
        static const int gdn_nr = getenv("HON6_GDN_NR") ? atoi(getenv("HON6_GDN_NR")) : 4;
        if (gdn_nr == 8) k8_gdn<8><<<ssm_nv, 1024, 0, st>>>(a);
        else k3_gdn<<<ssm_nv, 512, 0, st>>>(a);
        mv_group(T, {seg(L.ssm_out, NE, nullptr, 0, EPI_HCPOST)}, gdn_out, gdn16, nz);
    }

    // p0：第一个 token 的位置
    void layer_attn(int T, int il) {
        const auto & L = m.layers[il];
        const int qd = n_head * head_dim, kvd = n_head_kv * head_dim, iqd = idx_heads * idx_dim;
        mv_group(T, {seg(L.wq, 2 * qd, qfull, 2 * qd), seg(L.wk, kvd, kv_k, kvd), seg(L.wv, kvd, kv_v, kvd),
                     segh(L.index_q_proj, iqd, iq, iqd), segh(L.index_k_proj, idx_dim, ikraw, idx_dim)}, mixed, mixed16, NE);
        if (pf_next >= 0) prefetch(pf_next);
        const int sgrid = std::min(512, n_ctx / kpool / 8 + 1);
        const int64_t sstr = n_ctx / kpool + 1;
        p_flush();
        if (attn7) {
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
                if (afu) { k8_attn_fused<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart, apml, n_head, n_head_kv, 1.f / sqrtf((float) head_dim),
                                 acnt, qfull, attn_o, attn16); }
                else if (as2) k8_attn_seg2<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart, apml, n_head, n_head_kv, 1.f / sqrtf((float) head_dim));
                else k8_attn_seg<<<dim3(nseg, n_head_kv, T), 256, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, apart, apml, n_head, n_head_kv, 1.f / sqrtf((float) head_dim));
                if (!afu) k8_attn_merge<<<dim3(n_head, T), 256, 0, st>>>(apart, apml, nseg, qfull, attn_o, attn16, n_head);
            } else {
            k7_topk<<<T, 256, 0, st>>>(score, sstr, d_pos, kpool, top_pool, sel);
            k7_attn<<<dim3(n_head, T), head_dim, 0, st>>>(qn, kc[il], vc[il], sel, top_pool, kpool, d_pos, qfull, attn_o, attn16, n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim));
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
        if (dsplit == 2 || dsplit == 4) {
            const int nb = NE / (8 / dsplit);
            if (dsplit == 2) { HON6_TSW(T, (k9_moe_down<TT, 2><<<nb, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr))); }
            else { HON6_TSW(T, (k9_moe_down<TT, 4><<<nb, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr))); }
            return;
        }
        HON6_TSW(T, (k3_moe_down<TT><<<dn_grid, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), d_route, h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), R, lo + hc_lr)));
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
    void ple_rows(const int32_t * toks, int T) {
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
        memcpy(pin_emb, h_emb.data(), (size_t) T * pd * 4);
        CK(hipMemcpyAsync(ple_emb, pin_emb, (size_t) T * pd * 4, hipMemcpyHostToDevice, st));
    }
    void ple_apply(int T, int il) {
        p_flush();
        const auto & L = m.layers[il];
        const int pd = hp.ple_head_dim * hp.ple_n_heads;
        const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        CK(hipMemcpyAsync(ple_hist_bak, ple_hist, (size_t) hist * HD * 4, hipMemcpyDeviceToDevice, st));
        for (int t = 0; t < T; ++t) {
            float * rt = R + (size_t) t * HD;
            mv1(st, L.ple_key, HD, ple_emb + t * pd, EpiStore{ple_key, HD});
            mv1(st, L.ple_value, NE, ple_emb + t * pd, EpiStore{ple_val, NE});
            k_rms_norm<<<hc, 256, 0, st>>>(ple_key, (const float *) L.ple_norm_key->data, ple_keyn, NE, HD, eps);
            k_rms_norm<<<hc, 256, 0, st>>>(rt, (const float *) L.ple_norm_query->data, ple_qn, NE, HD, eps);
            ple_gate_kernel<<<hc, 256, 0, st>>>(ple_keyn, ple_qn, ple_val, ple_gated, NE);
            k_rms_norm<<<hc, 256, 0, st>>>(ple_gated, (const float *) L.ple_norm_conv->data, ple_norm + (size_t) t * HD, NE, HD, eps);
            ple_conv_kernel<<<(HD + 255) / 256, 256, 0, st>>>(ple_norm + (size_t) t * HD, ple_hist, (const __half *) L.ple_conv1d->data, ple_conv, HD, hist, hp.ple_ngram_size, hp.ple_conv_kernel);
            k_add2<<<(HD + 255) / 256, 256, 0, st>>>(rt, ple_gated, ple_conv, HD);
        }
    }
    // 只接受了前 n 个：把 PLE 卷积历史退回去重放
    void ple_rollback(int n) {
        const auto & L = m.layers[ple_layer];
        const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        CK(hipMemcpyAsync(ple_hist, ple_hist_bak, (size_t) hist * HD * 4, hipMemcpyDeviceToDevice, st));
        for (int t = 0; t < n; ++t)
            ple_conv_kernel<<<(HD + 255) / 256, 256, 0, st>>>(ple_norm + (size_t) t * HD, ple_hist, (const __half *) L.ple_conv1d->data, nullptr, HD, hist, hp.ple_ngram_size, hp.ple_conv_kernel);
    }

    // ---------- HIP 图：同一个 key 的内核序列固定，录一次反复用 ----------
    std::map<int, hipGraphExec_t> graphs;
    bool use_graph = !getenv("HON6_NOGRAPH");
    template <typename F> void run(int key, F body) {
        if (!use_graph) { body(); p_flush(); return; }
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
        pin_pos[TMAX] = slot;   // 顺带传槽号
        CK(hipMemcpyAsync(d_tok, pin_tok, T * 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_pos, pin_pos, T * 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_slot, pin_pos + TMAX, 4, hipMemcpyHostToDevice, st));
    }

    // ---------- 主模型前向：toks[0..T) 放在位置 pos..pos+T-1；结果 argmax → h_arg，残差留在 res ----------
    double th_up = 0, th_launch = 0, th_wait = 0; int th_n = 0;
    void forward(const int32_t * toks, int T, int32_t * h_arg) {
        auto c0 = std::chrono::high_resolution_clock::now();
        upload(toks, T, pos);
        if (ple_layer >= 0) ple_rows(toks, T);
        auto c1 = std::chrono::high_resolution_clock::now();
        run(T, [&] {
            R = res; ev_i = 0;
            if (il_mtp < 0) prefetch(0);
            k_embed_q4K<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, res, hc);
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
            join_prefetch();
        });
        CK(hipMemcpyAsync(pin_arg, d_argmax, T * 4, hipMemcpyDeviceToHost, st));
        auto c2 = std::chrono::high_resolution_clock::now();
        CK(hipStreamSynchronize(st));
        auto c3 = std::chrono::high_resolution_clock::now();
        th_up += std::chrono::duration<double, std::milli>(c1 - c0).count();
        th_launch += std::chrono::duration<double, std::milli>(c2 - c1).count();
        th_wait += std::chrono::duration<double, std::milli>(c3 - c2).count(); ++th_n;
        for (int t = 0; t < T; ++t) h_arg[t] = pin_arg[t];
    }
    // 提交前 n 个 token（n ≤ 本次前向的 T）
    void commit(const int32_t * toks, int n, int T) {
        slot = (slot + n) % (TMAX + 1);
        if (ple_layer >= 0 && n < T) ple_rollback(n);
        hist_tok.insert(hist_tok.end(), toks, toks + n);
        pos += n;
    }

    // ---------- MTP：h[t]（残差，hc*n_embd）+ 下一个 token tok[t]，位置 p0+t；返回最后一个的贪心草稿，残差留在 res_m ----------
    int32_t mtp(const float * h, const int32_t * toks, int T, int p0) {
        const int il = il_mtp;
        const auto & L = m.layers[il];
        upload(toks, T, p0);
        const bool hm = h >= res_m && h < res_m + (size_t) TMAX * HD;
        const int key = 1000 + T * 100 + (hm ? 50 : 0) + (int) ((h - (hm ? res_m : res)) / HD);
        run(key, [&] {
            ev_i = 0; pf_next = 0;
            k_embed_q4K<<<T, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, NE, emb, 1);
            p_flush();
            k3_mtp_in<<<T, 256, 0, st>>>(emb, h, (const float *) L.nextn.enorm->data, (const float *) L.nextn.hnorm->data, eh16, eps);
            R = res_m;
            for (int t = 0; t < T; ++t)
                mv_group(4, {seg(L.nextn.eh_proj, NE, res_m + (size_t) t * HD, NE)}, nullptr, eh16 + (size_t) t * HC * 2 * NE, 2 * NE);
            hc_mix(T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
            layer_attn(T, il);
            hc_mix(T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
            layer_ffn(T, il);
            R = res_m + (size_t) (T - 1) * HD;
            hc_mix(1, L.nextn.hc_head_norm, L.nextn.hc_head_down, L.nextn.hc_head_up, false);
            R = res_m; pf_next = -1;
            p_flush();
            k3_amax_reset<<<1, 32, 0, st>>>(d_amax, 1);
            if (sub_out) mv_group(1, {Mv3Seg{sub_out, rb(m.output), n_sub, (int) m.output->type, EPI_ARGMAX, logits, n_sub, 1.f, 2}}, mixed, mixed16, NE);
            else mv_group(1, {seg(m.output, n_vocab, logits, n_vocab, EPI_ARGMAX)}, mixed, mixed16, NE);
            p_flush();
            k3_amax_read<<<1, 32, 0, st>>>(d_amax, d_argmax, 1);
            join_prefetch();
        });
        CK(hipMemcpyAsync(pin_arg, d_argmax, 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        return sub_out ? sub_ids[pin_arg[0]] : pin_arg[0];
    }
};

#define HON6_TSW_MAIN(T, EXPR) switch (T) { case 1: { constexpr int TT = 1; EXPR; } break; case 2: { constexpr int TT = 2; EXPR; } break; \
                                            case 3: { constexpr int TT = 3; EXPR; } break; default: { constexpr int TT = 4; EXPR; } break; }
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
        if (h.il_mtp >= 0 && n_draft > 0) {
            int32_t nt[TMAX];
            for (int t = 0; t < T; ++t) nt[t] = i + t + 1 < n ? toks[i + t + 1] : next;
            h.mtp(h.res, nt, T, i + 1);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "读入 %d 个 token：%.1f tok/s\n", n, n / std::chrono::duration<double>(t1 - t0).count());



    if (getenv("HON6_BENCH_STEP")) {
        int32_t in[TMAX] = {next, next, next, next}, y[TMAX];
        auto tm = [&](const char * name, auto fn) {
            fn(); fn();
            const int reps = 30;
            auto a = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < reps; ++i) fn();
            auto b = std::chrono::high_resolution_clock::now();
            printf("%-14s %.2f ms\n", name, std::chrono::duration<double, std::milli>(b - a).count() / reps);
        };
        for (int T = 1; T <= 4; ++T) { char nm[32]; snprintf(nm, 32, "主前向 T=%d", T); tm(nm, [&] { h.forward(in, T, y); }); }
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
    int steps = 0, acc_total = 0;
    double tf = 0, tm_ = 0;
    out.push_back(next);
    auto g0 = std::chrono::high_resolution_clock::now();
    while ((int) out.size() < n_gen) {
        int32_t in[TMAX]; in[0] = next;
        for (int k = 0; k < nd; ++k) in[1 + k] = draft[k];
        const int T = 1 + nd;
        const int p0 = h.pos;
        int32_t y[TMAX];
        auto q0 = std::chrono::high_resolution_clock::now();
        h.forward(in, T, y);
        auto q1 = std::chrono::high_resolution_clock::now();
        tf += std::chrono::duration<double, std::milli>(q1 - q0).count();
        int a = 0;
        while (a < nd && draft[a] == y[a]) ++a;
        h.commit(in, a + 1, T);
        for (int k = 0; k <= a; ++k) out.push_back(y[k]);
        acc_total += a; ++steps;
        next = y[a];
        if (h.il_mtp >= 0 && n_draft > 0) {
            int32_t nt[TMAX];
            for (int k = 0; k <= a; ++k) nt[k] = y[k];
            auto q2 = std::chrono::high_resolution_clock::now();
            draft[0] = h.mtp(h.res, nt, a + 1, p0 + 1);
            tm_ += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - q2).count();
            nd = 1;
            for (int k = 1; k < n_draft; ++k) {
                const float * hl = h.res_m + (size_t) (k == 1 ? a : 0) * HD;   // 上一次 MTP 最后一个 token 的残差
                draft[k] = h.mtp(hl, &draft[k - 1], 1, p0 + a + 1 + k); ++nd;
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
    printf("hon6t 生成 %.1f tok/s（%d 步，平均每步接受草稿 %.2f 个，草稿数 %d）\n", out.size() / sec, steps, steps ? (double) acc_total / steps : 0.0, n_draft);
    llama_model_free(model);
    return 0;
}
