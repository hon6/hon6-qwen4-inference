// hon6：千问4（qwen4exp）专用推理引擎 —— 生成路径 v0
// 模型加载、分词复用 llama.cpp（权重直接用它放进显存的那份），前向计算全部是 hon6 自己的内核。
// 本程序同时是对照测试：同一段提示词，llama.cpp 跑一遍、hon6 逐 token 跑一遍，逐层比较残差与最终 logits。
#include "hon6-kernels.cuh"
#include "hon6-fused2.cuh"
#include <initializer_list>

#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <chrono>
#include <algorithm>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP 错误 %s @%s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using namespace hon6;

static int64_t rb(const ggml_tensor * t) { return ggml_row_size(t->type, t->ne[0]); }

// 实验：模拟 llama.cpp 的 q8_1 激活量化（每 32 个一组，按最大绝对值缩放到 int8）
__global__ void k_fake_q8(const float * x, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = fabsf(x[i]);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    const float d = a / 127.f;
    y[i] = d > 0.f ? rintf(x[i] / d) * d : 0.f;
}
static float * g_q8buf = nullptr;

// 按权重类型分派矩阵×向量
template <int T, typename Epi, typename RowMap = RowIdentity>
static void mv(hipStream_t st, const ggml_tensor * w, int nrows, const float * x, Epi epi, RowMap rm = RowIdentity(), int64_t xs = 0) {
    const int ncols = w->ne[0];
    if (xs == 0) xs = ncols;
    static const bool fake = getenv("HON6_Q8X") != nullptr;
    if (fake && w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) {
        if (!g_q8buf) CK(hipMalloc(&g_q8buf, 16384 * 4));
        k_fake_q8<<<(ncols + 255) / 256, 256, 0, st>>>(x, g_q8buf, ncols);
        x = g_q8buf;
    }
    switch (w->type) {
        case GGML_TYPE_Q4_K: matvec_launch<W_Q4_K, T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        case GGML_TYPE_Q5_K: matvec_launch<W_Q5_K, T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        case GGML_TYPE_Q6_K: matvec_launch<W_Q6_K, T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        case GGML_TYPE_Q8_0: matvec_launch<W_Q8_0, T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        case GGML_TYPE_BF16: matvec_launch<W_BF16, T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        case GGML_TYPE_F32:  matvec_launch<W_F32,  T>(st, w->data, rb(w), nrows, ncols, x, xs, epi, rm); break;
        default: fprintf(stderr, "hon6：不支持的权重类型 %s（%s）\n", ggml_type_name(w->type), w->name); exit(1);
    }
}

// 清零走默认流且是异步的，计算流是非阻塞流、不会等它：必须同步，否则清零可能晚于第一次前向，冲掉刚写的状态（12-07 查出的随机错误）
template <typename T> static T * dalloc(size_t n) { void * p; CK(hipMalloc(&p, n * sizeof(T))); CK(hipMemset(p, 0, n * sizeof(T))); CK(hipDeviceSynchronize()); return (T *) p; }

struct Hon6 {
    const llama_model & m;
    const llama_hparams & hp;
    hipStream_t st;
    int n_embd, hc, hc_lr, n_layer, n_ctx;
    int n_head, n_head_kv, head_dim, n_rot;
    int idx_heads, idx_dim, kpool, top_pool;
    int ssm_nk, ssm_nv, ssm_d, conv_ch;
    float eps, rope_base;
    int ple_layer = -1;

    // 状态
    int32_t * d_tok, * d_pos;
    float * res, * xn, * lo, * slo, * gate, * mixed, * out;
    float * qkvz, * ba, * gdn_out;
    std::vector<float *> ssm_state, conv_state;          // 按层（线性注意力层）
    float * qfull, * kv_k, * kv_v, * qn, * kn, * iq, * iqn, * ikraw, * score, * attn_o;
    int32_t * sel;
    std::vector<__half *> kc, vc;
    std::vector<float *> idx_raw, idx_pool;
    float * moe_logit, * moe_w, * g8, * u8, * h8, * sg, * gs, * us, * hs, * ffn;
    int32_t * moe_ids;
    float * logits; int32_t * d_argmax;
    // PLE
    float * ple_emb, * ple_key, * ple_val, * ple_keyn, * ple_qn, * ple_gated, * ple_norm, * ple_hist, * ple_conv;
    std::vector<int32_t> hist_tok;
    std::vector<float> h_emb;
    int pos = 0;
    float * rmsv;
    int fuse = getenv("HON6_FUSE") ? atoi(getenv("HON6_FUSE")) : 2;
    unsigned long long * d_amax;
    _Float16 * mixed16, * gdn16, * attn16, * h16;
    // 调试：dbg_on 时把中间结果按名字存下来（名字与 llama.cpp 回调一致）
    bool dbg_on = false;
    std::map<std::string, std::vector<float>> dbg_t;
    void dbg(const char * name, int il, const float * p, size_t n) {
        if (!dbg_on) return;
        char nm[64]; if (il >= 0) snprintf(nm, sizeof nm, "%s-%d", name, il); else snprintf(nm, sizeof nm, "%s", name);
        auto & v = dbg_t[nm]; v.resize(n);
        CK(hipMemcpyAsync(v.data(), p, n * 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
    }

    explicit Hon6(const llama_model & model, int ctx) : m(model), hp(model.hparams), n_ctx(ctx) {
        CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        n_embd = hp.n_embd; hc = hp.dsv4_hc_mult; hc_lr = hp.hc_low_rank; n_layer = hp.n_layer();
        n_head = hp.n_head(); n_head_kv = hp.n_head_kv(); head_dim = hp.n_embd_head_k(); n_rot = hp.n_rot();
        idx_heads = hp.indexer_n_head; idx_dim = hp.indexer_head_size; kpool = hp.indexer_kpool; top_pool = hp.indexer_top_k / std::max(1u, hp.indexer_kpool);
        ssm_nk = hp.ssm_n_group; ssm_nv = hp.ssm_dt_rank; ssm_d = hp.ssm_d_state;
        conv_ch = ssm_d * ssm_nk * 2 + ssm_d * ssm_nv;
        eps = hp.f_norm_rms_eps; rope_base = hp.rope_freq_base_train;
        for (int il = 0; il < n_layer; ++il) if (hp.is_ple(il)) ple_layer = il;
        fprintf(stderr, "hon6：%d 层，n_embd %d，hc %d，头 %d/%d×%d，n_rot %d，索引器 %d×%d 池 %d 选 %d，DeltaNet %d/%d×%d，PLE 层 %d，rope %.0f\n",
                n_layer, n_embd, hc, n_head, n_head_kv, head_dim, n_rot, idx_heads, idx_dim, kpool, top_pool, ssm_nk, ssm_nv, ssm_d, ple_layer, rope_base);

        d_tok = dalloc<int32_t>(4); d_pos = dalloc<int32_t>(4);
        const int hd = hc * n_embd;
        res = dalloc<float>(hd); xn = dalloc<float>(hd); lo = dalloc<float>(hc_lr + hc); slo = dalloc<float>(hc_lr);
        gate = dalloc<float>(hd); mixed = dalloc<float>(n_embd); out = dalloc<float>(n_embd);
        qkvz = dalloc<float>(conv_ch + ssm_d * ssm_nv); ba = dalloc<float>(2 * ssm_nv); gdn_out = dalloc<float>(ssm_d * ssm_nv);
        qfull = dalloc<float>(2 * n_head * head_dim); kv_k = dalloc<float>(n_head_kv * head_dim); kv_v = dalloc<float>(n_head_kv * head_dim);
        qn = dalloc<float>(n_head * head_dim); kn = dalloc<float>(n_head_kv * head_dim);
        iq = dalloc<float>(idx_heads * idx_dim); iqn = dalloc<float>(idx_heads * idx_dim); ikraw = dalloc<float>(idx_dim);
        score = dalloc<float>(n_ctx / std::max(1, kpool) + 1); sel = dalloc<int32_t>(top_pool); attn_o = dalloc<float>(n_head * head_dim);
        ssm_state.assign(n_layer, nullptr); conv_state.assign(n_layer, nullptr);
        kc.assign(n_layer, nullptr); vc.assign(n_layer, nullptr); idx_raw.assign(n_layer, nullptr); idx_pool.assign(n_layer, nullptr);
        for (int il = 0; il < n_layer; ++il) {
            if (hp.is_recr(il)) {
                ssm_state[il] = dalloc<float>((size_t) ssm_nv * ssm_d * ssm_d);
                conv_state[il] = dalloc<float>((size_t) 3 * conv_ch);
            } else {
                kc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                vc[il] = dalloc<__half>((size_t) n_ctx * n_head_kv * head_dim);
                idx_raw[il] = dalloc<float>((size_t) n_ctx * idx_dim);
                idx_pool[il] = dalloc<float>((size_t) (n_ctx / kpool + 1) * idx_dim);
            }
        }
        const int n_ff = hp.n_ff_exp(), n_used = hp.n_expert_used();
        moe_logit = dalloc<float>(hp.n_expert); moe_w = dalloc<float>(n_used); moe_ids = dalloc<int32_t>(n_used);
        g8 = dalloc<float>(n_used * n_ff); u8 = dalloc<float>(n_used * n_ff); h8 = dalloc<float>(n_used * n_ff);
        sg = dalloc<float>(1); gs = dalloc<float>(hp.n_ff_shexp); us = dalloc<float>(hp.n_ff_shexp); hs = dalloc<float>(hp.n_ff_shexp);
        ffn = dalloc<float>(n_embd); rmsv = dalloc<float>(8); d_amax = dalloc<unsigned long long>(1);
        mixed16 = dalloc<_Float16>(n_embd); gdn16 = dalloc<_Float16>(ssm_d * ssm_nv); attn16 = dalloc<_Float16>(n_head * head_dim); h16 = dalloc<_Float16>(9 * 512);
        check_fuse_types(); fprintf(stderr, "hon6：%s\n", fuse == 2 ? "融合版 v2" : fuse == 1 ? "融合版 v1" : "v0");
        logits = dalloc<float>(m.output->ne[1]); d_argmax = dalloc<int32_t>(1);
        if (ple_layer >= 0) {
            const int pd = hp.ple_head_dim * hp.ple_n_heads;
            ple_emb = dalloc<float>(pd); ple_key = dalloc<float>(hd); ple_val = dalloc<float>(n_embd);
            ple_keyn = dalloc<float>(hd); ple_qn = dalloc<float>(hd); ple_gated = dalloc<float>(hd); ple_norm = dalloc<float>(hd);
            const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
            ple_hist = dalloc<float>((size_t) hist * hd); ple_conv = dalloc<float>(hd);
            h_emb.resize(pd);
        }
    }

    // ---------- PLE：主机算 n-gram 哈希、取表行、反量化后上传 ----------
    void ple_rows(int32_t token) {
        const int n_gram = hp.ple_ngram_size, per = hp.ple_heads_per_ngram;
        const int64_t eos = hp.ple_eos_token_id;
        int64_t ctx[8]; ctx[0] = token;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const int idx = (int) hist_tok.size() - s;
            const int64_t t = cut || idx < 0 ? -1 : hist_tok[idx];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        const ggml_tensor * tab = m.per_layer_tok_embd;
        const int64_t rbt = rb(tab);
        const auto * tr = ggml_get_type_traits(tab->type);
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed_h = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int j = 1; j < n; ++j) mixed_h ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            for (int g = 0; g < per; ++g) {
                const int h = (n - 2) * per + g;
                const int64_t row = (int64_t) (mixed_h % hp.ple_head_vocab_sizes[h] + hp.ple_head_offsets[h]);
                tr->to_float((const uint8_t *) tab->data + row * rbt, h_emb.data() + (size_t) h * hp.ple_head_dim, hp.ple_head_dim);
            }
        }
        if (m.per_layer_tok_embd_s) for (auto & v : h_emb) v *= m.per_layer_tok_embd_scale;
        CK(hipMemcpyAsync(ple_emb, h_emb.data(), h_emb.size() * 4, hipMemcpyHostToDevice, st));
    }

    void ple_apply(int il) {
        const auto & L = m.layers[il];
        const int hd = hc * n_embd;
        mv<1>(st, L.ple_key, hd, ple_emb, EpiStore{ple_key, hd});
        mv<1>(st, L.ple_value, n_embd, ple_emb, EpiStore{ple_val, n_embd});
        k_rms_norm<<<hc, 256, 0, st>>>(ple_key, (const float *) L.ple_norm_key->data, ple_keyn, n_embd, hd, eps);
        k_rms_norm<<<hc, 256, 0, st>>>(res, (const float *) L.ple_norm_query->data, ple_qn, n_embd, hd, eps);
        ple_gate_kernel<<<hc, 256, 0, st>>>(ple_keyn, ple_qn, ple_val, ple_gated, n_embd);
        k_rms_norm<<<hc, 256, 0, st>>>(ple_gated, (const float *) L.ple_norm_conv->data, ple_norm, n_embd, hd, eps);
        const int hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        ple_conv_kernel<<<(hd + 255) / 256, 256, 0, st>>>(ple_norm, ple_hist, (const __half *) L.ple_conv1d->data, ple_conv, hd, hist, hp.ple_ngram_size, hp.ple_conv_kernel);
        dbg("ple_embd", -1, ple_emb, hp.ple_head_dim * hp.ple_n_heads);
        dbg("ple_gated_value", il, ple_gated, hd);
        dbg("ple_conv_out", il, ple_conv, hd);
        k_add2<<<(hd + 255) / 256, 256, 0, st>>>(res, ple_gated, ple_conv, hd);
    }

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
    // 深度可分离因果卷积（膨胀 = n-gram 长度），hist 按时间顺序存最近 hist 步，最后左移
    static __global__ void ple_conv_kernel(const float * x, float * hist, const __half * w, float * out, int ch, int nh, int dil, int kern) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= ch) return;
        float y = __half2float(w[c * kern + kern - 1]) * x[c];
        for (int k = 0; k < kern - 1; ++k) y += __half2float(w[c * kern + k]) * hist[(int64_t) (k * dil) * ch + c];
        out[c] = siluf(y);
        for (int k = 0; k < nh - 1; ++k) hist[(int64_t) k * ch + c] = hist[(int64_t) (k + 1) * ch + c];
        hist[(int64_t) (nh - 1) * ch + c] = x[c];
    }

    // 超连接混合：res → mixed（以及 inject 原始值放在 lo[hc_lr..]）
    void hc_mix(const ggml_tensor * w_norm, const ggml_tensor * w_down, const ggml_tensor * w_up, bool inject) {
        const int hd = hc * n_embd;
        k_rms_norm<<<hc, 256, 0, st>>>(res, (const float *) w_norm->data, xn, n_embd, hd, eps);
        const int nlo = inject ? hc_lr + hc : hc_lr;
        mv<1>(st, w_down, nlo, xn, EpiScale{lo, nlo, 1.f / hc});
        k_silu<<<(hc_lr + 255) / 256, 256, 0, st>>>(lo, slo, hc_lr);
        mv<1>(st, w_up, hd, slo, EpiStore{gate, hd});
        k_hc_mix<<<dim3((n_embd + 255) / 256, 1), 256, 0, st>>>(xn, gate, mixed, n_embd, hc);
        dbg("hc_norm", cur_il, xn, hd);
        dbg("hc_gate", cur_il, gate, hd);
        dbg("hc_mixed", cur_il, mixed, n_embd);
    }
    int cur_il = -1;
    void hc_post(const float * o) {
        k_hc_post<<<dim3((n_embd + 255) / 256, 1), 256, 0, st>>>(res, o, lo + hc_lr, 0, n_embd, hc);
    }

    void layer_linear(int il) {
        const auto & L = m.layers[il];
        const int nz = ssm_d * ssm_nv;
        mv<1>(st, L.wqkv_z, conv_ch + nz, mixed, EpiStore{qkvz, conv_ch + nz});
        mv<1>(st, L.ssm_beta_alpha_cat, 2 * ssm_nv, mixed, EpiStore{ba, 2 * ssm_nv});
        GdnArgs a;
        a.qkv = qkvz; a.z = qkvz + conv_ch; a.ba = ba;
        a.conv_w = (const float *) L.ssm_conv1d->data; a.conv_st = conv_state[il];
        a.dt_bias = (const float *) L.ssm_dt->data; a.ssm_a = (const float *) L.ssm_a->data; a.norm_w = (const float *) L.ssm_norm->data;
        a.state = ssm_state[il]; a.out = gdn_out; a.n_k = ssm_nk; a.n_v = ssm_nv; a.conv_ch = conv_ch; a.eps = eps;
        k_gdn_step<<<ssm_nv, 128, 0, st>>>(a);
        k_conv_shift<<<(conv_ch + 255) / 256, 256, 0, st>>>(conv_state[il], qkvz, conv_ch);
        dbg("final_output", il, gdn_out, nz);
        mv<1>(st, L.ssm_out, n_embd, gdn_out, EpiStore{out, n_embd});
        dbg("linear_attn_out", il, out, n_embd);
    }

    void layer_attn(int il) {
        const auto & L = m.layers[il];
        const int qd = n_head * head_dim, kvd = n_head_kv * head_dim;
        mv<1>(st, L.wq, 2 * qd, mixed, EpiStore{qfull, 2 * qd});
        mv<1>(st, L.wk, kvd, mixed, EpiStore{kv_k, kvd});
        mv<1>(st, L.wv, kvd, mixed, EpiStore{kv_v, kvd});
        k_norm_rope<<<n_head, 256, 0, st>>>(qfull, 2 * head_dim, (const float *) L.attn_q_norm->data, qn, head_dim, n_rot, d_pos, rope_base, eps);
        k_norm_rope<<<n_head_kv, 256, 0, st>>>(kv_k, head_dim, (const float *) L.attn_k_norm->data, kn, head_dim, n_rot, d_pos, rope_base, eps);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kn, kc[il], d_pos, kvd);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kv_v, vc[il], d_pos, kvd);
        // 索引器
        mv<1>(st, L.index_q_proj, idx_heads * idx_dim, mixed, EpiStore{iq, idx_heads * idx_dim});
        mv<1>(st, L.index_k_proj, idx_dim, mixed, EpiStore{ikraw, idx_dim});
        k_norm_rope<<<idx_heads, 128, 0, st>>>(iq, idx_dim, (const float *) L.index_q_norm->data, iqn, idx_dim, n_rot, d_pos, rope_base, eps);
        k_idx_store<<<1, 128, 0, st>>>(ikraw, idx_raw[il], idx_pool[il], (const float *) L.index_k_norm->data, d_pos, idx_dim, kpool, n_rot, rope_base, eps);
        const int n_pool = (pos + 1) / kpool;   // 已凑满的池
        if (n_pool > 0) k_idx_score<<<(n_pool + 7) / 8, 256, 0, st>>>(iqn, idx_pool[il], score, n_pool, idx_heads, idx_dim, 1.f / sqrtf((float) idx_dim));
        k_topk_pools<<<1, 256, 0, st>>>(score, n_pool, top_pool, sel);
        const int n_sel_pool = std::min(n_pool, top_pool);
        k_attn_decode<<<n_head, head_dim, 0, st>>>(qn, kc[il], vc[il], sel, n_sel_pool, kpool, d_pos, qfull + head_dim, 2 * head_dim, attn_o,
                                                   n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim));
        mv<1>(st, L.wo, n_embd, attn_o, EpiStore{out, n_embd});
    }

    void layer_ffn(int il) {
        const auto & L = m.layers[il];
        const int n_ff = hp.n_ff_exp(), n_used = hp.n_expert_used(), n_exp = hp.n_expert;
        mv<1>(st, L.ffn_gate_inp, n_exp, mixed, EpiStore{moe_logit, n_exp});
        k_moe_route<<<1, 256, 0, st>>>(moe_logit, n_exp, n_used, moe_ids, moe_w);
        mv<1>(st, L.ffn_gate_exps, n_used * n_ff, mixed, EpiStore{g8, n_used * n_ff}, RowExpert{moe_ids, n_ff});
        mv<1>(st, L.ffn_up_exps, n_used * n_ff, mixed, EpiStore{u8, n_used * n_ff}, RowExpert{moe_ids, n_ff});
        k_swiglu<<<(n_used * n_ff + 255) / 256, 256, 0, st>>>(g8, u8, h8, n_used * n_ff);
        CK(hipMemsetAsync(ffn, 0, n_embd * 4, st));
        for (int e = 0; e < n_used; ++e)
            mv<1>(st, L.ffn_down_exps, n_embd, h8 + e * n_ff, EpiAccW{ffn, moe_w, e, nullptr}, RowOffset{moe_ids, e, n_embd});
        // 共享专家
        const int nsh = hp.n_ff_shexp;
        mv<1>(st, L.ffn_gate_inp_shexp, 1, mixed, EpiStore{sg, 1});
        mv<1>(st, L.ffn_gate_shexp, nsh, mixed, EpiStore{gs, nsh});
        mv<1>(st, L.ffn_up_shexp, nsh, mixed, EpiStore{us, nsh});
        k_swiglu<<<(nsh + 255) / 256, 256, 0, st>>>(gs, us, hs, nsh);
        mv<1>(st, L.ffn_down_shexp, n_embd, hs, EpiAccW{ffn, nullptr, 0, sg});
        dbg("ffn_out", il, ffn, n_embd);
    }

    // ================= 融合版 v2（mv2 点积库）=================
    Mv2Seg seg2(const ggml_tensor * w, int nrows, float * y, int epi = EPI_STORE, float scale = 1.f) {
        static const int big = getenv("HON6_RPW") ? atoi(getenv("HON6_RPW")) : 4;
        const int rpw = nrows >= 8192 ? big : 1;
        return Mv2Seg{(const uint8_t *) w->data, rb(w), nrows, (int) w->type, epi, y, scale, rpw};
    }
    void mv_group2(std::initializer_list<Mv2Seg> segs, const float * x, const _Float16 * x16, int K) {
        Mv2Group g{}; int blk = 0;
        for (const auto & s : segs) { g.s[g.n] = s; g.blk_start[g.n] = blk; blk += (s.nrows + 8 * s.rpw - 1) / (8 * s.rpw); ++g.n; }
        g.blk_start[g.n] = blk; g.res = res; g.inj = lo + hc_lr; g.amax = d_amax;
        k2_mv_group<<<blk, 256, 0, st>>>(g, x, (const uint4 *) x16, K);
    }
    void hc_mix_2(const ggml_tensor * w_norm, const ggml_tensor * w_down, const ggml_tensor * w_up, bool inject) {
        const int nlo = inject ? hc_lr + hc : hc_lr;
        k2_hc_down<12><<<(nlo + 7) / 8, 256, 0, st>>>(res, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        k2_hc_up_mix<12><<<n_embd / 8, 256, 0, st>>>(lo, (const uint8_t *) w_up->data, rb(w_up), res, rmsv, (const float *) w_norm->data, mixed, mixed16);
        dbg("hc_mixed", cur_il, mixed, n_embd);
    }
    void layer_linear_2(int il) {
        const auto & L = m.layers[il];
        const int nz = ssm_d * ssm_nv;
        mv_group2({seg2(L.wqkv_z, conv_ch + nz, qkvz), seg2(L.ssm_beta_alpha_cat, 2 * ssm_nv, ba)}, mixed, mixed16, n_embd);
        GdnArgs a;
        a.qkv = qkvz; a.z = qkvz + conv_ch; a.ba = ba;
        a.conv_w = (const float *) L.ssm_conv1d->data; a.conv_st = conv_state[il];
        a.dt_bias = (const float *) L.ssm_dt->data; a.ssm_a = (const float *) L.ssm_a->data; a.norm_w = (const float *) L.ssm_norm->data;
        a.state = ssm_state[il]; a.out = gdn_out; a.n_k = ssm_nk; a.n_v = ssm_nv; a.conv_ch = conv_ch; a.eps = eps; a.out16 = gdn16;
        k_gdn_step<<<ssm_nv, 128, 0, st>>>(a);
        k_conv_shift<<<(conv_ch + 255) / 256, 256, 0, st>>>(conv_state[il], qkvz, conv_ch);
        mv_group2({seg2(L.ssm_out, n_embd, nullptr, EPI_HCPOST)}, gdn_out, gdn16, nz);
    }
    void layer_attn_2(int il) {
        const auto & L = m.layers[il];
        const int qd = n_head * head_dim, kvd = n_head_kv * head_dim;
        mv_group2({seg2(L.wq, 2 * qd, qfull), seg2(L.wk, kvd, kv_k), seg2(L.wv, kvd, kv_v),
                   seg2(L.index_q_proj, idx_heads * idx_dim, iq), seg2(L.index_k_proj, idx_dim, ikraw)}, mixed, mixed16, n_embd);
        k_norm_rope<<<n_head, 256, 0, st>>>(qfull, 2 * head_dim, (const float *) L.attn_q_norm->data, qn, head_dim, n_rot, d_pos, rope_base, eps);
        k_norm_rope<<<n_head_kv, 256, 0, st>>>(kv_k, head_dim, (const float *) L.attn_k_norm->data, kn, head_dim, n_rot, d_pos, rope_base, eps);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kn, kc[il], d_pos, kvd);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kv_v, vc[il], d_pos, kvd);
        k_norm_rope<<<idx_heads, 128, 0, st>>>(iq, idx_dim, (const float *) L.index_q_norm->data, iqn, idx_dim, n_rot, d_pos, rope_base, eps);
        k_idx_store<<<1, 128, 0, st>>>(ikraw, idx_raw[il], idx_pool[il], (const float *) L.index_k_norm->data, d_pos, idx_dim, kpool, n_rot, rope_base, eps);
        const int n_pool = (pos + 1) / kpool;
        if (n_pool > 0) k_idx_score<<<(n_pool + 7) / 8, 256, 0, st>>>(iqn, idx_pool[il], score, n_pool, idx_heads, idx_dim, 1.f / sqrtf((float) idx_dim));
        k_topk_pools<<<1, 256, 0, st>>>(score, n_pool, top_pool, sel);
        const int n_sel_pool = std::min(n_pool, top_pool);
        k_attn_decode<<<n_head, head_dim, 0, st>>>(qn, kc[il], vc[il], sel, n_sel_pool, kpool, d_pos, qfull + head_dim, 2 * head_dim, attn_o,
                                                   n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim), attn16);
        mv_group2({seg2(L.wo, n_embd, nullptr, EPI_HCPOST)}, attn_o, attn16, qd);
    }
    void layer_ffn_2(int il) {
        const auto & L = m.layers[il];
        const int n_ff = hp.n_ff_exp(), n_exp = hp.n_expert, nsh = hp.n_ff_shexp;
        mv_group2({seg2(L.ffn_gate_inp, n_exp, moe_logit), seg2(L.ffn_gate_inp_shexp, 1, sg), seg2(L.ffn_gate_shexp, nsh, gs), seg2(L.ffn_up_shexp, nsh, us)}, mixed, mixed16, n_embd);
        k2_moe_gu<13><<<128, 256, 0, st>>>(moe_logit, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                rb(L.ffn_gate_exps), n_ff, (const uint4 *) mixed16, h16, gs, us, sg, moe_ids, moe_w);
        k2_moe_down<14, 12><<<n_embd / 8, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), moe_ids, (const uint4 *) h16, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), res, lo + hc_lr);
    }

    // ================= 融合版（v1）=================
    MvSeg seg(const ggml_tensor * w, int nrows, float * y, float scale = 1.f) {
        return MvSeg{(const uint8_t *) w->data, rb(w), nrows, (int) w->type, y, scale};
    }
    void mv_group(std::initializer_list<MvSeg> segs, const float * x) {
        MvGroup g{}; int blk = 0;
        for (const auto & s : segs) { g.s[g.n] = s; g.blk_start[g.n] = blk; blk += (s.nrows + 31) / 32; ++g.n; }
        g.blk_start[g.n] = blk;
        k_mv_group<<<blk, 256, 0, st>>>(g, x, n_embd / 256);
    }
    void hc_mix_f(const ggml_tensor * w_norm, const ggml_tensor * w_down, const ggml_tensor * w_up, bool inject) {
        const int nlo = inject ? hc_lr + hc : hc_lr;
        k_hc_down<<<(nlo + 3) / 4, 256, 0, st>>>(res, (const float *) w_norm->data, (const uint8_t *) w_down->data, rb(w_down), nlo, lo, rmsv, eps);
        k_hc_up_mix<<<n_embd / 16, 256, 0, st>>>(lo, (const uint8_t *) w_up->data, rb(w_up), res, rmsv, (const float *) w_norm->data, mixed);
        dbg("hc_mixed", cur_il, mixed, n_embd);
    }
    void layer_linear_f(int il) {
        const auto & L = m.layers[il];
        const int nz = ssm_d * ssm_nv;
        mv_group({seg(L.wqkv_z, conv_ch + nz, qkvz), seg(L.ssm_beta_alpha_cat, 2 * ssm_nv, ba)}, mixed);
        GdnArgs a;
        a.qkv = qkvz; a.z = qkvz + conv_ch; a.ba = ba;
        a.conv_w = (const float *) L.ssm_conv1d->data; a.conv_st = conv_state[il];
        a.dt_bias = (const float *) L.ssm_dt->data; a.ssm_a = (const float *) L.ssm_a->data; a.norm_w = (const float *) L.ssm_norm->data;
        a.state = ssm_state[il]; a.out = gdn_out; a.n_k = ssm_nk; a.n_v = ssm_nv; a.conv_ch = conv_ch; a.eps = eps;
        k_gdn_step<<<ssm_nv, 128, 0, st>>>(a);
        k_conv_shift<<<(conv_ch + 255) / 256, 256, 0, st>>>(conv_state[il], qkvz, conv_ch);
        mv<1>(st, L.ssm_out, n_embd, gdn_out, EpiHcPost{res, lo + hc_lr});
    }
    void layer_attn_f(int il) {
        const auto & L = m.layers[il];
        const int qd = n_head * head_dim, kvd = n_head_kv * head_dim;
        mv_group({seg(L.wq, 2 * qd, qfull), seg(L.wk, kvd, kv_k), seg(L.wv, kvd, kv_v),
                  seg(L.index_q_proj, idx_heads * idx_dim, iq), seg(L.index_k_proj, idx_dim, ikraw)}, mixed);
        k_norm_rope<<<n_head, 256, 0, st>>>(qfull, 2 * head_dim, (const float *) L.attn_q_norm->data, qn, head_dim, n_rot, d_pos, rope_base, eps);
        k_norm_rope<<<n_head_kv, 256, 0, st>>>(kv_k, head_dim, (const float *) L.attn_k_norm->data, kn, head_dim, n_rot, d_pos, rope_base, eps);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kn, kc[il], d_pos, kvd);
        k_store_f16<<<(kvd + 255) / 256, 256, 0, st>>>(kv_v, vc[il], d_pos, kvd);
        k_norm_rope<<<idx_heads, 128, 0, st>>>(iq, idx_dim, (const float *) L.index_q_norm->data, iqn, idx_dim, n_rot, d_pos, rope_base, eps);
        k_idx_store<<<1, 128, 0, st>>>(ikraw, idx_raw[il], idx_pool[il], (const float *) L.index_k_norm->data, d_pos, idx_dim, kpool, n_rot, rope_base, eps);
        const int n_pool = (pos + 1) / kpool;
        if (n_pool > 0) k_idx_score<<<(n_pool + 7) / 8, 256, 0, st>>>(iqn, idx_pool[il], score, n_pool, idx_heads, idx_dim, 1.f / sqrtf((float) idx_dim));
        k_topk_pools<<<1, 256, 0, st>>>(score, n_pool, top_pool, sel);
        const int n_sel_pool = std::min(n_pool, top_pool);
        k_attn_decode<<<n_head, head_dim, 0, st>>>(qn, kc[il], vc[il], sel, n_sel_pool, kpool, d_pos, qfull + head_dim, 2 * head_dim, attn_o,
                                                   n_head, n_head_kv, head_dim, 1.f / sqrtf((float) head_dim));
        mv<1>(st, L.wo, n_embd, attn_o, EpiHcPost{res, lo + hc_lr});
    }
    void layer_ffn_f(int il) {
        const auto & L = m.layers[il];
        const int n_ff = hp.n_ff_exp(), n_used = hp.n_expert_used(), n_exp = hp.n_expert, nsh = hp.n_ff_shexp;
        mv_group({seg(L.ffn_gate_inp, n_exp, moe_logit), seg(L.ffn_gate_inp_shexp, 1, sg), seg(L.ffn_gate_shexp, nsh, gs), seg(L.ffn_up_shexp, nsh, us)}, mixed);
        k_moe_gu<W_Q5_K><<<n_used * n_ff / 16, 256, 0, st>>>(moe_logit, (const uint8_t *) L.ffn_gate_exps->data, (const uint8_t *) L.ffn_up_exps->data,
                rb(L.ffn_gate_exps), n_ff, mixed, n_embd / 256, h8, moe_ids, moe_w);
        k_moe_down<W_Q6_K, W_Q4_K><<<n_embd / 32, 256, 0, st>>>((const uint8_t *) L.ffn_down_exps->data, rb(L.ffn_down_exps), moe_ids, h8, n_ff,
                (const uint8_t *) L.ffn_down_shexp->data, rb(L.ffn_down_shexp), gs, us, sg, res, lo + hc_lr);
    }
    void check_fuse_types() {
        auto need = [&](const ggml_tensor * t, ggml_type ty) {
            if (t->type != ty) { fprintf(stderr, "hon6：%s 类型 %s，融合版要求 %s，退回 v0\n", t->name, ggml_type_name(t->type), ggml_type_name(ty)); fuse = 0; }
        };
        for (int il = 0; il < n_layer && fuse; ++il) {
            const auto & L = m.layers[il];
            need(L.hc_attn_down_inject, GGML_TYPE_Q4_K); need(L.hc_attn_up, GGML_TYPE_Q4_K);
            need(L.hc_ffn_down_inject, GGML_TYPE_Q4_K); need(L.hc_ffn_up, GGML_TYPE_Q4_K);
            need(L.ffn_gate_exps, GGML_TYPE_Q5_K); need(L.ffn_up_exps, GGML_TYPE_Q5_K);
            need(L.ffn_down_exps, GGML_TYPE_Q6_K); need(L.ffn_down_shexp, GGML_TYPE_Q4_K);
        }
        if (fuse) { need(m.hc_head_down, GGML_TYPE_Q4_K); need(m.hc_head_up, GGML_TYPE_Q4_K); }
        if (hp.n_ff_shexp != hp.n_ff_exp() || hp.n_ff_exp() != 512 || n_embd != NE || hc != HC) { fprintf(stderr, "hon6：维度不符，退回 v0\n"); fuse = 0; }
    }

    // 处理一个 token；dump 非空时把每层结束后的残差拷出来（[n_layer][hc*n_embd]）
    int32_t step(int32_t token, std::vector<float> * dump = nullptr) {
        CK(hipMemcpyAsync(d_tok, &token, 4, hipMemcpyHostToDevice, st));
        CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, st));
        k_embed_q4K<<<1, 256, 0, st>>>((const uint8_t *) m.tok_embd->data, rb(m.tok_embd), d_tok, n_embd, res, hc);
        if (ple_layer >= 0) ple_rows(token);
        const int hd = hc * n_embd;
        if (dump) dump->assign((size_t) n_layer * hd, 0.f);
        dbg_on = dump != nullptr;
        for (int il = 0; il < n_layer; ++il) {
            const auto & L = m.layers[il];
            cur_il = il;
            if (il == ple_layer) ple_apply(il);
            if (fuse == 2) {
                hc_mix_2(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
                if (hp.is_recr(il)) layer_linear_2(il); else layer_attn_2(il);
                hc_mix_2(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
                layer_ffn_2(il);
                if (dump) CK(hipMemcpyAsync(dump->data() + (size_t) il * hd, res, hd * 4, hipMemcpyDeviceToHost, st));
                continue;
            }
            if (fuse) {
                hc_mix_f(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
                if (hp.is_recr(il)) layer_linear_f(il); else layer_attn_f(il);
                hc_mix_f(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
                layer_ffn_f(il);
                if (dump) CK(hipMemcpyAsync(dump->data() + (size_t) il * hd, res, hd * 4, hipMemcpyDeviceToHost, st));
                continue;
            }
            hc_mix(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
            if (hp.is_recr(il)) layer_linear(il); else layer_attn(il);
            hc_post(out);
            hc_mix(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
            layer_ffn(il);
            hc_post(ffn);
            if (dump) CK(hipMemcpyAsync(dump->data() + (size_t) il * hd, res, hd * 4, hipMemcpyDeviceToHost, st));
        }
        if (fuse == 2) {
            hc_mix_2(m.hc_head_norm, m.hc_head_down, m.hc_head_up, false);
            k2_amax_reset<<<1, 1, 0, st>>>(d_amax);
            mv_group2({seg2(m.output, m.output->ne[1], logits, EPI_ARGMAX)}, mixed, mixed16, n_embd);
            k2_amax_read<<<1, 1, 0, st>>>(d_amax, d_argmax);
        } else {
            if (fuse) hc_mix_f(m.hc_head_norm, m.hc_head_down, m.hc_head_up, false); else
            hc_mix(m.hc_head_norm, m.hc_head_down, m.hc_head_up, false);
            mv<1>(st, m.output, m.output->ne[1], mixed, EpiStore{logits, m.output->ne[1]});
            k_argmax<<<1, 1024, 0, st>>>(logits, m.output->ne[1], d_argmax);
        }
        int32_t next;
        CK(hipMemcpyAsync(&next, d_argmax, 4, hipMemcpyDeviceToHost, st));
        CK(hipStreamSynchronize(st));
        hist_tok.push_back(token);
        ++pos;
        return next;
    }
};

// ---------------- 对照：llama.cpp 逐层残差 ----------------
struct RefDump {
    std::map<std::string, std::vector<float>> t;
};
static bool ref_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * r = (RefDump *) ud;
    const std::string name = t->name;
    static const char * pre[] = {"l_last-", "hc_norm-", "hc_gate-", "hc_mixed-", "ple_", "final_output-", "linear_attn_out-", "ffn_out-", "attn_output-", "kqv_out-"};
    bool want = name == "result_output";
    for (auto p : pre) want = want || name.rfind(p, 0) == 0;
    if (ask) return want;
    if (!want) return true;
    std::vector<float> buf(ggml_nelements(t));
    if (t->type != GGML_TYPE_F32) return true;
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    r->t[name] = std::move(buf);
    return true;
}

int main(int argc, char ** argv) {
    const char * path = getenv("HON6_MODEL");
    if (!path || !*path) { fprintf(stderr, "请用环境变量 HON6_MODEL 指定 GGUF 模型路径 / set HON6_MODEL=/path/to/model.gguf\n"); return 1; }
    std::string prompt = argc > 1 ? argv[1] : "大家好，今天我们来聊聊本地大模型在家用电脑上的表现。首先";
    const int n_gen = argc > 2 ? atoi(argv[2]) : 16;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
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
    fprintf(stderr, "提示词 %d 个 token\n", n);

    // llama.cpp 参考：整段一次算，取最后一个 token 的逐层残差和 logits
    RefDump ref;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.cb_eval = ref_cb; cp.cb_eval_user_data = &ref;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * lctx = llama_init_from_model(model, cp);
    llama_batch b = llama_batch_get_one(toks.data(), n);
    if (llama_decode(lctx, b)) { fprintf(stderr, "参考 decode 失败\n"); return 1; }
    const float * ref_logits = llama_get_logits_ith(lctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<float> rl(ref_logits, ref_logits + n_vocab);

    // 困惑度对照：HON6_PPL=1 时，llama.cpp 与 hon6 都逐 token 处理，比较每步对下一个 token 的负对数似然
    if (getenv("HON6_PPL")) {
        llama_free(lctx);
        llama_context_params cp2 = llama_context_default_params();
        cp2.n_ctx = 4096; cp2.n_batch = 512; cp2.n_ubatch = 512;
        cp2.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * c2 = llama_init_from_model(model, cp2);
        Hon6 hh(*model, 8192);
        const int nv = llama_vocab_n_tokens(vocab);
        std::vector<float> hl2(nv);
        double nll_r = 0, nll_h = 0, kl = 0; int agree = 0, cnt = 0;
        auto lsm = [&](const float * x, int tgt, std::vector<double> & lp) {
            double mx = -1e30; for (int i = 0; i < nv; ++i) mx = std::max(mx, (double) x[i]);
            double se = 0; for (int i = 0; i < nv; ++i) se += exp(x[i] - mx);
            lp.resize(nv); for (int i = 0; i < nv; ++i) lp[i] = x[i] - mx - log(se);
            return -lp[tgt];
        };
        std::vector<double> lpr, lph;
        auto ta = std::chrono::high_resolution_clock::now();
        for (int i = 0; i + 1 < n; ++i) {
            llama_batch b1 = llama_batch_get_one(&toks[i], 1);
            if (llama_decode(c2, b1)) { fprintf(stderr, "参考 decode 失败\n"); return 1; }
            const float * lr = llama_get_logits_ith(c2, -1);
            hh.step(toks[i]);
            CK(hipMemcpy(hl2.data(), hh.logits, nv * 4, hipMemcpyDeviceToHost));
            nll_r += lsm(lr, toks[i + 1], lpr);
            nll_h += lsm(hl2.data(), toks[i + 1], lph);
            double k = 0; for (int v = 0; v < nv; ++v) k += exp(lpr[v]) * (lpr[v] - lph[v]);
            kl += k;
            if (i < 12 || i % 50 == 0) printf("  步 %3d KL %.5f\n", i, k);
            agree += (std::max_element(lr, lr + nv) - lr) == (std::max_element(hl2.begin(), hl2.end()) - hl2.begin());
            ++cnt;
        }
        printf("逐 token 对照 %d 步：PPL 参考 %.4f / hon6 %.4f，平均 KL %.5f，首选一致 %d/%d\n",
               cnt, exp(nll_r / cnt), exp(nll_h / cnt), kl / cnt, agree, cnt);
        (void) ta;
        llama_free(c2);
        llama_model_free(model);
        return 0;
    }

    // hon6
    Hon6 h(*model, 8192);
    std::vector<float> dump;
    int32_t next = 0;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; ++i) next = h.step(toks[i], i == n - 1 ? &dump : nullptr);
    auto t1 = std::chrono::high_resolution_clock::now();

    const int hd = h.hc * h.n_embd;
    printf("逐层残差相对误差（最后一个 token）：\n");
    for (int il = 0; il < h.n_layer; ++il) {
        char nm[32]; snprintf(nm, sizeof nm, "l_last-%d", il);
        auto it = ref.t.find(nm);
        if (it == ref.t.end()) { printf("  层 %d：参考里没有\n", il); continue; }
        const auto & r = it->second;
        const size_t off = r.size() - hd;   // 最后一个 token
        double num = 0, den = 0;
        for (int i = 0; i < hd; ++i) { const double d = dump[(size_t) il * hd + i] - r[off + i]; num += d * d; den += (double) r[off + i] * r[off + i]; }
        printf("  层 %2d %s：%.2e\n", il, h.hp.is_recr(il) ? "线性" : "注意", sqrt(num / (den + 1e-30)));
    }
    printf("中间结果（最后一个 token 的切片）：\n");
    for (auto & kv : h.dbg_t) {
        auto it = ref.t.find(kv.first);
        if (it == ref.t.end()) { printf("  %-24s 参考里没有\n", kv.first.c_str()); continue; }
        const auto & a = kv.second; const auto & r = it->second;
        if (r.size() < a.size()) { printf("  %-24s 尺寸不符 %zu vs %zu\n", kv.first.c_str(), a.size(), r.size()); continue; }
        const size_t off = r.size() - a.size();
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) { const double d = a[i] - r[off + i]; num += d * d; den += (double) r[off + i] * r[off + i]; }
        if (getenv("HON6_DBG_PRINT") && kv.first == getenv("HON6_DBG_PRINT")) {
            for (int i = 0; i < 8; ++i) printf("    [%d] hon6 %.6f  参考 %.6f\n", i, a[i], r[off + i]);
            for (size_t c0 = 0; c0 < a.size(); c0 += 2048) {
                double nn = 0, dd = 0; size_t worst = c0; double wv = 0;
                for (size_t i = c0; i < std::min(a.size(), c0 + 2048); ++i) { const double d = a[i] - r[off + i]; nn += d * d; dd += (double) r[off + i] * r[off + i]; if (fabs(d) > wv) { wv = fabs(d); worst = i; } }
                printf("    段 %zu：%.2e，最大差在 %zu：hon6 %.5f 参考 %.5f\n", c0 / 2048, sqrt(nn / (dd + 1e-30)), worst, a[worst], r[off + worst]);
            }
        }
        if (kv.first.find("-0") != std::string::npos || kv.first.find("-1") != std::string::npos || kv.first.find("ple") != std::string::npos || kv.first.find("-3") != std::string::npos)
            printf("  %-24s %.2e（%zu / %zu）\n", kv.first.c_str(), sqrt(num / (den + 1e-30)), a.size(), r.size());
    }
    std::vector<float> hl(n_vocab);
    CK(hipMemcpy(hl.data(), h.logits, n_vocab * 4, hipMemcpyDeviceToHost));
    int ra = std::max_element(rl.begin(), rl.end()) - rl.begin();
    int ha = std::max_element(hl.begin(), hl.end()) - hl.begin();
    double num = 0, den = 0;
    for (int i = 0; i < n_vocab; ++i) { num += (hl[i] - rl[i]) * (hl[i] - rl[i]); den += rl[i] * rl[i]; }
    printf("logits 相对误差 %.2e；参考首选 %d，hon6 首选 %d\n", sqrt(num / den), ra, ha);
    printf("hon6 逐 token 读入 %d 个：%.1f ms/个\n", n, std::chrono::duration<double, std::milli>(t1 - t0).count() / n);

    // 贪心续写，计时
    std::string text;
    auto g0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_gen; ++i) {
        char buf[256]; int k = llama_token_to_piece(vocab, next, buf, sizeof buf, 0, true);
        text.append(buf, std::max(0, k));
        next = h.step(next);
    }
    auto g1 = std::chrono::high_resolution_clock::now();
    printf("hon6 续写：%s\n", text.c_str());
    printf("hon6 生成 %.1f tok/s\n", n_gen / std::chrono::duration<double>(g1 - g0).count());

    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
