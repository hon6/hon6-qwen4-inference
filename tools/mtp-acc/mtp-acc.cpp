// qwen4-opt: 量 MTP 猜词头在真实文本上的命中率（逐采样点模拟真实猜词流程）。
// 用法：llama-mtp-acc -m 模型.gguf -f 文本.txt [-c 1024] [--n-samples 64]，其余参数同 common（-ngl、-ot 等）
// 输出：主模型下一个词命中率、MTP 第 1 步（预测 p+2）、第 2 步（用第 1 步 MTP 输出的 h 预测 p+3）命中率
// 环境变量 MTP_ACC_STEP2_H：out（默认，MTP 输出的 hc 残差）/ trunk（用主模型在 p+1 的 h，作对照上限）
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int argmax(const float * x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

int main(int argc, char ** argv) {
    common_params params;
    int n_samples = 64;
    // 自己的参数先拿掉，剩下的交给 common
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        if (std::string(argv[i]) == "--n-samples" && i + 1 < argc) { n_samples = atoi(argv[++i]); continue; }
        args.push_back(argv[i]);
    }
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;
    params.load_mtp = true;  // 要 MTP 层
    common_init();
    llama_backend_init();

    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) { LOG_ERR("模型加载失败\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd = llama_model_n_embd_out(model);

    auto cp = common_context_params_to_llama(params);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = 0;
    llama_context * mtp = llama_init_from_model(model, cp);
    if (!mtp) { LOG_ERR("MTP 上下文创建失败\n"); return 1; }
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_embeddings_nextn(mtp, true, true);

    std::ifstream f(params.prompt_file);
    std::stringstream ss; ss << f.rdbuf();
    std::vector<llama_token> toks = common_tokenize(ctx, ss.str(), true);
    const int n_ctx = std::min<int>(params.n_ctx > 0 ? params.n_ctx : 1024, 2048);
    if ((int) toks.size() < n_ctx) { LOG_ERR("文本太短\n"); return 1; }
    toks.resize(n_ctx);
    const char * mode = getenv("MTP_ACC_STEP2_H"); const bool step2_trunk = mode && std::string(mode) == "trunk";

    // 主模型跑一遍，取每个位置的 h 和预测
    common_batch bt(ctx);
    for (int i = 0; i < n_ctx; ++i) bt.add(toks[i], i, 0, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) { LOG_ERR("主模型 decode 失败\n"); return 1; }
    std::vector<float> H((size_t) n_ctx * n_embd);
    std::vector<int> T(n_ctx);  // T[i] = 主模型在位置 i 预测的下一个词
    int hit0 = 0;
    for (int i = 0; i < n_ctx; ++i) {
        std::memcpy(H.data() + (size_t) i * n_embd, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd);
        T[i] = argmax(llama_get_logits_ith(ctx, i), n_vocab);
        if (i + 1 < n_ctx && T[i] == toks[i + 1]) hit0++;
    }

    int hit1 = 0, hit2 = 0, hit1m = 0, hit2m = 0, both = 0, n = 0;
    common_batch b(mtp);
    std::vector<float> h1(n_embd);
    for (int s = 0; s < n_samples; ++s) {
        const int p = 64 + (int) ((long long) s * (n_ctx - 64 - 4) / std::max(1, n_samples));  // 采样点
        llama_memory_clear(llama_get_memory(mtp), true);
        // 补算：(x_{j+1}, h_j) 放在位置 j+1，j = 0..p-1
        b.clear();
        for (int j = 0; j < p; ++j) { int idx = b.add(toks[j + 1], j + 1, 0, false); b.set_embd_state(idx, { H.data() + (size_t) j * n_embd, 1, (size_t) n_embd }); }
        if (b.size() && llama_process(mtp, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("补算失败\n"); return 1; }
        // 第 1 步：(x_{p+1}, h_p) 在位置 p+1，预测 p+2
        b.clear();
        { int idx = b.add(toks[p + 1], p + 1, 0, true); b.set_embd_state(idx, { H.data() + (size_t) p * n_embd, 1, (size_t) n_embd }); }
        if (llama_process(mtp, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("第 1 步失败\n"); return 1; }
        const int d1 = argmax(llama_get_logits_ith(mtp, 0), n_vocab);
        std::memcpy(h1.data(), llama_get_embeddings_nextn_ith(mtp, 0), sizeof(float) * n_embd);
        // 第 2 步：(x_{p+2}, h1) 在位置 p+2，预测 p+3（输入词用真实文本，即「第 1 步猜对」的条件下）
        b.clear();
        { int idx = b.add(toks[p + 2], p + 2, 0, true); b.set_embd_state(idx, { step2_trunk ? H.data() + (size_t) (p + 1) * n_embd : h1.data(), 1, (size_t) n_embd }); }
        if (llama_process(mtp, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("第 2 步失败\n"); return 1; }
        const int d2 = argmax(llama_get_logits_ith(mtp, 0), n_vocab);
        n++;
        hit1 += d1 == toks[p + 2]; hit2 += d2 == toks[p + 3];
        hit1m += d1 == T[p + 1];   hit2m += d2 == T[p + 2];   // 和主模型预测比（猜词真正关心的）
        both += (d1 == T[p + 1]) && (d2 == T[p + 2]);
    }
    printf("样本 %d（上下文 %d token）| 主模型下一个词命中 %.1f%%\n", n, n_ctx, 100.0 * hit0 / (n_ctx - 1));
    printf("MTP 第1步：对真实文本 %.1f%%，对主模型预测 %.1f%%\n", 100.0 * hit1 / n, 100.0 * hit1m / n);
    printf("MTP 第2步（h=%s）：对真实文本 %.1f%%，对主模型预测 %.1f%%；两步都对 %.1f%%\n", step2_trunk ? "主模型" : "MTP输出", 100.0 * hit2 / n, 100.0 * hit2m / n, 100.0 * both / n);
    llama_free(mtp);
    return 0;
}
