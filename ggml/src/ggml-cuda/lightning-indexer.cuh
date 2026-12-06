#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// hon6：索引器 + 选前 k 融合（不写出完整打分）。mode 0 正常写打分；1 抽样段打分写进 samp；
// 2 只收 ≥ thr[t] 的候选进 ck/cc（cnt[t] 计数，超过 cap 只计数）；3 兜底：只为 flag 非 0 的行所在块写完整打分
struct hon6_lif {
    int mode = 0, SB = 0, nch = 0, cap = 0;
    const uint32_t * thr = nullptr;
    int * cnt = nullptr;
    uint32_t * ck = nullptr;
    int * cc = nullptr;
    const int * flag = nullptr;
    float * samp = nullptr;
};
// 打分张量 score（LIGHTNING_INDEXER 的输出）是否走融合；k = 选前 k 的个数（qwen4exp 用 ggml_hon6_li_mark_topk 标记）
bool hon6_lif_ok(const ggml_tensor * score);
void hon6_li_run(ggml_backend_cuda_context & ctx, const ggml_tensor * score, const hon6_lif & fa);
