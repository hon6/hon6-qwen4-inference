#include "common.cuh"

// hon6 稀疏注意力（见 hon6-sparse-attn.cu）
void ggml_cuda_hon6_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_hon6_sparse_attn_supported(const ggml_tensor * op);
void ggml_cuda_hon6_dwconv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_hon6_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_hon6_norm_siggate(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
