#pragma once
#include "common.cuh"
#include "gated-delta-net-mma.cuh"
// hon6：GDN 读入分块并行版（HON6_GDN2=0 关）
bool hon6_gdn2_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args & a, cudaStream_t st);
