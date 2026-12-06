// hon6 矩阵×向量内核测试：用真实 GGUF 权重，对照 ggml 的 CPU 反量化结果，并测带宽
#include "hon6-matvec.cuh"
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP 错误 %s @%d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)

using namespace hon6;

template <int W, int T>
static void run(hipStream_t st, const void * dw, int64_t rb, int nrows, int ncols, const float * dx, float * dy) {
    matvec_launch<W, T>(st, dw, rb, nrows, ncols, dx, ncols, EpiStore{dy, nrows});
}

template <int T>
static void dispatch(int type, hipStream_t st, const void * dw, int64_t rb, int nrows, int ncols, const float * dx, float * dy) {
    switch (type) {
        case GGML_TYPE_Q4_K: run<W_Q4_K, T>(st, dw, rb, nrows, ncols, dx, dy); break;
        case GGML_TYPE_Q5_K: run<W_Q5_K, T>(st, dw, rb, nrows, ncols, dx, dy); break;
        case GGML_TYPE_Q6_K: run<W_Q6_K, T>(st, dw, rb, nrows, ncols, dx, dy); break;
        case GGML_TYPE_Q8_0: run<W_Q8_0, T>(st, dw, rb, nrows, ncols, dx, dy); break;
        case GGML_TYPE_BF16: run<W_BF16, T>(st, dw, rb, nrows, ncols, dx, dy); break;
        case GGML_TYPE_F32:  run<W_F32,  T>(st, dw, rb, nrows, ncols, dx, dy); break;
        default: fprintf(stderr, "不支持的类型 %d\n", type); exit(1);
    }
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : getenv("HON6_MODEL");
    if (!path) { fprintf(stderr, "usage: test-matvec model.gguf (or set HON6_MODEL)\n"); return 1; }
    std::vector<std::string> names = {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
        "blk.3.indexer.q_proj.weight", "blk.0.ffn_gate_inp.weight", "output.weight", "blk.3.attn_k.weight"};
    for (int i = 2; i < argc; ++i) names.push_back(argv[i]);

    ggml_context * meta = nullptr;
    gguf_init_params gp = {true, &meta};
    gguf_context * g = gguf_init_from_file(path, gp);
    if (!g) { fprintf(stderr, "打不开 %s\n", path); return 1; }
    FILE * f = fopen(path, "rb");
    const size_t off0 = gguf_get_data_offset(g);
    hipStream_t st; CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

    for (auto & n : names) {
        const int64_t ti = gguf_find_tensor(g, n.c_str());
        if (ti < 0) { printf("没有 %s\n", n.c_str()); continue; }
        ggml_tensor * t = ggml_get_tensor(meta, n.c_str());
        const int ncols = t->ne[0];
        const int nrows = t->ne[1] * t->ne[2];
        const size_t nbytes = ggml_nbytes(t);
        const int64_t rb = ggml_row_size(t->type, ncols);
        std::vector<uint8_t> hw(nbytes);
        fseeko(f, off0 + gguf_get_tensor_offset(g, ti), SEEK_SET);
        if (fread(hw.data(), 1, nbytes, f) != nbytes) { fprintf(stderr, "读失败\n"); return 1; }

        // 参考：CPU 反量化后做点积（抽 64 行检查）
        std::vector<float> x(4 * ncols);
        for (auto & v : x) v = (rand() / (float) RAND_MAX - 0.5f);
        void * dw; float * dx; float * dy;
        CK(hipMalloc(&dw, nbytes)); CK(hipMemcpy(dw, hw.data(), nbytes, hipMemcpyHostToDevice));
        CK(hipMalloc(&dx, x.size() * 4)); CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&dy, (size_t) 4 * nrows * 4));

        dispatch<2>(t->type, st, dw, rb, nrows, ncols, dx, dy);
        CK(hipStreamSynchronize(st));
        std::vector<float> y((size_t) 2 * nrows);
        CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
        const auto * tr = ggml_get_type_traits(t->type);
        std::vector<float> row(ncols);
        double max_rel = 0;
        for (int k = 0; k < 64; ++k) {
            const int r = (int) ((int64_t) k * (nrows - 1) / 63);
            if (t->type == GGML_TYPE_F32) memcpy(row.data(), hw.data() + (int64_t) r * rb, ncols * 4);
            else tr->to_float(hw.data() + (int64_t) r * rb, row.data(), ncols);
            for (int tt = 0; tt < 2; ++tt) {
                double ref = 0, mag = 0;
                for (int c = 0; c < ncols; ++c) { ref += (double) row[c] * x[tt * ncols + c]; mag += fabs(row[c] * x[tt * ncols + c]); }
                const double err = fabs(ref - y[(size_t) tt * nrows + r]) / (mag + 1e-9);
                max_rel = std::max(max_rel, err);
            }
        }
        // 带宽：T=1，跑 50 次
        dispatch<1>(t->type, st, dw, rb, nrows, ncols, dx, dy);
        const int reps = 50;
        CK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) dispatch<1>(t->type, st, dw, rb, nrows, ncols, dx, dy);
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000 / reps;
        printf("%-36s %-5s %6d×%-5d %8.2fMB  误差 %.1e  %7.1fus  %6.1f GB/s\n", n.c_str(), ggml_type_name(t->type), nrows, ncols,
               nbytes / 1e6, max_rel, us, nbytes / (us * 1e3));
        CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
    }
    return 0;
}
