// mv2 点积库测试：真实 GGUF 权重，对照 ggml CPU 反量化；带宽测试时轮换多份拷贝避开 Infinity Cache
#include "hon6-t.cuh"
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

template <int W, int U>
__global__ void __launch_bounds__(256) k_test(const uint8_t * __restrict__ w, int64_t rb, int nrows, int nsb, const float * __restrict__ x, float * __restrict__ y) {
    extern __shared__ uint4 sm[];
    uint4 * xh = sm; float * s16 = (float *) (sm + nsb * 32);
    stage_x(xh, s16, nsb * 256, [&](int i) { return x[i]; });
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 8 + wave; r < nrows; r += gridDim.x * 8) {
        const float v = wave_sum(wave_row_dot<W, U>(w + (int64_t) r * rb, nsb, xh, s16));
        if (lane == 0) y[r] = v;
    }
}
// 输入已在全局（f16 + 分组和），不暂存
template <int W, int U>
__global__ void __launch_bounds__(256) k_test_g(const uint8_t * __restrict__ w, int64_t rb, int nrows, int nsb, const uint4 * __restrict__ xh, const float * __restrict__ s16, float * __restrict__ y) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 8 + wave; r < nrows; r += gridDim.x * 8) {
        const float v = wave_sum(wave_row_dot<W, U>(w + (int64_t) r * rb, nsb, xh, s16));
        if (lane == 0) y[r] = v;
    }
}
template <int W, int T>
__global__ void __launch_bounds__(256) k_test_t(const uint8_t * __restrict__ w, int64_t rb, int nrows, int nsb, const uint4 * __restrict__ xh, float * __restrict__ y) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 8 + wave; r < nrows; r += gridDim.x * 8) {
        float acc[T]; wave_row_dot_t<W, T>(w + (int64_t) r * rb, nsb, xh, nsb * 32, acc);
        float v = 0; for (int i = 0; i < T; ++i) v += wave_sum(acc[i]);
        if (lane == 0) y[r] = v;
    }
}
// WMMA 版：每块 16 行，结果写 y[t*nrows+row]
template <int T>
__global__ void __launch_bounds__(256) k_test_w(const uint8_t * __restrict__ w, int64_t rb, int nrows, int K, const _Float16 * __restrict__ x16, float * __restrict__ y) {
    const int row0 = blockIdx.x * 16;
    const float v = wmv_q4k_block<T>(w, rb, row0, nrows, K, x16);
    const int m = threadIdx.x >> 4, n = threadIdx.x & 15;
    if (n < T && row0 + m < nrows) y[(int64_t) n * nrows + row0 + m] = v;
}
__global__ void k_prep(const float * x, int K, uint4 * xh, float * s16) { stage_x(xh, s16, K, [&](int i) { return x[i]; }); }
static uint4 * g_xh; static float * g_s16;
template <int U>
static void launch_g(int type, int grid, const uint8_t * w, int64_t rb, int nrows, int nsb, const float * x, float * y) {
    switch (type) {
        case GGML_TYPE_Q4_K: hipLaunchKernelGGL((k_test_g<12, U>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, U == 1 ? nullptr : g_s16, y); break;
        case GGML_TYPE_Q5_K: hipLaunchKernelGGL((k_test_g<13, U>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, U == 1 ? nullptr : g_s16, y); break;
        case GGML_TYPE_Q6_K: hipLaunchKernelGGL((k_test_g<14, U>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, U == 1 ? nullptr : g_s16, y); break;
    }
}
template <int T>
static void launch_t(int type, int grid, const uint8_t * w, int64_t rb, int nrows, int nsb, float * y) {
    switch (type) {
        case GGML_TYPE_Q4_K: hipLaunchKernelGGL((k_test_t<12, T>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, y); break;
        case GGML_TYPE_Q5_K: hipLaunchKernelGGL((k_test_t<13, T>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, y); break;
        case GGML_TYPE_Q6_K: hipLaunchKernelGGL((k_test_t<14, T>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, y); break;
        case GGML_TYPE_Q8_0: hipLaunchKernelGGL((k_test_t<8, T>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, y); break;
        case GGML_TYPE_IQ4_XS: hipLaunchKernelGGL((k_test_t<23, T>), dim3(grid), dim3(256), 0, 0, w, rb, nrows, nsb, g_xh, y); break;
    }
}
template <int U>
static void launch(int type, int grid, const uint8_t * w, int64_t rb, int nrows, int nsb, const float * x, float * y) {
    const size_t sh = nsb * 512 + nsb * 64;
    switch (type) {
        case GGML_TYPE_Q4_K: hipLaunchKernelGGL((k_test<12, U>), dim3(grid), dim3(256), sh, 0, w, rb, nrows, nsb, x, y); break;
        case GGML_TYPE_Q5_K: hipLaunchKernelGGL((k_test<13, U>), dim3(grid), dim3(256), sh, 0, w, rb, nrows, nsb, x, y); break;
        case GGML_TYPE_Q6_K: hipLaunchKernelGGL((k_test<14, U>), dim3(grid), dim3(256), sh, 0, w, rb, nrows, nsb, x, y); break;
    }
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : getenv("HON6_MODEL");
    if (!path) { fprintf(stderr, "usage: test-mv2 model.gguf (or set HON6_MODEL)\n"); return 1; }
    std::vector<std::string> names = {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight", "blk.0.hc_attn_down_inject.weight", "blk.3.attn_k.weight", "blk.0.ffn_down_shexp.weight", "output.weight"};
    ggml_context * meta = nullptr; gguf_init_params gp = {true, &meta};
    gguf_context * g = gguf_init_from_file(path, gp);
    FILE * f = fopen(path, "rb"); const size_t off0 = gguf_get_data_offset(g);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (auto & n : names) {
        const int64_t ti = gguf_find_tensor(g, n.c_str());
        ggml_tensor * t = ggml_get_tensor(meta, n.c_str());
        const int ncols = t->ne[0], nrows = t->ne[1] * t->ne[2], nsb = ncols / 256;
        const size_t nbytes = ggml_nbytes(t); const int64_t rb = ggml_row_size(t->type, ncols);
        std::vector<uint8_t> hw(nbytes);
        fseeko(f, off0 + gguf_get_tensor_offset(g, ti), SEEK_SET);
        if (fread(hw.data(), 1, nbytes, f) != nbytes) return 1;
        const int ncopy = (int) std::max<size_t>(1, (400ull << 20) / nbytes + 1);
        uint8_t * dw; CK(hipMalloc(&dw, nbytes * ncopy));
        for (int c = 0; c < ncopy; ++c) CK(hipMemcpy(dw + nbytes * c, hw.data(), nbytes, hipMemcpyHostToDevice));
        std::vector<float> x(ncols); for (auto & v : x) v = (rand() / (float) RAND_MAX - 0.5f) * 4.f;
        float * dx, * dy; CK(hipMalloc(&dx, ncols * 4)); CK(hipMalloc(&dy, (size_t) nrows * 4));
        CK(hipMemcpy(dx, x.data(), ncols * 4, hipMemcpyHostToDevice));
        if (t->type == GGML_TYPE_IQ4_XS) { CK(hipMalloc(&g_xh, ncols * 2 * 8)); hipLaunchKernelGGL(k_prep, dim3(1), dim3(256), 0, 0, dx, ncols, g_xh, (float *) dy); launch_t<1>(t->type, 320, dw, rb, nrows, nsb, dy); }
        else launch<2>(t->type, 320, dw, rb, nrows, nsb, dx, dy);
        CK(hipDeviceSynchronize());
        std::vector<float> y(nrows); CK(hipMemcpy(y.data(), dy, nrows * 4, hipMemcpyDeviceToHost));
        const auto * tr = ggml_get_type_traits(t->type); std::vector<float> row(ncols);
        double max_rel = 0;
        for (int k = 0; k < 256; ++k) {
            const int r = (int) ((int64_t) k * (nrows - 1) / 255);
            tr->to_float(hw.data() + (int64_t) r * rb, row.data(), ncols);
            double ref = 0, mag = 0; for (int c = 0; c < ncols; ++c) { ref += (double) row[c] * x[c]; mag += fabs(row[c] * x[c]); }
            max_rel = std::max(max_rel, fabs(ref - y[r]) / (mag + 1e-9));
        }
        printf("%-34s %-5s %6d×%-5d %7.2fMB 误差 %.1e", n.c_str(), ggml_type_name(t->type), nrows, ncols, nbytes / 1e6, max_rel);
        if (t->type == GGML_TYPE_Q4_K) {
            const int TT = 8;
            std::vector<float> xs((size_t) TT * ncols); for (auto & v : xs) v = (rand() / (float) RAND_MAX - 0.5f) * 4.f;
            std::vector<_Float16> xh(xs.size()); for (size_t i = 0; i < xs.size(); ++i) xh[i] = (_Float16) xs[i];
            _Float16 * dxh; float * dyw; CK(hipMalloc(&dxh, xh.size() * 2)); CK(hipMalloc(&dyw, (size_t) TT * nrows * 4));
            CK(hipMemcpy(dxh, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
            hipLaunchKernelGGL((k_test_w<TT>), dim3((nrows + 15) / 16), dim3(256), 0, 0, dw, rb, nrows, ncols, dxh, dyw); CK(hipDeviceSynchronize());
            std::vector<float> yw((size_t) TT * nrows); CK(hipMemcpy(yw.data(), dyw, yw.size() * 4, hipMemcpyDeviceToHost));
            double mr = 0, mean = 0; int cnt = 0;
            for (int k = 0; k < 256; ++k) {
                const int r = (int) ((int64_t) k * (nrows - 1) / 255);
                tr->to_float(hw.data() + (int64_t) r * rb, row.data(), ncols);
                for (int tt = 0; tt < TT; ++tt) {
                    double ref = 0, mag = 0; for (int c = 0; c < ncols; ++c) { const double xv = (double) (float) xh[(size_t) tt * ncols + c]; ref += (double) row[c] * xv; mag += fabs(row[c] * xv); }
                    const double e = fabs(ref - yw[(size_t) tt * nrows + r]) / (mag + 1e-9); mr = std::max(mr, e); mean += e; ++cnt;
                }
            }
            printf(" WMMA 误差 最大 %.1e 平均 %.1e", mr, mean / cnt);
            for (int rep = 0; rep < 2; ++rep) { CK(hipEventRecord(e0)); const int reps = 100;
                for (int i = 0; i < reps; ++i) hipLaunchKernelGGL((k_test_w<TT>), dim3((nrows + 15) / 16), dim3(256), 0, 0, dw + nbytes * (i % ncopy), rb, nrows, ncols, dxh, dyw);
                CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); if (rep) printf(" WMMA T8 %5.1f GB/s", nbytes / (ms * 1e6 / reps)); }
            CK(hipFree(dxh)); CK(hipFree(dyw));
        }
        CK(hipMalloc(&g_xh, ncols * 2 * 8)); CK(hipMemset(g_xh, 0, ncols * 2 * 8)); CK(hipMalloc(&g_s16, ncols / 16 * 4));
        hipLaunchKernelGGL(k_prep, dim3(1), dim3(256), 0, 0, dx, ncols, g_xh, g_s16);
        for (int grid : {640}) for (int U : {21, 22, 24, 26, 28}) {
            const int reps = 100; CK(hipEventRecord(e0));
            for (int i = 0; i < reps; ++i) { const uint8_t * w = dw + nbytes * (i % ncopy); if (U == 1) launch<1>(t->type, grid, w, rb, nrows, nsb, dx, dy); else if (U == 2) launch<2>(t->type, grid, w, rb, nrows, nsb, dx, dy);
                else if (U == 11) launch_g<2>(t->type, grid, w, rb, nrows, nsb, dx, dy);
                else if (U == 21) launch_t<1>(t->type, grid, w, rb, nrows, nsb, dy); else if (U == 22) launch_t<2>(t->type, grid, w, rb, nrows, nsb, dy);
                else if (U == 23) launch_t<3>(t->type, grid, w, rb, nrows, nsb, dy); else if (U == 24) launch_t<4>(t->type, grid, w, rb, nrows, nsb, dy); else if (U == 26) launch_t<6>(t->type, grid, w, rb, nrows, nsb, dy); else launch_t<8>(t->type, grid, w, rb, nrows, nsb, dy); }
            CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1));
            printf(" | g%d %s%d %5.1f", grid, U > 20 ? "T" : U > 10 ? "G" : "L", U % 10, nbytes / (ms * 1e6 / reps));
        }
        printf(" GB/s\n");
        CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
    }
}
