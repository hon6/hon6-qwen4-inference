// qwen4-opt：Q4_K × F32 矩阵-向量乘。一个 wave（32 线程）算一行，每轮一个 256 元素超级块：
// 每个线程读 4 字节 qs（8 个 4 bit 权重），对应输入 8 个 float（两组 float4），按块内 6 bit 缩放/偏移解码后乘加。
#include "mmv-q4k.cuh"

#define QMMV_ROWS 4

static __device__ __forceinline__ void qmmv_scale_min(const uint8_t * s, int j, float & sc, float & m) {
    if (j < 4) {
        sc = s[j] & 63; m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m  = (s[j + 4] >>  4) | ((s[j]     >> 6) << 4);
    }
}

// LPR = 每行用几个线程（8/16/32）：8 个线程一组处理一个超级块，每线程 16 字节 qs（32 个权重），
// 一行有 LPR/8 组并排走超级块；一个 wave 同时算 32/LPR 行（K=256 这类窄矩阵用 LPR=8，一个 wave 算 4 行）
template <int LPR>
static __global__ void __launch_bounds__(WARP_SIZE * QMMV_ROWS) qwen_mmv_q4k_f32_kernel(
        const char * __restrict__ W, const float * __restrict__ y, float * __restrict__ dst,
        const int nb, const int nrows, const int64_t stride) {
    GGML_HIP_KPRO();
    constexpr int RPW = WARP_SIZE / LPR;      // 每个 wave 几行
    constexpr int GPR = LPR / 8;              // 每行几组（并排的超级块数）
    const int lane = threadIdx.x;
    const int sub  = lane / LPR;              // wave 内第几行
    const int ll   = lane % LPR;
    const int g    = ll / 8;                  // 行内第几组
    const int t    = ll % 8;                  // 组内第几个线程
    const int row  = (blockIdx.x * QMMV_ROWS + threadIdx.y) * RPW + sub;
    const bool active = row < nrows;
    const block_q4_K * B = (const block_q4_K *) (W + (int64_t) (active ? row : 0) * stride);
    const int j64 = t >> 1;                   // 第几个 64 元素段
    const int l   = (t & 1) * 16;             // 段内低半起点
    float acc = 0.0f;
    if (active) {
        for (int ib = g; ib < nb; ib += GPR) {
            const block_q4_K & b = B[ib];
            const float2 dm = __half22float2(b.dm);
            float sc_lo, m_lo, sc_hi, m_hi;
            qmmv_scale_min(b.scales, 2 * j64,     sc_lo, m_lo);
            qmmv_scale_min(b.scales, 2 * j64 + 1, sc_hi, m_hi);
            const uint4 q4 = *(const uint4 *) (b.qs + 16 * t);
            const float * yb = y + ib * QK_K + j64 * 64 + l;
            float slo = 0.0f, shi = 0.0f, sylo = 0.0f, syhi = 0.0f;
            const uint32_t qq[4] = { q4.x, q4.y, q4.z, q4.w };
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 ylo = *(const float4 *) (yb + 4 * w);
                const float4 yhi = *(const float4 *) (yb + 32 + 4 * w);
                const uint32_t q = qq[w];
                slo += (float) ( q        & 0xF) * ylo.x + (float) ((q >>  8) & 0xF) * ylo.y
                     + (float) ((q >> 16) & 0xF) * ylo.z + (float) ((q >> 24) & 0xF) * ylo.w;
                shi += (float) ((q >>  4) & 0xF) * yhi.x + (float) ((q >> 12) & 0xF) * yhi.y
                     + (float) ((q >> 20) & 0xF) * yhi.z + (float) ((q >> 28) & 0xF) * yhi.w;
                sylo += ylo.x + ylo.y + ylo.z + ylo.w;
                syhi += yhi.x + yhi.y + yhi.z + yhi.w;
            }
            acc += dm.x * (sc_lo * slo + sc_hi * shi) - dm.y * (m_lo * sylo + m_hi * syhi);
        }
    }
    acc = warp_reduce_sum<LPR>(acc);
    if (active && ll == 0) {
        dst[row] = acc;
    }
}

bool qwen_mmv_q4k_f32_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool on = getenv("QWEN_MMV_Q4K") && atoi(getenv("QWEN_MMV_Q4K")) != 0;
    return on && src0->type == GGML_TYPE_Q4_K && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1
        && src0->ne[0] % QK_K == 0 && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
        && src0->nb[0] == ggml_type_size(GGML_TYPE_Q4_K)
        && ((uintptr_t) src1->data % 16) == 0 && (src0->nb[1] % 4) == 0;
}

void qwen_mmv_q4k_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int nrows = (int) src0->ne[1];
    const int nb    = (int) (src0->ne[0] / QK_K);
    const dim3 block(WARP_SIZE, QMMV_ROWS, 1);
    const char * W = (const char *) src0->data; const float * y = (const float *) src1->data; float * d = (float *) dst->data;
    const int64_t st = src0->nb[1];
    if (nb >= 4) {
        const dim3 grid((nrows + QMMV_ROWS - 1) / QMMV_ROWS, 1, 1);
        qwen_mmv_q4k_f32_kernel<32><<<grid, block, 0, ctx.stream()>>>(W, y, d, nb, nrows, st);
    } else if (nb >= 2) {
        const dim3 grid((nrows + QMMV_ROWS * 2 - 1) / (QMMV_ROWS * 2), 1, 1);
        qwen_mmv_q4k_f32_kernel<16><<<grid, block, 0, ctx.stream()>>>(W, y, d, nb, nrows, st);
    } else {
        const dim3 grid((nrows + QMMV_ROWS * 4 - 1) / (QMMV_ROWS * 4), 1, 1);
        qwen_mmv_q4k_f32_kernel<8><<<grid, block, 0, ctx.stream()>>>(W, y, d, nb, nrows, st);
    }
}
