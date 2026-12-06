#include <vector>
#include "argsort.cuh"
#include "top-k.cuh"
#include "lightning-indexer.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) { GGML_HIP_KPRO();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) { GGML_HIP_KPRO();
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) { GGML_HIP_KPRO();
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) { GGML_HIP_KPRO();
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}


// ---------------- hon6：每行一个块的 radix top-k（4 轮 8 位，波私有直方图，行多次读取走 L2/MALL；
// 剩余候选 ≤ HTK_CAP 时收进 LDS，后几轮不再读行；并列值按列号从小到大取，与 radix 版语义一致） ----------------
#define HTK_NT 1024
#define HTK_CAP 2048
static __device__ __forceinline__ void htk_find(const int * hist, int rank, int * sB, int * sAbove, int * sw) {
    // 256 个桶，从高到低找第 rank 个所在的桶；前 256 个线程参与
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int v = 0, x = 0;
    if (tid < 256) {
        v = hist[255 - tid];
        x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
        if (lane == 31) sw[w] = x;
    }
    __syncthreads();
    if (tid < 256) {
        int base = 0;
        for (int i = 0; i < w; ++i) base += sw[i];
        const int incl = x + base, excl = incl - v;
        if (excl < rank && incl >= rank) { *sB = 255 - tid; *sAbove = excl; }
    }
    __syncthreads();
}

static __global__ void __launch_bounds__(HTK_NT) hon6_topk_rows(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k,
        const int * __restrict__ flag = nullptr) {
    if (flag && !flag[blockIdx.x]) return;
    __shared__ int hw[HTK_NT / 32][256];
    __shared__ int hist[256];
    __shared__ uint32_t ck[HTK_CAP];
    __shared__ int cc[HTK_CAP];
    __shared__ int sw[32];
    __shared__ int sB, sAbove, sOut, sNc, sBase;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float * rs = src + (size_t) blockIdx.x * ncols;
    int * rd = dst + (size_t) blockIdx.x * k;
    if (tid == 0) { sOut = 0; sNc = 0; }
    uint32_t prefix = 0, pmask = 0;
    int rank = k;
    bool inlds = false;   // 候选已在 LDS
    int nc = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hw[w][i] = 0;
        __syncthreads();
        if (inlds) {
            for (int i = tid; i < nc; i += HTK_NT) { const uint32_t key = ck[i]; if ((key & pmask) == prefix) atomicAdd(&hw[w][(key >> shift) & 255], 1); }
        } else {
            for (int col = tid; col < ncols; col += HTK_NT) {
                const uint32_t key = top_k_float_to_ordered(rs[col]);
                if ((key & pmask) == prefix) atomicAdd(&hw[w][(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid < 256) { int c = 0; for (int i = 0; i < HTK_NT / 32; ++i) c += hw[i][tid]; hist[tid] = c; }
        __syncthreads();
        htk_find(hist, rank, &sB, &sAbove, sw);
        const int B = sB, cntB = hist[B];
        rank -= sAbove;
        const uint32_t nprefix = prefix | ((uint32_t) B << shift), nmask = pmask | (255u << shift);
        // 写出比本桶大的（属于当前前缀的）元素；需要时把本桶元素收进 LDS
        const bool collect = !inlds && shift > 0 && cntB <= HTK_CAP;
        if (inlds) {
            for (int i = tid; i < nc; i += HTK_NT) {
                const uint32_t key = ck[i];
                if ((key & pmask) == prefix && ((key >> shift) & 255) > (uint32_t) B) rd[atomicAdd(&sOut, 1)] = cc[i];
            }
        } else if (collect || shift == 0 || sAbove > 0) {
            for (int col = tid; col < ncols; col += HTK_NT) {
                const uint32_t key = top_k_float_to_ordered(rs[col]);
                if ((key & pmask) != prefix) continue;
                const uint32_t b = (key >> shift) & 255;
                if (b > (uint32_t) B) rd[atomicAdd(&sOut, 1)] = col;
                else if (collect && b == (uint32_t) B) { const int n = atomicAdd(&sNc, 1); ck[n] = key; cc[n] = col; }
            }
        }
        __syncthreads();
        if (collect) { inlds = true; nc = sNc; }
        prefix = nprefix; pmask = nmask;
        if (shift == 0) {
            // prefix 是阈值本身，rank 个并列值按列号从小到大取
            if (rank == cntB) {
                if (inlds) { for (int i = tid; i < nc; i += HTK_NT) if (ck[i] == prefix) rd[atomicAdd(&sOut, 1)] = cc[i]; }
                else { for (int col = tid; col < ncols; col += HTK_NT) if (top_k_float_to_ordered(rs[col]) == prefix) rd[atomicAdd(&sOut, 1)] = col; }
            } else {
                if (tid == 0) sBase = 0;
                __syncthreads();
                for (int t0 = 0; t0 < ncols; t0 += HTK_NT) {
                    const int col = t0 + tid;
                    const bool is = col < ncols && top_k_float_to_ordered(rs[col]) == prefix;
                    const uint64_t bal = __ballot(is);
                    const int wcnt = __popcll(bal), wpre = __popcll(bal & ((1ull << lane) - 1));
                    if (lane == 0) sw[w] = wcnt;
                    __syncthreads();
                    int pre = sBase;
                    for (int i = 0; i < w; ++i) pre += sw[i];
                    if (is && pre + wpre < rank) rd[k - rank + pre + wpre] = col;
                    __syncthreads();
                    if (tid == 0) { int t = 0; for (int i = 0; i < HTK_NT / 32; ++i) t += sw[i]; sBase += t; }
                    __syncthreads();
                    if (sBase >= rank) break;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------- hon6：抽样定阈值 top-k。先抽约 3% 的分数（每 1024 列取连续 32 个）在 LDS 里选出约 2k 名的阈值，
// 再整行读一遍把 ≥ 阈值的收进 LDS（≤ HTS_CAP），最后在 LDS 里精确选出前 k（并列按列号从小到大，与 hon6_topk_rows 同一集合）。
// 候选不足 k、超过容量或并列太多时置标记，交给原内核。整行只读约 1.03 遍（原内核要 2~3 遍）----------------
#define HTS_CAP 4096
#define HTS_SB 1024
static __device__ __forceinline__ uint32_t hts_select(const uint32_t * keys, const int n, int rank, int * hist, int * sw, int * sB, int * sAbove, int * above_out) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0, pmask = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += HTK_NT) { const uint32_t key = keys[i]; if ((key & pmask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1); }
        __syncthreads();
        htk_find(hist, rank, sB, sAbove, sw);
        const int B = *sB, ab = *sAbove;
        rank -= ab; above += ab;
        prefix |= (uint32_t) B << shift; pmask |= 255u << shift;
        __syncthreads();
    }
    *above_out = above;
    return prefix;   // 第 rank 名的键值本身
}
static __global__ void __launch_bounds__(HTK_NT) hon6_topk_s(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k,
        int * __restrict__ flag) {
    __shared__ uint32_t ck[HTS_CAP];
    __shared__ int cc[HTS_CAP];
    __shared__ int hist[256], sw[32];
    __shared__ int sB, sAbove, sOut, sNc, sNt;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float * rs = src + (size_t) blockIdx.x * ncols;
    int * rd = dst + (size_t) blockIdx.x * k;
    // 1. 抽样：块 b 取列 [b*SB, b*SB+32)，SB 取到正好约 HTS_CAP 个样本
    const int SB = max(32, (int) (((int64_t) ncols * 32 / HTS_CAP + 31) / 32 * 32));
    const int nb = (ncols + SB - 1) / SB;
    int ns = 0;
    for (int b = w; b < nb; b += HTK_NT / 32) {
        const int col = b * SB + lane;
        if (b * 32 + lane < HTS_CAP) ck[b * 32 + lane] = col < ncols ? top_k_float_to_ordered(rs[col]) : 0u;
    }
    ns = min(nb * 32, HTS_CAP);
    __syncthreads();
    int above;
    const int R = min(ns, max(1, (int) (2.0 * k * ns / ncols)));
    const uint32_t thr = hts_select(ck, ns, R, hist, sw, &sB, &sAbove, &above);
    // 2. 整行一遍：收 ≥ 阈值的
    if (tid == 0) { sNc = 0; sOut = 0; sNt = 0; }
    __syncthreads();
    for (int col = tid; col < ncols; col += HTK_NT) {
        const uint32_t key = top_k_float_to_ordered(rs[col]);
        if (key >= thr) { const int n = atomicAdd(&sNc, 1); if (n < HTS_CAP) { ck[n] = key; cc[n] = col; } }
    }
    __syncthreads();
    const int nc = sNc;
    if (nc < k || nc > HTS_CAP) { if (tid == 0) flag[blockIdx.x] = nc < k ? 1 : 2; return; }
    // 3. 候选里精确选第 k 名 T；> T 的全取，== T 的按列号取前 need 个
    const uint32_t T = hts_select(ck, nc, k, hist, sw, &sB, &sAbove, &above);
    const int need = k - above;
    for (int i = tid; i < nc; i += HTK_NT) {
        if (ck[i] > T) rd[atomicAdd(&sOut, 1)] = cc[i];
        else if (ck[i] == T) atomicAdd(&sNt, 1);
    }
    __syncthreads();
    const int nt = sNt;
    if (nt == need) {
        for (int i = tid; i < nc; i += HTK_NT) if (ck[i] == T) rd[atomicAdd(&sOut, 1)] = cc[i];
    } else if (nt <= 64) {
        for (int i = tid; i < nc; i += HTK_NT) {
            if (ck[i] != T) continue;
            int r = 0;
            for (int j = 0; j < nc; ++j) r += ck[j] == T && cc[j] < cc[i];
            if (r < need) rd[atomicAdd(&sOut, 1)] = cc[i];
        }
    } else {
        // 并列太多：整行交给原内核重做（它会覆盖本行输出）
        if (tid == 0) flag[blockIdx.x] = 3;
        return;
    }
    if (tid == 0) flag[blockIdx.x] = 0;
}

// ---------------- hon6：索引器 + 选前 k 融合。抽样段打分定每行阈值 → 索引器只收 ≥ 阈值的候选 → 候选里精确选前 k；
// 不足 / 超容量 / 并列太多的行由兜底重算完整打分再走 hon6_topk_rows。输出里不可见（-inf）的位置记 -1 ----------------
static __device__ __forceinline__ void hon6_lif_rng(const int32_t * rg, int t, int ncols, int & lo, int & hi) {
    lo = max(rg[2 * t], 0); hi = min(rg[2 * t + 1], ncols); if (hi < lo) hi = lo;
}

static __global__ void __launch_bounds__(HTK_NT) hon6_lif_thr(const float * __restrict__ samp, const int ns, const int32_t * __restrict__ rg,
        const int ncols, const int k, uint32_t * __restrict__ thr, int * __restrict__ cnt) {
    __shared__ uint32_t ck[HTS_CAP];
    __shared__ int hist[256], sw[32];
    __shared__ int sB, sAbove, sNf;
    const int t = blockIdx.x, tid = threadIdx.x;
    int lo, hi; hon6_lif_rng(rg, t, ncols, lo, hi);
    const int nv = hi - lo;
    if (tid == 0) { cnt[t] = 0; sNf = 0; }
    if (nv <= HTS_CAP) { if (tid == 0) thr[t] = 0u; return; }   // 可见的全收
    __syncthreads();
    for (int i = tid; i < ns; i += HTK_NT) {
        const float v = samp[(int64_t) t * ns + i];
        if (v > -INFINITY) ck[atomicAdd(&sNf, 1)] = top_k_float_to_ordered(v);
    }
    __syncthreads();
    const int nf = sNf;
    if (nf == 0) { if (tid == 0) thr[t] = 0u; return; }
    const int R = min(nf, max(1, (int) (2.0 * k * nf / nv)));
    int above;
    const uint32_t th = hts_select(ck, nf, R, hist, sw, &sB, &sAbove, &above);
    if (tid == 0) thr[t] = th;
}

static __global__ void __launch_bounds__(HTK_NT) hon6_lif_sel(const uint32_t * __restrict__ gck, const int * __restrict__ gcc, const int * __restrict__ cnt,
        const int32_t * __restrict__ rg, const int ncols, const int k, int * __restrict__ dst, int * __restrict__ flag) {
    __shared__ uint32_t ck[HTS_CAP];
    __shared__ int cc[HTS_CAP];
    __shared__ int hist[256], sw[32];
    __shared__ int sB, sAbove, sOut, sNt;
    const int t = blockIdx.x, tid = threadIdx.x;
    int * rd = dst + (size_t) t * k;
    int lo, hi; hon6_lif_rng(rg, t, ncols, lo, hi);
    const int nv = hi - lo, nc = cnt[t];
    if (nc > HTS_CAP) { if (tid == 0) flag[t] = 2; return; }
    const uint32_t * sk = gck + (int64_t) t * HTS_CAP;
    const int * sc = gcc + (int64_t) t * HTS_CAP;
    if (nc < k) {
        if (nc != nv) { if (tid == 0) flag[t] = 1; return; }
        for (int i = tid; i < k; i += HTK_NT) rd[i] = i < nc ? sc[i] : -1;
        if (tid == 0) flag[t] = 0;
        return;
    }
    for (int i = tid; i < nc; i += HTK_NT) { ck[i] = sk[i]; cc[i] = sc[i]; }
    if (tid == 0) { sOut = 0; sNt = 0; }
    __syncthreads();
    int above;
    const uint32_t T = hts_select(ck, nc, k, hist, sw, &sB, &sAbove, &above);
    const int need = k - above;
    for (int i = tid; i < nc; i += HTK_NT) {
        if (ck[i] > T) rd[atomicAdd(&sOut, 1)] = cc[i];
        else if (ck[i] == T) atomicAdd(&sNt, 1);
    }
    __syncthreads();
    const int nt = sNt;
    if (nt == need) {
        for (int i = tid; i < nc; i += HTK_NT) if (ck[i] == T) rd[atomicAdd(&sOut, 1)] = cc[i];
    } else if (nt <= 64) {
        for (int i = tid; i < nc; i += HTK_NT) {
            if (ck[i] != T) continue;
            int r = 0;
            for (int j = 0; j < nc; ++j) r += ck[j] == T && cc[j] < cc[i];
            if (r < need) rd[atomicAdd(&sOut, 1)] = cc[i];
        }
    } else {
        if (tid == 0) flag[t] = 3;
        return;
    }
    if (tid == 0) flag[t] = 0;
}

// 兜底行：选中的若是不可见（-inf）位置记 -1（与正常行一致，稀疏注意力不再查打分）
static __global__ void hon6_lif_fix(const float * __restrict__ score, int * __restrict__ dst, const int ncols, const int k, const int * __restrict__ flag) {
    const int t = blockIdx.x;
    if (!flag[t]) return;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int p = dst[(size_t) t * k + i];
        if (p < 0 || p >= ncols || !(score[(size_t) t * ncols + p] > -INFINITY)) dst[(size_t) t * k + i] = -1;
    }
}

static void hon6_lif_topk(ggml_backend_cuda_context & ctx, const ggml_tensor * score, ggml_tensor * dst) {
    const int ncols = score->ne[0], T = score->ne[1], k = dst->ne[0];
    GGML_ASSERT(k == ggml_get_op_params_i32(score, 0) && k <= HTS_CAP / 4);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    const int SB = max(64, ((ncols + 63) / 64 + 63) / 64 * 64), nch = (ncols + SB - 1) / SB, ns = nch * 64;
    const int32_t * rg = (const int32_t *) score->src[3]->data;
    ggml_cuda_pool_alloc<float>    samp(pool, (size_t) T * ns);
    ggml_cuda_pool_alloc<uint32_t> thr(pool, T);
    ggml_cuda_pool_alloc<int>      cnt(pool, T), flag(pool, T);
    ggml_cuda_pool_alloc<uint32_t> ck(pool, (size_t) T * HTS_CAP);
    ggml_cuda_pool_alloc<int>      cc(pool, (size_t) T * HTS_CAP);
    hon6_lif fa;
    fa.SB = SB; fa.nch = nch; fa.cap = HTS_CAP; fa.samp = samp.get();
    fa.mode = 1;
    hon6_li_run(ctx, score, fa);
    hon6_lif_thr<<<T, HTK_NT, 0, stream>>>(samp.get(), ns, rg, ncols, k, thr.get(), cnt.get());
    fa.mode = 2; fa.thr = thr.get(); fa.cnt = cnt.get(); fa.ck = ck.get(); fa.cc = cc.get();
    hon6_li_run(ctx, score, fa);
    int * dst_d = (int *) dst->data;
    hon6_lif_sel<<<T, HTK_NT, 0, stream>>>(ck.get(), cc.get(), cnt.get(), rg, ncols, k, dst_d, flag.get());
    if (getenv("HON6_LIF_DBG")) {
        std::vector<int> h(T), c(T); cudaStreamSynchronize(stream);
        cudaMemcpy(h.data(), flag.get(), T * 4, cudaMemcpyDeviceToHost); cudaMemcpy(c.data(), cnt.get(), T * 4, cudaMemcpyDeviceToHost);
        int f[4] = {0, 0, 0, 0}; long long sum = 0; int mx = 0; for (int i = 0; i < T; ++i) { f[h[i] & 3]++; sum += c[i]; mx = std::max(mx, c[i]); }
        fprintf(stderr, "hon6_lif: ncols=%d k=%d SB=%d，候选均 %lld 最多 %d，兜底 不足 %d 超容量 %d 并列 %d / %d 行\n", ncols, k, SB, sum / T, mx, f[1], f[2], f[3], T);
    }
    fa.mode = 3; fa.flag = flag.get();
    hon6_li_run(ctx, score, fa);
    hon6_topk_rows<<<T, HTK_NT, 0, stream>>>((const float *) score->data, dst_d, ncols, k, flag.get());
    hon6_lif_fix<<<T, 256, 0, stream>>>((const float *) score->data, dst_d, ncols, k, flag.get());
}

// ---------------- hon6：两遍 top-k。第一遍 12 位直方图定桶；第二遍输出大于桶的、桶内候选收进 LDS（≤ HTK2_CAP），
// 在 LDS 里按剩余 20 位（8/8/4）决出名次；并列按列号从小到大。桶太大时置标记，交给原内核（只处理被标记的行） ----------------
#define HTK2_CAP 6144
static __global__ void __launch_bounds__(HTK_NT) hon6_topk2(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k,
        int * __restrict__ flag) {
    __shared__ __attribute__((aligned(16))) uint32_t buf[HTK2_CAP * 2];   // 先当 4096 桶直方图，后当候选 key/列
    __shared__ int hist[256], sw[32];
    __shared__ int sB, sAbove, sOut, sNc;
    uint32_t * ck = buf; int * cc = (int *) (buf + HTK2_CAP);
    int * h12 = (int *) buf;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float * rs = src + (size_t) blockIdx.x * ncols;
    int * rd = dst + (size_t) blockIdx.x * k;
    for (int i = tid; i < 4096; i += HTK_NT) h12[i] = 0;
    if (tid == 0) { sOut = 0; sNc = 0; }
    __syncthreads();
    for (int c0 = 0; c0 < ncols; c0 += HTK_NT) {
        const int col = c0 + tid;
        const int b = col < ncols ? (int) (top_k_float_to_ordered(rs[col]) >> 20) : -1;
        const int b0 = __shfl(b, 0, 32);
        const uint64_t m = __ballot(b == b0);
        if (lane == 0 && b0 >= 0) atomicAdd(&h12[b0], __popcll(m));   // 同桶 lane 合并（并列值多时冲突少）
        if (b != b0 && b >= 0) atomicAdd(&h12[b], 1);
    }
    __syncthreads();
    // 从高到低找第 k 个所在桶：每线程 4 个桶（线程 tid 管 4095-4tid .. 4092-4tid）
    {
        int v[4], x = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { v[j] = h12[4095 - 4 * tid - j]; x += v[j]; }
        const int own = x;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
        if (lane == 31) sw[w] = x;
        __syncthreads();
        int base = 0;
        for (int i = 0; i < w; ++i) base += sw[i];
        int excl = base + x - own;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (excl < k && excl + v[j] >= k) { sB = 4095 - 4 * tid - j; sAbove = excl; }
            excl += v[j];
        }
    }
    __syncthreads();
    const uint32_t B = (uint32_t) sB;
    const int cntB = h12[B];
    int rank = k - sAbove;
    __syncthreads();
    if (cntB > HTK2_CAP) { if (tid == 0) flag[blockIdx.x] = 1; return; }
    if (tid == 0) flag[blockIdx.x] = 0;
    for (int col = tid; col < ncols; col += HTK_NT) {
        const uint32_t key = top_k_float_to_ordered(rs[col]), b = key >> 20;
        if (b > B) rd[atomicAdd(&sOut, 1)] = col;
        else if (b == B) { const int n = atomicAdd(&sNc, 1); ck[n] = key; cc[n] = col; }
    }
    __syncthreads();
    const int nc = sNc;
    uint32_t prefix = B << 20, pmask = 0xFFF00000u;
    const int shifts[3] = {12, 4, 0}, widths[3] = {8, 8, 4};
    for (int st = 0; st < 3; ++st) {
        const int sh = shifts[st];
        const uint32_t wm = (1u << widths[st]) - 1;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += HTK_NT) { const uint32_t key = ck[i]; if ((key & pmask) == prefix) atomicAdd(&hist[(key >> sh) & wm], 1); }
        __syncthreads();
        // 从高到低找第 rank 个（桶数 ≤ 256，单波串行扫描足够）
        if (tid == 0) {
            int acc = 0;
            for (int b = (int) wm; b >= 0; --b) { if (acc + hist[b] >= rank) { sB = b; sAbove = acc; break; } acc += hist[b]; }
        }
        __syncthreads();
        const uint32_t b2 = (uint32_t) sB;
        for (int i = tid; i < nc; i += HTK_NT) {
            const uint32_t key = ck[i];
            if ((key & pmask) == prefix && ((key >> sh) & wm) > b2) rd[atomicAdd(&sOut, 1)] = cc[i];
        }
        rank -= sAbove;
        prefix |= b2 << sh; pmask |= wm << sh;
        __syncthreads();
    }
    // prefix 即阈值：rank 个并列值按列号从小到大取
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < nc; i += HTK_NT) if (ck[i] == prefix) atomicAdd(&hist[0], 1);
    __syncthreads();
    if (hist[0] == rank) {
        for (int i = tid; i < nc; i += HTK_NT) if (ck[i] == prefix) rd[atomicAdd(&sOut, 1)] = cc[i];
        return;
    }
    int base = 0;
    for (int t0 = 0; t0 < ncols; t0 += HTK_NT) {
        const int col = t0 + tid;
        const bool is = col < ncols && top_k_float_to_ordered(rs[col]) == prefix;
        const uint64_t bal = __ballot(is);
        const int wcnt = __popcll(bal), wpre = __popcll(bal & ((1ull << lane) - 1));
        if (lane == 0) sw[w] = wcnt;
        __syncthreads();
        int pre = base;
        for (int i = 0; i < w; ++i) pre += sw[i];
        if (is && pre + wpre < rank) rd[k - rank + pre + wpre] = col;
        int tot = 0;
        for (int i = 0; i < HTK_NT / 32; ++i) tot += sw[i];
        base += tot;
        __syncthreads();
        if (base >= rank) break;
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    if (src0->op == GGML_OP_LIGHTNING_INDEXER && hon6_lif_ok(src0)) { hon6_lif_topk(ctx, src0, dst); return; }

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    static const bool hon6_tk = !getenv("HON6_TOPK") || atoi(getenv("HON6_TOPK")) != 0;
    if (hon6_tk && nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD && k <= ncols && ncols < (1 << 30)) {
        static const bool tk2 = getenv("HON6_TOPK2") && atoi(getenv("HON6_TOPK2")) != 0;   // 默认关：512K 实测更慢
        if (tk2 && ncols >= 2048) {
            ggml_cuda_pool_alloc<int> flag(pool, nrows);
            hon6_topk2<<<nrows, HTK_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, flag.get());
            hon6_topk_rows<<<nrows, HTK_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, flag.get());
            if (getenv("HON6_TOPK2_DBG")) {
                std::vector<int> h(nrows); cudaStreamSynchronize(stream); cudaMemcpy(h.data(), flag.get(), nrows * 4, cudaMemcpyDeviceToHost);
                int c = 0; for (int x : h) c += x; fprintf(stderr, "hon6_topk2: %d/%lld 行走兜底\n", c, (long long) nrows);
            }
            return;
        }
        static const bool ts = !getenv("HON6_TOPKS") || atoi(getenv("HON6_TOPKS")) != 0;   // 抽样定阈值（只读约 1.03 遍）
        if (ts && ncols >= 8 * HTS_SB && k <= HTS_CAP / 4) {
            ggml_cuda_pool_alloc<int> flag(pool, nrows);
            hon6_topk_s<<<nrows, HTK_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, flag.get());
            if (getenv("HON6_TOPKS_DBG")) {
                std::vector<int> h(nrows); cudaStreamSynchronize(stream); cudaMemcpy(h.data(), flag.get(), nrows * 4, cudaMemcpyDeviceToHost);
                int c[4] = {0, 0, 0, 0}; for (int x : h) c[x & 3]++;
                fprintf(stderr, "hon6_topk_s: ncols=%lld k=%lld，兜底 不足 %d 超容量 %d 并列 %d / %lld 行\n", (long long) ncols, (long long) k, c[1], c[2], c[3], (long long) nrows);
            }
            hon6_topk_rows<<<nrows, HTK_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, flag.get());
            return;
        }
        hon6_topk_rows<<<nrows, HTK_NT, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }
    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
