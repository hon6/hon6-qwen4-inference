#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) { GGML_HIP_KPRO();
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) { GGML_HIP_KPRO();

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) { GGML_HIP_KPRO();

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

// ---------- hon6：4 头 × 128 维、K 为 f16 时的 WMMA 版 ----------
// 行 = token×4 头（16 行 = 4 个 token），列 = 键；每波 4 个 token，块 8 波 = 32 token，每轮 64 个键
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define HON6_LI_WMMA 1
#endif
typedef _Float16 hon6_li_v16h __attribute__((ext_vector_type(16)));
typedef float    hon6_li_v8f  __attribute__((ext_vector_type(8)));
#define HON6_LI_KCH 256

static __device__ __forceinline__ uint32_t hon6_li_ord(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U);
}

template <bool KF32, bool SWG = false, int NW = 8, int KCH = HON6_LI_KCH>   // NW：每块波数（每波 4 token，16 波 = 64 token 共读一份池键）；SWG：网格 x 走 token 块，同时运行的块共用同一段 K（L2 命中）
static __global__ void __launch_bounds__(32 * NW) hon6_li_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3, size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem3, int xm = 0, const int32_t * RG = nullptr,
        hon6_lif fa = hon6_lif{}) {
#ifdef HON6_LI_WMMA
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, l16 = lane & 15, hi = lane >> 4;
    const int s = blockIdx.z;
    const int bx = SWG ? blockIdx.y : blockIdx.x, by = SWG ? blockIdx.x : blockIdx.y;
    constexpr int TB = 4 * NW, NT = 32 * NW;
    const int t0 = by * TB + wave * 4;
    if (fa.mode == 3) {
        // 兜底：只算含被标记行的 token 块，写完整打分
        __shared__ int sAny;
        if (threadIdx.x == 0) sAny = 0;
        __syncthreads();
        if ((int) threadIdx.x < TB && by * TB + (int) threadIdx.x < n_batch && fa.flag[by * TB + threadIdx.x]) sAny = 1;
        __syncthreads();
        if (!sAny) return;
    }
    // A：本波 16 行（token t0 + l16/4，头 l16%4），8 段 × 16 维
    hon6_li_v16h a[8];
    {
        const int t = t0 + l16 / 4, h = l16 % 4;
        const float * qr = (const float *) ((const char *) Q + h * nbq1 + (int64_t) (t < n_batch ? t : n_batch - 1) * nbq2 + s * nbq3);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int e = 0; e < 16; e += 4) {
                const float4 v = *(const float4 *) (qr + ks * 16 + e);
                a[ks][e] = (_Float16) v.x; a[ks][e + 1] = (_Float16) v.y; a[ks][e + 2] = (_Float16) v.z; a[ks][e + 3] = (_Float16) v.w;
            }
        }
    }
    // 本 lane 输出的两个 token（u = 2*hi' ...）：元素 j 的行 = 2j+hi → token j/2，头 2(j%2)+hi
    float w[4][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int t = t0 + u;
        const float * wr = (const float *) ((const char *) W + (int64_t) (t < n_batch ? t : n_batch - 1) * nbw1 + s * nbw3);
        w[u][0] = wr[hi]; w[u][1] = wr[2 + hi];
    }
    const char * kb = K + s * nbk3;
    const int kv_end0 = min((int64_t) (bx + 1) * KCH, n_kv);
    constexpr int KP = 128 + 8;
    __shared__ _Float16 sK[64 * KP];
    __shared__ float sO[TB * 68];
    // 抽样模式（fa.mode 1）：块 bx 算第 bx*4.. 个抽样段，段 j 为列 [j*SB, j*SB+64)，写进 samp[t][j*64+c]
    const int nit = fa.mode == 1 ? 4 : KCH / 64;
    // 区间掩码：本线程两个输出行的 [lo, hi) 与循环无关，先读好
    int rlo[2] = {0, 0}, rhi[2] = {0, 0};
    if (SWG && RG) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = by * TB + ((threadIdx.x + NT * i) >> 4);
            if (t < n_batch) {
                const int32_t * rr = (const int32_t *) ((const char *) RG + (int64_t) t * nbm1 + (s % nem3) * nbm3);
                rlo[i] = rr[0]; rhi[i] = rr[1];
            }
        }
    }
    for (int it = 0; it < nit; ++it) {
        const int k0 = fa.mode == 1 ? (bx * 4 + it) * fa.SB : bx * KCH + it * 64;
        const int kv_end = fa.mode == 1 ? (int) min((int64_t) k0 + 64, n_kv) : kv_end0;
        if (k0 >= kv_end) break;
        __syncthreads();
        // 64 键 × 128 维 → f16 进 LDS：每线程 4 次 × 8 维
#pragma unroll
        for (int i = 0; i < 1024 / NT; ++i) {
            const int idx = threadIdx.x + NT * i, r = idx >> 4, c8 = (idx & 15) * 8;
            const int key = (xm & 4) ? r : min(k0 + r, (int) n_kv - 1);   // 消融 4：只读同一段 K
            const char * kr = kb + (int64_t) key * nbk2;
            _Float16 h[8];
            if constexpr (KF32) {
                const float4 v0 = *(const float4 *) ((const float *) kr + c8), v1 = *(const float4 *) ((const float *) kr + c8 + 4);
                h[0] = (_Float16) v0.x; h[1] = (_Float16) v0.y; h[2] = (_Float16) v0.z; h[3] = (_Float16) v0.w;
                h[4] = (_Float16) v1.x; h[5] = (_Float16) v1.y; h[6] = (_Float16) v1.z; h[7] = (_Float16) v1.w;
                *(uint4 *) (sK + r * KP + c8) = *(const uint4 *) h;
            } else {
                *(uint4 *) (sK + r * KP + c8) = *(const uint4 *) ((const _Float16 *) kr + c8);
            }
        }
        __syncthreads();
        hon6_li_v8f c[4];
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            c[ct] = hon6_li_v8f{0, 0, 0, 0, 0, 0, 0, 0};
            if (xm & 32) continue;   // 消融 32：不算 WMMA
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const hon6_li_v16h b = *(const hon6_li_v16h *) (sK + (ct * 16 + l16) * KP + ks * 16);
                c[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[ks], b, c[ct]);
            }
        }
        if (SWG && !(xm & 8)) {
            // 打分先进 LDS（32 token × 64 键），再按行连续读掩码、float4 写出
#pragma unroll
            for (int ct = 0; ct < 4; ++ct)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float sc = fmaxf(c[ct][2 * u], 0.f) * w[u][0] + fmaxf(c[ct][2 * u + 1], 0.f) * w[u][1];
                    sc += __shfl_xor(sc, 16, 32);
                    if (hi == (u & 1)) sO[(wave * 4 + u) * 68 + ct * 16 + l16] = sc;
                }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = threadIdx.x + NT * i, tl = idx >> 4, k4 = (idx & 15) * 4;
                const int t = by * TB + tl, key = k0 + k4;
                if (t < n_batch && RG && (fa.mode == 1 || key < kv_end)) {
                    // 区间掩码：[lo, hi) 内加 0，其余 -inf
                    const int lo = rlo[i], hi = rhi[i];
                    const float * so = sO + tl * 68 + k4;
                    float o[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) o[e] = (key + e >= lo && key + e < hi && key + e < kv_end) ? so[e] + 0.f : -INFINITY;
                    if (fa.mode == 1) {
                        *(float4 *) (fa.samp + (int64_t) t * fa.nch * 64 + (bx * 4 + it) * 64 + k4) = make_float4(o[0], o[1], o[2], o[3]);
                    } else if (fa.mode == 2) {
                        // 收候选：只收可见且 ≥ 本行阈值的（键值, 列号）
                        const uint32_t th = fa.thr[t];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            if (!(o[e] > -INFINITY)) continue;
                            const uint32_t u = hon6_li_ord(o[e]);
                            if (u < th) continue;
                            const int n = atomicAdd(fa.cnt + t, 1);
                            if (n < fa.cap) { fa.ck[(int64_t) t * fa.cap + n] = u; fa.cc[(int64_t) t * fa.cap + n] = key + e; }
                        }
                    } else if (!(xm & 16)) {   // 消融 16：不写出
                        float * dr = (float *) ((char *) dst + (int64_t) t * nb1 + s * nb3) + key;
                        if (key + 4 <= kv_end && ((((uintptr_t) dr) & 15) == 0)) *(float4 *) dr = make_float4(o[0], o[1], o[2], o[3]);
                        else for (int e = 0; e < 4 && key + e < kv_end; ++e) dr[e] = o[e];
                    }
                } else if (t < n_batch && key < kv_end) {
                    const half * mr = (const half *) ((const char *) M + (int64_t) t * nbm1 + (s % nem3) * nbm3) + key;
                    float * dr = (float *) ((char *) dst + (int64_t) t * nb1 + s * nb3) + key;
                    const float * so = sO + tl * 68 + k4;
                    if (key + 4 <= kv_end && ((((uintptr_t) mr) & 7) == 0) && ((((uintptr_t) dr) & 15) == 0)) {
                        const uint2 mm = *(const uint2 *) mr;
                        const half2 m01 = *(const half2 *) &mm.x, m23 = *(const half2 *) &mm.y;
                        *(float4 *) dr = make_float4(so[0] + __low2float(m01), so[1] + __high2float(m01), so[2] + __low2float(m23), so[3] + __high2float(m23));
                    } else {
                        for (int e = 0; e < 4 && key + e < kv_end; ++e) dr[e] = so[e] + __half2float(mr[e]);
                    }
                }
            }
        } else {
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            const int key = k0 + ct * 16 + l16;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float sc = fmaxf(c[ct][2 * u], 0.f) * w[u][0] + fmaxf(c[ct][2 * u + 1], 0.f) * w[u][1];
                sc += __shfl_xor(sc, 16, 32);
                const int t = t0 + u;
                if (hi == (u & 1) && key < kv_end && t < n_batch) {
                    float mv;
                    if (RG) { const int32_t * rr = (const int32_t *) ((const char *) RG + (int64_t) t * nbm1 + (s % nem3) * nbm3); mv = (key >= rr[0] && key < rr[1]) ? 0.f : -INFINITY; }
                    else mv = __half2float(((const half *) ((const char *) M + (int64_t) t * nbm1 + (s % nem3) * nbm3))[key]);
                    ((float *) ((char *) dst + (int64_t) t * nb1 + s * nb3))[key] = sc + mv;
                }
            }
        }
        }
    }
#endif
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

static __global__ void hon6_li_k_to_h(const float * __restrict__ k, half * __restrict__ o, int n_kv, int64_t sk) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // 每线程 4 个
    if (i * 4 >= (int64_t) n_kv * 128) return;
    const int64_t key = (i * 4) / 128, d = (i * 4) % 128;
    const float4 v = *(const float4 *) (k + key * sk + d);
    half2 * op = (half2 *) (o + key * 128 + d);
    op[0] = __floats2half2_rn(v.x, v.y); op[1] = __floats2half2_rn(v.z, v.w);
}

static __global__ void hon6_li_rng_expand(const int32_t * __restrict__ rg, half * __restrict__ m, const int n_kv) {
    const int key = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (key >= n_kv) return;
    const int lo = rg[2 * row], hi = rg[2 * row + 1];
    m[(int64_t) row * n_kv + key] = (key >= lo && key < hi) ? __float2half(0.f) : __float2half(-INFINITY);
}

static void hon6_li_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const hon6_lif * fa) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);
    const bool rng = m->type == GGML_TYPE_I32;
    {
        // 区间掩码只有 hon6_li_wmma 原生支持；其他内核先在 GPU 上展开成 f16 掩码再走原路径
        const int n_batch = q->ne[2], n_kv = k->ne[2];
        const bool wmma_ok = q->ne[0] == 128 && q->ne[1] == 4 && n_batch >= 32 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) &&
                             GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) && (!getenv("HON6_LIW") || atoi(getenv("HON6_LIW")) != 0);
        if (rng && !wmma_ok) {
            ggml_tensor m2 = *m;
            m2.type = GGML_TYPE_F16; m2.ne[0] = n_kv;
            m2.nb[0] = sizeof(half); m2.nb[1] = m2.nb[0] * m2.ne[0]; m2.nb[2] = m2.nb[1] * m2.ne[1]; m2.nb[3] = m2.nb[2] * m2.ne[2];
            const int64_t nrow = m->ne[1] * m->ne[2] * m->ne[3];
            ggml_cuda_pool_alloc<half> tmp(ctx.pool(), (size_t) nrow * n_kv);
            hon6_li_rng_expand<<<dim3((n_kv + 255) / 256, (unsigned) nrow), 256, 0, ctx.stream()>>>((const int32_t *) m->data, tmp.get(), n_kv);
            m2.data = tmp.get();
            ggml_tensor d2 = *dst; d2.src[3] = &m2;
            hon6_li_impl(ctx, &d2, fa);
            return;
        }
    }

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    const int32_t * rg_d = rng ? (const int32_t *) m->data : nullptr;

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 32 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) && GGML_CUDA_CC_IS_RDNA3(cc) &&
               (!getenv("HON6_LIW") || atoi(getenv("HON6_LIW")) != 0)) {
        static const bool swg = !getenv("HON6_LI_SW") || atoi(getenv("HON6_LI_SW")) != 0;
        dim3 grid((n_kv + HON6_LI_KCH - 1) / HON6_LI_KCH, (n_batch + 31) / 32, n_stream);
        // 长上下文：池键先转一份 f16（读量减半，每个 token 块都要扫全部池键），走 f16 网格交换版（HON6_LI_H16=0 关）
        static const bool kh16 = !getenv("HON6_LI_H16") || atoi(getenv("HON6_LI_H16")) != 0;
        if (!fa && swg && kh16 && k->type == GGML_TYPE_F32 && n_kv >= 8192 && n_stream == 1) {
            ggml_cuda_pool_alloc<half> k16(ctx.pool(), (size_t) n_kv * 128);
            hon6_li_k_to_h<<<(n_kv * 128 / 4 + 255) / 256, 256, 0, ctx.stream()>>>((const float *) k_d, k16.get(), n_kv, (int64_t) (nbk2 / 4));
            static const int li_nw = getenv("HON6_LI_NW") ? atoi(getenv("HON6_LI_NW")) : 8;
            static const int li_xm = getenv("HON6_LI_XM") ? atoi(getenv("HON6_LI_XM")) : 0;
            static const int li_kch = getenv("HON6_LI_KCH") ? atoi(getenv("HON6_LI_KCH")) : 1024;   // 每块 1024 键：Q 重读次数降到 1/4，128K 索引器 -31%
            const dim3 g2((n_batch + 4 * li_nw - 1) / (4 * li_nw), (n_kv + li_kch - 1) / li_kch, grid.z);
#define HON6_LI_K16(KC) hon6_li_wmma<false, true, 8, KC><<<g2, 256, 0, ctx.stream()>>>(q_d, (const char *) k16.get(), w_d, m_d, dst_d, n_batch, n_kv, \
                nb1, nb3, nbq1, nbq2, nbq3, (size_t) 128 * sizeof(half), 0, nbw1, nbw3, nbm1, nbm3, nem3, li_xm, rg_d)
            if (li_kch == 512) HON6_LI_K16(512);
            else if (li_kch == 1024) HON6_LI_K16(1024);
            else if (li_kch == 2048) HON6_LI_K16(2048);
            else if (li_nw == 16) hon6_li_wmma<false, true, 16><<<g2, 512, 0, ctx.stream()>>>(q_d, (const char *) k16.get(), w_d, m_d, dst_d, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, (size_t) 128 * sizeof(half), 0, nbw1, nbw3, nbm1, nbm3, nem3, li_xm, rg_d);
            else hon6_li_wmma<false, true><<<g2, 256, 0, ctx.stream()>>>(q_d, (const char *) k16.get(), w_d, m_d, dst_d, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, (size_t) 128 * sizeof(half), 0, nbw1, nbw3, nbm1, nbm3, nem3, li_xm, rg_d);
        } else
        if (fa || (swg && k->type == GGML_TYPE_F32)) {
            const dim3 g2(grid.y, fa && fa->mode == 1 ? (fa->nch + 3) / 4 : grid.x, grid.z);
            static const int li_xm = getenv("HON6_LI_XM") ? atoi(getenv("HON6_LI_XM")) : 0;
            hon6_li_wmma<true, true><<<g2, 256, 0, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, fa ? 0 : li_xm, rg_d, fa ? *fa : hon6_lif{});
        } else if (k->type == GGML_TYPE_F32) hon6_li_wmma<true><<<grid, 256, 0, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, 0, rg_d);
        else hon6_li_wmma<false><<<grid, 256, 0, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, 0, rg_d);
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

// 融合条件：qwen4exp 标了选前 k 个数、区间掩码、wmma 网格交换路径、单流、池够长
bool hon6_lif_ok(const ggml_tensor * score) {
    static const bool on = getenv("HON6_LIF") && atoi(getenv("HON6_LIF")) != 0;   // 默认关：128K 实测慢 0.5%（索引器算力受限，候选原子加拖慢）
    static const bool swg = !getenv("HON6_LI_SW") || atoi(getenv("HON6_LI_SW")) != 0;
    static const int lif_min = getenv("HON6_LIF_MIN") ? atoi(getenv("HON6_LIF_MIN")) : 32768;   // 池数门槛
    if (!on || !swg || score->op != GGML_OP_LIGHTNING_INDEXER) return false;
    const int32_t kk = ggml_get_op_params_i32(score, 0);
    const ggml_tensor * q = score->src[0], * k = score->src[1], * m = score->src[3];
    return kk > 0 && kk <= 1024 && m->type == GGML_TYPE_I32 && k->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 &&
           q->ne[2] >= 32 && q->ne[3] == 1 && k->ne[2] >= lif_min && GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
           (!getenv("HON6_LIW") || atoi(getenv("HON6_LIW")) != 0);
}

void hon6_li_run(ggml_backend_cuda_context & ctx, const ggml_tensor * score, const hon6_lif & fa) {
    hon6_li_impl(ctx, const_cast<ggml_tensor *>(score), &fa);
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (hon6_lif_ok(dst)) return;   // 融合：交给选前 k 算子里一起做
    hon6_li_impl(ctx, dst, nullptr);
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
