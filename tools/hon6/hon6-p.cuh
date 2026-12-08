// hon6：持久化融合内核 —— 一串可融合的阶段（超连接、矩阵乘、MoE）在一个内核里跑，阶段之间用网格屏障
// 所有块必须同时常驻（网格 = 常驻上限），否则屏障会死锁
#pragma once
#include "hon6-t.cuh"

namespace hon6 {

enum POpKind : int { PO_HC_DOWN = 1, PO_HC_UP, PO_MV, PO_ROUTE, PO_GU, PO_ACT, PO_DOWN };

struct POp {
    int op, nb;            // nb：虚拟块数（PO_HC_DOWN 为 nx*HC）
    int ia, ib;
    int64_t la, lb;
    float f;
    const void * p[10];
};
constexpr int PMAX_OP = 14, PMAX_MV = 3;
struct PArgs {
    int n_op;
    unsigned * bar;
    POp op[PMAX_OP];
    Mv3Group mg[PMAX_MV];
};

// 自复位网格屏障：先读代号，到齐后最后一个块清零计数并推进代号
__device__ __forceinline__ void grid_sync(unsigned * bar) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned g = __hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned a = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (a == gridDim.x - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == g) __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
}

#define PF_(i) ((const float *) o.p[i])
#define PU8_(i) ((const uint8_t *) o.p[i])

template <int T>
__global__ void __launch_bounds__(256) k_persist(const PArgs a) {
    for (int k = 0; k < a.n_op; ++k) {
        const POp & o = a.op[k];
        switch (o.op) {
            case PO_HC_DOWN: {   // p: res w_norm Wt lo4 rms_out；ia=nlo；la=rbytes；f=eps；nb = nx*HC
                const int nx = (o.ia + 8 * HC_RPW - 1) / (8 * HC_RPW);
                for (int vb = blockIdx.x; vb < o.nb; vb += gridDim.x) {
                    k5_hc_down_body<T>(PF_(0), PF_(1), PU8_(2), o.la, o.ia, (float *) o.p[3], (float *) o.p[4], o.f, vb % nx, vb / nx);
                    __syncthreads();
                }
            } break;
            case PO_HC_UP: {     // p: lo Wt res rms w_norm mixed mixed16 lo4 lo_out；la=rbytes；ia=nlo
                for (int vb = blockIdx.x; vb < o.nb; vb += gridDim.x) {
                    k3_hc_up_mix_body<T>(PF_(0), PU8_(1), o.la, PF_(2), PF_(3), PF_(4), (float *) o.p[5], (_Float16 *) o.p[6], PF_(7), (float *) o.p[8], o.ia, vb, o.nb);
                    __syncthreads();
                }
            } break;
            case PO_MV: {        // ia=mg 下标；ib=K；p: x x16
                const Mv3Group & g = a.mg[o.ia];
                for (int vb = blockIdx.x; vb < o.nb; vb += gridDim.x) {
                    mv_group_body<T>(g, PF_(0), (const _Float16 *) o.p[1], o.ib, vb);
                    __syncthreads();
                }
            } break;
            case PO_ROUTE:       // p: logits route gs us sg h16；ia=ff
                if (blockIdx.x == 0) k3_route_body<T>(PF_(0), (MoeRoute *) o.p[1], PF_(2), PF_(3), PF_(4), (_Float16 *) o.p[5], o.ia, 0);
                break;
            case PO_GU:          // p: rt Wg Wu x16 gu；la=rbytes；ia=ff
                k6_moe_gu_body<T, false>((const MoeRoute *) o.p[0], PU8_(1), PU8_(2), o.la, o.ia, (const _Float16 *) o.p[3], (float *) o.p[4], blockIdx.x, gridDim.x);
                break;
            case PO_ACT:         // p: rt gu h16；ia=ff
                k6_moe_act_body<T>((const MoeRoute *) o.p[0], PF_(1), o.ia, (_Float16 *) o.p[2], blockIdx.x, gridDim.x);
                break;
            case PO_DOWN:        // p: Wd rt h16 Wsh res inj；la=rbd；lb=rbs；ia=ff
                k3_moe_down_body<T>(PU8_(0), o.la, (const MoeRoute *) o.p[1], (const _Float16 *) o.p[2], o.ia, PU8_(3), o.lb, (float *) o.p[4], PF_(5), blockIdx.x, gridDim.x);
                break;
        }
        if (k + 1 < a.n_op) grid_sync(a.bar);
    }
}
#undef PF_
#undef PU8_

} // namespace hon6
