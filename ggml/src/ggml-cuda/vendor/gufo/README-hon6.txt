取自 gufo（MIT，版本见 ~/llama-q38/gufo.tgz），只用 prefill_quant_gemm 的量化直读 WMMA GEMM
kernels.hip.cpp 改动：RoutedF16GEMMKernel 读到块表项 < 0 时整块返回（hon6 在 GPU 上排块表，网格按上限发射）。
prefill_quant_gemm.hpp 改动：WKQuantA8BlockedWmmaGEMMKernel 加 splits 参数（split-K，blockIdx.z，原子累加）。
prefill_quant_gemm.hpp 改动：加路由模式 route_tiles/route_rows/w_expert_stride（MoE down）。
prefill_quant_gemm.hpp 改动：加路由模式 route_tiles/route_rows/w_expert_stride（MoE down）。
