取自 gufo v0.40.0（MIT，github.com/gufo-org/gufo，commit 37f2000），千问4-35B-A3B 专用 ROCm 内核。
hon6 只用其中的路由专家矩阵乘（RoutedCompact / RoutedF16Gemm / RoutedGatedF16Gemm）。
kernels.hip.cpp 改动：Routed*GEMMKernel 读到块表项 < 0 时整块返回（hon6 在 GPU 上排块表，网格按上限发射）。
