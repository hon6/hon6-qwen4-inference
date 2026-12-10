# source env.sh 后可直接运行 bin/ 里的 llama-bench、llama-quantize 等工具
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LD_LIBRARY_PATH="$D/bin:$D/lib:$D/lib/rocm_sysdeps/lib:$D/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCBLAS_TENSILE_LIBPATH="$D/lib/rocblas/library" HIPBLASLT_TENSILE_LIBPATH="$D/lib/hipblaslt/library"
export PATH="$D/bin:$PATH"
