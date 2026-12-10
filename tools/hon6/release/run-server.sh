#!/bin/bash
# hon6 千问4 推理服务（AMD Ryzen AI Max+ 395 / gfx1151）
# 用法：./run-server.sh 模型.gguf [额外的 llama-server 参数...]
# 环境变量：PORT（默认 8080）、NP 路数（默认 2）、CTX 每路上下文（默认 131072）、UB 每批读入（默认 8192）
set -e
D=$(cd "$(dirname "$0")" && pwd)
M=${1:?用法：$0 模型.gguf [其他参数]}; shift
export LD_LIBRARY_PATH="$D/bin:$D/lib:$D/lib/rocm_sysdeps/lib:$D/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCBLAS_TENSILE_LIBPATH="$D/lib/rocblas/library"
export HIPBLASLT_TENSILE_LIBPATH="$D/lib/hipblaslt/library"
export HON6_RT="${HON6_RT-$D/bin/libhon6rt.so}" HON6_MTP_TAIL=${HON6_MTP_TAIL:-256}
NP=${NP:-2}; CTX=${CTX:-131072}; UB=${UB:-8192}
exec "$D/bin/llama-server" -m "$M" -ngl 99 -c $((CTX * NP)) --parallel $NP --no-kv-unified -fa on --jinja \
  -ctk f16 -ctv f16 -b $UB -ub $UB -ot per_layer_token_embd.weight=CPU \
  --host ${HOST:-0.0.0.0} --port ${PORT:-8080} "$@"
