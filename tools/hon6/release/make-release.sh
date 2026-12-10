#!/bin/bash
# 打预编译包：build-hon6 的产物 + ROCm 运行库（仅 gfx1151）→ dist/hon6-qwen4-<版本>-gfx1151-linux-x64.tar.gz
# 用法：ROCM_LIB=/path/to/_rocm_sdk_devel/lib tools/hon6/release/make-release.sh v2026.12.10
set -e
V=${1:?版本号}; ROOT=$(cd "$(dirname "$0")/../../.." && pwd); BIN=$ROOT/build-hon6/bin; R=${ROCM_LIB:?设置 ROCM_LIB}
P=hon6-qwen4-$V-gfx1151-linux-x64; OUT=$ROOT/dist; rm -rf "$OUT/$P"; mkdir -p "$OUT/$P/bin" "$OUT/$P/lib"
for b in llama-server llama-bench llama-cli llama-quantize llama-perplexity hon6t; do cp -L "$BIN/$b" "$OUT/$P/bin/"; done
cp -a "$BIN"/*.so* "$OUT/$P/bin/"
export LD_LIBRARY_PATH=$BIN:$R
for f in $(ldd "$BIN/llama-server" "$BIN/libhon6rt.so" "$BIN/libggml-hip.so.1" | grep '=>' | awk '{print $3}' | sort -u | grep "^$R"); do
  rel=${f#$R/}; mkdir -p "$OUT/$P/lib/$(dirname "$rel")"; cp -L "$f" "$OUT/$P/lib/$rel"; done
mkdir -p "$OUT/$P/lib/rocblas" "$OUT/$P/lib/hipblaslt"
cp -a "$R/rocblas/library" "$OUT/$P/lib/rocblas/"; cp -a "$R/hipblaslt/library" "$OUT/$P/lib/hipblaslt/"
( cd "$OUT/$P/bin" && for f in *; do readelf -d "$f" 2>/dev/null | grep -qE 'RUNPATH|RPATH' && patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "$f"; done ) || true
D=$(dirname "$0"); cp "$D/run-server.sh" "$D/env.sh" "$OUT/$P/"; cp "$D/README-package.md" "$OUT/$P/README.md"; chmod +x "$OUT/$P/run-server.sh"
tar -C "$OUT" -czf "$OUT/$P.tar.gz" "$P"; ls -la "$OUT/$P.tar.gz"
