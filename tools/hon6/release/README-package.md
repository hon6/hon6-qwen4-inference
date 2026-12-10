# hon6 千问4 推理 · 预编译包（AMD Ryzen AI Max+ 395 / gfx1151）

源码与文档：https://github.com/hon6/hon6-qwen4-inference

## 要求

- AMD Ryzen AI Max+ 395 / 390（显卡 gfx1151），Linux x86_64（Ubuntu 24.04 测过）
- 内核自带的 amdgpu 驱动即可，**不用另装 ROCm**（运行库已打包在 lib/）
- 当前用户在 `render`、`video` 组：`sudo usermod -aG render,video $USER` 后重新登录
- 建议 BIOS 显存设小（如 512M），用 GTT 动态分配；GTT 上限调大见源码 README

## 模型

千问4-35B-A3B 的 GGUF。推荐按源码 README 用 `tools/hon6/recipes/q4-dense4.txt` 自己量化；
unsloth 的 UD-Q4_K_XL、自己转的 Q8_0 也能直接用。

## 启动

```bash
./run-server.sh /path/to/qwen4-35b-a3b.gguf
# 默认：2 路、每路 128K 上下文、端口 8080
NP=4 CTX=65536 PORT=8093 ./run-server.sh model.gguf     # 4 路、每路 64K
```

OpenAI 接口：`http://127.0.0.1:8080/v1/chat/completions`；
Anthropic 接口（可接 Claude Code）：`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`。

关掉 hon6 投机生成、走原版 llama.cpp：`HON6_RT= ./run-server.sh model.gguf`（千问4-35B-A3B 以外的模型会自动退回）

## Docker

```bash
docker load -i hon6-qwen4-docker-v2026.12.10.tar.gz
docker run -d --device /dev/kfd --device /dev/dri \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined -p 8080:8080 -v /path/to/models:/models \
  hon6/qwen4:latest /models/qwen4-35b-a3b.gguf
```

## 其他工具

```bash
source env.sh
llama-bench -m model.gguf -ngl 99 -fa 1 -ub 8192 -b 8192 -p 4096 -n 0 -ot per_layer_token_embd.weight=CPU
```

## 内容

- bin/：llama-server、llama-bench、llama-cli、llama-quantize、llama-perplexity、hon6t 及 libhon6rt.so
- lib/：ROCm 运行库（TheRock 构建，仅 gfx1151 内核）
