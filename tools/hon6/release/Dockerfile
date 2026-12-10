# hon6 千问4 推理服务（AMD Ryzen AI Max+ 395 / gfx1151）
# 运行：docker run -d --device /dev/kfd --device /dev/dri --group-add video --group-add render \
#         --security-opt seccomp=unconfined -p 8080:8080 -v /path/to/models:/models hon6/qwen4:latest /models/model.gguf
FROM ubuntu:24.04
# 国内构建可加 --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG APT_MIRROR=
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://[a-z.]*ubuntu.com#http://$APT_MIRROR#g" /etc/apt/sources.list.d/ubuntu.sources; fi \
 && apt-get update && apt-get install -y --no-install-recommends libatomic1 curl && rm -rf /var/lib/apt/lists/*
# 构建前把预编译包解压到本目录，目录名改成 hon6-qwen4-gfx1151-linux-x64
COPY hon6-qwen4-gfx1151-linux-x64 /opt/hon6
ENV PORT=8080 NP=2 CTX=131072 UB=8192 HOST=0.0.0.0
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD curl -sf http://127.0.0.1:${PORT}/health || exit 1
ENTRYPOINT ["/opt/hon6/run-server.sh"]
