# syntax=docker/dockerfile:1
# 基础镜像为私有仓库镜像（x86_64, CUDA 12.4.0 devel, Ubuntu 22.04, onnxruntime 1.19.2, allinone）。
# 构建前需自行 docker login，见 docs/DEPLOY.md。
ARG BASE_IMAGE=crpi-ir2bwjxw652srtc2.cn-shanghai.personal.cr.aliyuncs.com/sto_vision/cuda:12.4.0-devel-ubuntu22.04-onnxruntime1.19.2-allinone-20260609
FROM ${BASE_IMAGE}

# 留空 = 不安装 openvino；镜像内 openvino 版本未知，运行时探测。
ARG OPENVINO_VERSION=

ENV QS_TENSORRT_ROOT=/opt/navidia/TensorRT-8.6.1.6 \
    QS_DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PATH="${QS_TENSORRT_ROOT}/bin:${PATH}" \
    LD_LIBRARY_PATH="${QS_TENSORRT_ROOT}/lib:${LD_LIBRARY_PATH}"

USER root
WORKDIR /opt/sto-quant-service

# 缺 pip 时才补装；不重装 onnxruntime
RUN python3 -m pip --version >/dev/null 2>&1 || \
    (apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*)

COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts
COPY web/dist ./web/dist
RUN python3 -m pip install --no-cache-dir . \
    && (python3 -c 'import onnxruntime' >/dev/null 2>&1 \
        && echo "onnxruntime 已存在，不重装" \
        || (echo "WARNING: 基础镜像缺少 onnxruntime，安装 onnxruntime-gpu==1.19.2" \
            && python3 -m pip install --no-cache-dir onnxruntime-gpu==1.19.2))

# OSS SDK（纯 Python）：缺失才安装，不影响已有依赖
RUN python3 -c 'import oss2' >/dev/null 2>&1 \
    && echo "oss2 已存在，不重装" \
    || python3 -m pip install --no-cache-dir oss2

# 仅当 import tensorrt 失败时安装随包 wheel；失败不阻断构建
RUN bash scripts/install_tensorrt_python.sh

# 可选：OpenVINO + NNCF（版本由构建参数指定；留空则依赖镜像自带）
RUN if [ -n "${OPENVINO_VERSION}" ]; then \
      python3 -m pip install --no-cache-dir "openvino==${OPENVINO_VERSION}" nncf; \
    else echo "OPENVINO_VERSION 为空，跳过 openvino 安装"; fi

RUN useradd --create-home --uid 10001 quant \
    && mkdir -p /data && chown -R quant:quant /data
USER quant
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status==200 else 1)"

ENTRYPOINT ["sto-quant-serve"]
