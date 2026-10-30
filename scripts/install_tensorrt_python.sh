#!/usr/bin/env bash
# 幂等：仅当 `import tensorrt` 失败时，从 $QS_TENSORRT_ROOT/python/ 安装匹配当前解释器 cp 标签的 wheel。
# 找不到匹配 wheel 或安装失败只打印警告，绝不让构建失败（始终 exit 0）。
set -u
ROOT="${QS_TENSORRT_ROOT:-${TENSORRT_ROOT:-/opt/navidia/TensorRT-8.6.1.6}}"
PY="${PYTHON:-python3}"

if "$PY" -c 'import tensorrt' >/dev/null 2>&1; then
  echo "[trt-py] tensorrt 已可导入，跳过安装"
  exit 0
fi
if [ ! -d "$ROOT/python" ]; then
  echo "[trt-py] WARNING: $ROOT/python 不存在，跳过 TensorRT Python 安装"
  exit 0
fi
TAG="$("$PY" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
# 只匹配主包 tensorrt-*（不含 tensorrt_lean/tensorrt_dispatch），按文件名排序取第一个
WHEEL="$(ls "$ROOT"/python/tensorrt-*-"$TAG"-*.whl 2>/dev/null | sort | head -n1 || true)"
if [ -z "$WHEEL" ]; then
  echo "[trt-py] WARNING: 在 $ROOT/python 中没有匹配 $TAG 的 tensorrt wheel，跳过"
  exit 0
fi
echo "[trt-py] 安装 $WHEEL"
if ! "$PY" -m pip install --no-cache-dir "$WHEEL"; then
  echo "[trt-py] WARNING: 安装 $WHEEL 失败，TensorRT Python 绑定不可用（trtexec 仍可用）"
fi
exit 0
