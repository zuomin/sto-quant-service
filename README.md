# sto-quant-service

模型**量化与转换**的 FastAPI 服务：

1. ONNX QDQ 量化（PTQ，ONNX Runtime）
2. TensorRT 引擎构建，含 TensorRT PTQ（INT8 校准）与显式量化（QDQ）模型
3. OpenVINO 转换（ONNX -> IR、FP16 压缩、可选 NNCF INT8 PTQ）

目标运行环境是私有基础镜像（x86_64、CUDA 12.4.0 devel、Ubuntu 22.04、onnxruntime 1.19.2，TensorRT 位于
`/opt/navidia/TensorRT-8.6.1.6`），见 [docs/DEPLOY.md](docs/DEPLOY.md)。设计取舍见
[docs/DESIGN.md](docs/DESIGN.md)。

## 架构

```
客户端 --HTTP(Bearer)--> FastAPI (app/main.py)
                          |- models / calibration-sets  内容寻址存储 (app/storage.py)
                          |- jobs  SQLite 任务表 (app/jobs/store.py)
                          `- JobManager (线程池 + GPU 信号量) --> Backend 插件 (app/backends/*)
                                                                 `- 子进程(独立进程组, 可取消/超时)
```

任务异步执行：`POST /jobs` 立即返回 202，轮询 `GET /jobs/{id}`，完成后下载产物。

## API（前缀 `/api/v1`，除 `/healthz` 外均需 `Authorization: Bearer <QS_API_TOKEN>`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 存活检查（免鉴权） |
| GET | `/api/v1/capabilities` | 环境能力（onnxruntime/TensorRT/OpenVINO/NNCF/GPU）与已注册任务类型 |
| POST | `/api/v1/models` | multipart 字段 `file` 上传 ONNX，或 JSON `{"server_path": "..."}`；按 sha256 去重 |
| GET | `/api/v1/models`、`/api/v1/models/{id}` | 列表 / 详情（inputs、outputs、opset、producer） |
| POST | `/api/v1/calibration-sets` | multipart zip（图片）或 JSON `{"server_path": "<目录>"}` |
| GET | `/api/v1/calibration-sets/{id}` | 详情 `{calibration_id, images, bytes}` |
| POST | `/api/v1/jobs` | `{type, model_id, calibration_id?, options}` -> 202 |
| GET | `/api/v1/jobs?status=&type=&limit=` | 任务列表 |
| GET | `/api/v1/jobs/{id}` | 状态、时间戳、options、result、error、error_reason |
| GET | `/api/v1/jobs/{id}/logs?tail=N` | 日志尾部（text/plain） |
| GET | `/api/v1/jobs/{id}/artifacts` | 产物列表（name/size/sha256） |
| GET | `/api/v1/jobs/{id}/artifacts/{name}` | 下载产物 |
| POST | `/api/v1/jobs/{id}/cancel` | 取消（运行中会杀整个进程组） |
| DELETE | `/api/v1/jobs/{id}` | 删除已结束任务及其工作目录 |

错误统一为 `{"error": "<中文说明>"}`；OpenAPI 文档在 `/docs`。

## 任务类型

| type | 说明 | 状态 |
| --- | --- | --- |
| `onnx_qdq_ptq` | ONNX Runtime 静态量化（QDQ） | 未实现（T2） |
| `tensorrt_build` | trtexec / Python API 构建引擎（FP32/FP16/显式 QDQ） | 未实现（T3） |
| `tensorrt_ptq` | TensorRT INT8 校准（PTQ） | 未实现（T3） |
| `openvino_convert` | ONNX -> IR，FP16 压缩 | 未实现（T4） |
| `openvino_ptq` | NNCF INT8 PTQ | 未实现（T4） |

**T1 阶段没有任何真实任务类型**。仅测试用的 `fake` / `fake_gpu`（设置 `QS_ENABLE_FAKE_BACKEND=1` 才注册）。

## 配置（环境变量）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `QS_API_TOKEN` | 无 | Bearer 令牌；未设置则启动失败，除非 `QS_ALLOW_NO_AUTH=1` |
| `QS_ALLOW_NO_AUTH` | 0 | 本地开发关闭鉴权 |
| `QS_DATA_DIR` | `./data` | 模型、校准集、任务目录、SQLite |
| `QS_TENSORRT_ROOT` | `/opt/navidia/TensorRT-8.6.1.6` | TensorRT 根目录（亦识别 `TENSORRT_ROOT`） |
| `QS_MAX_UPLOAD_MB` | 2048 | 单次上传上限（流式限制） |
| `QS_MAX_CONCURRENT_JOBS` | 2 | 同时运行的任务数 |
| `QS_MAX_GPU_JOBS` | 1 | 同时占用 GPU 的任务数 |
| `QS_JOB_TIMEOUT_SECONDS` | 7200 | 单任务总超时 |
| `QS_ALLOWED_MODEL_ROOTS` | 空 | 冒号分隔的服务器目录；仅这些目录下允许 `server_path` 注册（空 = 一律拒绝） |
| `QS_ENABLE_FAKE_BACKEND` | 0 | 注册测试用假后端 |
| `QS_HOST` / `QS_PORT` / `QS_LOG_LEVEL` | `0.0.0.0` / 8000 / info | 监听参数 |

## 快速开始

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
export QS_API_TOKEN=dev-token QS_DATA_DIR=./data
.venv/bin/sto-quant-serve &

H="Authorization: Bearer dev-token"
curl -s -H "$H" localhost:8000/api/v1/capabilities
curl -s -H "$H" -F file=@model.onnx localhost:8000/api/v1/models
curl -s -H "$H" -F file=@calib.zip localhost:8000/api/v1/calibration-sets
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d '{"type":"onnx_qdq_ptq","model_id":"<sha256>","calibration_id":"<id>","options":{}}'
curl -s -H "$H" localhost:8000/api/v1/jobs/<job_id>
curl -s -H "$H" "localhost:8000/api/v1/jobs/<job_id>/logs?tail=100"
```

开发：`.venv/bin/pytest -q`，`.venv/bin/ruff check .`。

## 验证状态

**已在 Mac（arm64、Python 3.10、无 NVIDIA GPU）验证**
- 全部 T1 核心：鉴权、上传/去重/大小限制、server_path 白名单、安全 zip 解压（含昆仑风格以 `/` 开头的条目）、
  任务生命周期（成功/失败/取消杀进程组/超时/重启恢复/并发上限/GPU 信号量）、日志、产物下载防穿越、
  capabilities 在组件缺失时不抛错。以上由 pytest + 假后端覆盖。
- `sto-quant-serve` 本地启动并响应 `/healthz`、`/api/v1/capabilities`。

**仅能在目标镜像中验证（本机未验证）**
- `docker build` 本身（私有镜像无法拉取，Dockerfile 未实际构建）。
- TensorRT（trtexec、Python wheel 安装脚本在真实 wheel 上的行为）、CUDA/GPU、`nvidia-smi` 探测的真实输出。
- 镜像内 OpenVINO / NNCF 的实际版本与可用性。
- 镜像内 `pip install .` 对已有 numpy/onnx 版本的影响。
- `scripts/install_tensorrt_python.sh` 仅在 Mac 上用空目录/不匹配 wheel 验证了「不失败」路径。
