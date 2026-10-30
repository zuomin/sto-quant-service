# 部署说明

> 基础镜像是 **x86_64**，在 Apple Silicon 上无法运行其中的 GPU 工作负载（无 NVIDIA GPU，TensorRT 不可用）；
> 即使通过模拟拉起容器，也只能验证 API 层。真实构建与 GPU 验证请在 x86_64 + NVIDIA 驱动（支持 CUDA 12.4）的主机上进行。

## 1. 登录私有仓库
镜像在私有仓库，需自行登录（本项目不保存任何凭据）：

```bash
docker login --username=<你的阿里云账号> crpi-ir2bwjxw652srtc2.cn-shanghai.personal.cr.aliyuncs.com
```

## 2. 构建

```bash
# 默认：沿用镜像内已有的 OpenVINO（版本未知，运行时探测）
docker build -t sto-quant-service:dev .

# 指定基础镜像 tag 或安装特定 OpenVINO（会同时 pip 安装 nncf）
docker build -t sto-quant-service:dev \
  --build-arg BASE_IMAGE=crpi-ir2bwjxw652srtc2.cn-shanghai.personal.cr.aliyuncs.com/sto_vision/cuda:12.4.0-devel-ubuntu22.04-onnxruntime1.19.2-allinone-20260609 \
  --build-arg OPENVINO_VERSION=2024.4.0 .
```

固定 OpenVINO 版本：`--build-arg OPENVINO_VERSION=2025.2.0`（同时 `pip install nncf`，NNCF 版本需与 OpenVINO 配套，
必要时手动 `pip install nncf==<对应版本>`）。查看镜像里已有的版本：

```bash
docker run --rm <镜像> python3 -c "import openvino; print(openvino.get_version())"
```

服务运行时也会在 `capabilities.environment.openvino` 给出 `version`、`api`（modern/legacy/none）、`devices`、`nncf_version`；
2023.1 以前的版本走 legacy（需要 `openvino-dev` 提供 `openvino.tools.mo`），更老或缺失时 OpenVINO 任务会明确报错。

构建时只补装缺失的东西：不重装 onnxruntime；仅当 `import tensorrt` 失败时才从
`$QS_TENSORRT_ROOT/python/` 安装匹配 cp 标签的 wheel（`scripts/install_tensorrt_python.sh`，
找不到只警告，不会使构建失败）。

## 3. 运行

```bash
docker run -d --name quant --gpus all -p 8000:8000 \
  -e QS_API_TOKEN='<强随机令牌>' \
  -e QS_ALLOWED_MODEL_ROOTS=/models \
  -v /srv/quant/data:/data \
  -v /srv/models:/models:ro \
  sto-quant-service:dev
```

预期路径：

| 路径 | 用途 |
| --- | --- |
| `/data` | `QS_DATA_DIR`：models/、calibration/、jobs/、jobs.sqlite3（挂卷以持久化；容器用户 uid 10001 需可写） |
| `/models` | 可选，配合 `QS_ALLOWED_MODEL_ROOTS` 允许 `server_path` 注册 |
| `/opt/navidia/TensorRT-8.6.1.6` | TensorRT（路径含 navidia 为镜像原样；可用 `QS_TENSORRT_ROOT` 覆盖） |

## 3.1 OSS / 直链输入（可选）

镜像已 `pip install oss2`（纯 Python）。启用 OSS 下载需在运行时提供**服务端**凭证：

```bash
docker run ... \
  -e QS_OSS_ACCESS_KEY_ID='<RAM 子账号 AK>' -e QS_OSS_ACCESS_KEY_SECRET='<SK>' \
  -e QS_OSS_ENDPOINT=oss-cn-shanghai.aliyuncs.com \
  -e QS_OSS_ALLOWED_BUCKETS=my-bucket \
  sto-quant-service:dev
```

- 使用 **STS 临时凭证**时再设 `QS_OSS_SECURITY_TOKEN`（服务不会自动刷新，临时凭证到期后需重启/重新注入）。
- 建议用**只读 RAM 子账号**，最小权限：`oss:GetObject`（下载对象）与 `oss:ListObjects`（校准集前缀列举，
  仅用前缀时需要），并把资源限定到具体 bucket/前缀；同时设置 `QS_OSS_ALLOWED_BUCKETS`。
- 直链（预签名 URL）本身就是密钥：持有者在有效期内可读取对象。不要写入脚本仓库/工单/聊天，设置较短有效期。
  服务端不会记录、存储或返回签名查询串，只保存 `scheme://host/path`。
- 直链只允许 `https` + `QS_ALLOWED_DOWNLOAD_HOSTS`（默认 `*.aliyuncs.com`）；容器需能出网访问 OSS。
  解析到内网地址的主机会被拒绝（内网 OSS endpoint 若需使用，请通过 `QS_OSS_ENDPOINT` + 凭证方式而非直链）。
- 下载大小受 `QS_MAX_UPLOAD_MB` 限制；`/data/tmp` 需有足够空间容纳在途下载。

## 4. 验证

```bash
curl -s localhost:8000/healthz
curl -s -H "Authorization: Bearer $TOKEN" localhost:8000/api/v1/capabilities | python3 -m json.tool
```

在 `capabilities` 中确认：
- `environment.onnxruntime.version` 为 1.19.2，`providers` 含 `CUDAExecutionProvider`（有 GPU 时）
- `environment.tensorrt.root_exists` 为 true，`trtexec` 非空；`python_version` 非空表示 Python 绑定可导入
- `environment.openvino.version` 是镜像里实际的 OpenVINO 版本（null = 未安装），`nncf` 是否可用
- `environment.gpu` 列出 GPU（null = 没有 `nvidia-smi`，检查 `--gpus all` 与驱动）

调参：`QS_MAX_CONCURRENT_JOBS`、`QS_MAX_GPU_JOBS`（显存紧张时保持 1）、`QS_JOB_TIMEOUT_SECONDS`、`QS_MAX_UPLOAD_MB`。
