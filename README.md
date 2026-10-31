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
| POST | `/api/v1/models` | multipart 字段 `file` 上传 ONNX，或 JSON `{"source": ...}`（见「输入来源」；`server_path` 为 local 的别名）；按 sha256 去重 |
| GET | `/api/v1/models`、`/api/v1/models/{id}` | 列表 / 详情（status、source、inputs、outputs、opset、producer） |
| DELETE | `/api/v1/models/{id}` | 取消下载 / 删除下载记录（已入库的 sha256 模型不可删，409） |
| POST | `/api/v1/calibration-sets` | multipart zip（图片）或 JSON `{"source": ...}` |
| GET | `/api/v1/calibration-sets`、`/api/v1/calibration-sets/{id}` | 列表 / 详情 `{calibration_id, status, images, bytes, source, error?}` |
| DELETE | `/api/v1/calibration-sets/{id}` | 取消下载 / 删除失败记录（已就绪的不可删，409） |
| POST | `/api/v1/jobs` | `{type, model_id, calibration_id?, options}` -> 202；模型/校准集未就绪 -> 409 |
| GET | `/api/v1/jobs?status=&type=&limit=` | 任务列表 |
| GET | `/api/v1/jobs/{id}` | 状态、时间戳、options、result、error、error_reason |
| GET | `/api/v1/jobs/{id}/logs?tail=N` | 日志尾部（text/plain） |
| GET | `/api/v1/jobs/{id}/artifacts` | 产物列表（name/size/sha256） |
| GET | `/api/v1/jobs/{id}/artifacts/{name}` | 下载产物 |
| POST | `/api/v1/jobs/{id}/cancel` | 取消（运行中会杀整个进程组） |
| DELETE | `/api/v1/jobs/{id}` | 删除已结束任务及其工作目录 |

错误统一为 `{"error": "<中文说明>"}`；OpenAPI 文档在 `/docs`。

## 输入来源（`source`）

模型与校准集的 POST 除 multipart 上传外，还接受 JSON `{"source": ...}`，三种形式：

| 形式 | 示例 | 说明 |
| --- | --- | --- |
| 本地路径 | `{"type":"local","path":"/models/a.onnx"}` | 必须在 `QS_ALLOWED_MODEL_ROOTS` 内；校准集可为图片目录或 `.zip`。**同步**，201/200 |
| OSS bucket + object | `{"type":"oss","bucket":"my-bucket","object":"models/a.onnx"}` | 用**服务端**配置的凭证经 `oss2` 下载；可选 `endpoint`/`region`；**异步**，202 |
| 直链 | `{"type":"url","url":"https://my-bucket.oss-cn-shanghai.aliyuncs.com/models/a.onnx?..."}` | 通常是预签名链接；**异步**，202 |

字符串简写（自动识别）：`"oss://bucket/key"`、`"https://..."`、`"/abs/path"`；其它写法返回 400 并列出三种形式。
`server_path` 等价于 `{"source":{"type":"local","path":...}}`（二者不能同时给）。**请求体里不接受任何凭证**
（多余字段一律 400）；OSS 凭证只来自服务端环境变量。

```bash
H='Authorization: Bearer '"$QS_API_TOKEN"
# 1) 本地路径
curl -H "$H" -H 'Content-Type: application/json' localhost:8000/api/v1/models \
  -d '{"source": {"type": "local", "path": "/models/yolo.onnx"}}'
# 2) OSS（bucket + object），或简写 "oss://my-bucket/models/yolo.onnx"
curl -H "$H" -H 'Content-Type: application/json' localhost:8000/api/v1/models \
  -d '{"source": {"type": "oss", "bucket": "my-bucket", "object": "models/yolo.onnx"}}'
# 3) 直链（占位示例，签名参数勿写入脚本/日志）
curl -H "$H" -H 'Content-Type: application/json' localhost:8000/api/v1/models \
  -d '{"source": "https://my-bucket.oss-cn-shanghai.aliyuncs.com/models/yolo.onnx?Expires=...&OSSAccessKeyId=...&Signature=..."}'
# 校准集：OSS 前缀（object 以 / 结尾）或 .zip 对象
curl -H "$H" -H 'Content-Type: application/json' localhost:8000/api/v1/calibration-sets \
  -d '{"source": {"type": "oss", "bucket": "my-bucket", "object": "calib/coco/", "max_objects": 500}}'
```

异步响应与轮询（远端来源）：

```jsonc
// POST -> 202
{"id": "3f9c...(32 hex)", "status": "downloading",
 "source": {"type": "oss", "bucket": "my-bucket", "object": "models/yolo.onnx", "host": "oss-cn-shanghai.aliyuncs.com"}}
// GET /api/v1/models/3f9c... -> status: downloading | ready | failed
{"id": "3f9c...", "status": "ready", "model_id": "<sha256>", "sha256": "<sha256>", "size": 12345678,
 "duplicate_of": null, "inputs": [...], "outputs": [...], "opset": 13, "producer": "pytorch",
 "original_name": "yolo.onnx", "source": {...}}
// 失败: {"id": "...", "status": "failed", "error": "OSS 对象不存在", "source": {...}}
```

- **模型 id**：上传/本地来源（同步）与以前完全一致，`model_id` = `id` = sha256。异步下载在完成前 sha256 未知，
  先返回随机 `id`（uuid）；就绪后记录里出现 `model_id`/`sha256`。`POST /jobs` 的 `model_id` 两种都接受
  （任务内部记录 sha256）；同内容已存在时该记录带 `duplicate_of`。以 sha256 访问 `GET /models/{sha}` 返回入库记录。
- **校准集 id** 在创建时即固定（`calibration_id` = `id`）。
- 未就绪（`downloading`/`failed`）的模型或校准集用于 `POST /jobs` 返回 **409**。
- 取消：`DELETE` 一个下载中的记录会中止下载并清理临时文件；服务重启时仍为 `downloading` 的记录变为
  `failed`，`error` 为 `server_restarted`。
- **OSS 校准集前缀语义**：`object` 以 `/` 结尾即前缀，是字面前缀（`calib/` 匹配 `calib/a.png`、`calib/x/b.png`，
  不匹配 `calib2/c.png`），递归包含子「目录」；只下载图片扩展名对象；数量上限 `max_objects`（默认 2000），
  总字节上限 `max_total_bytes`（不超过内置校准集上限 4 GiB）。非前缀时 `object` 必须是 `.zip`，走安全解压。
- 溯源 `source` 只含 `{type, bucket?, object?, host?, path_redacted?, path?}`，**绝不含密钥或签名查询串**；
  直链仅保存 `scheme://host/path`。直链失效/无权限统一提示「下载链接已过期或无权限」，不回显 URL。

## 任务类型

| type | 说明 | 状态 / 验证 |
| --- | --- | --- |
| `onnx_qdq_ptq` | ONNX Runtime 静态量化（QDQ，CPU 后端） | 已实现，**已在 Mac（ORT 1.23.2 与 1.19.2）验证** |
| `tensorrt_build` | trtexec 构建引擎（FP32/FP16/显式 QDQ/校准缓存，动态形状，基准，parity，层信息） | 代码完整，**仅用假 trtexec 测过，未在真实 TensorRT/GPU 上验证**（见 [docs/TENSORRT_TESTING.md](docs/TENSORRT_TESTING.md)） |
| `tensorrt_ptq` | TensorRT Python API 隐式 INT8 校准（子进程 worker） | 代码完整，**仅用假 `tensorrt`/CUDA 模块测过，未在真实 TensorRT/GPU 上验证** |
| `openvino_convert` | ONNX -> OpenVINO IR（FP32/FP16 压缩，CPU 后端） | 已实现，**已在 Mac 用真实 OpenVINO 2026.4.1 与 2025.2.0 验证** |
| `openvino_ptq` | NNCF INT8 PTQ（CPU 后端） | 已实现，**已在 Mac 用 OpenVINO 2026.4.1 + NNCF 3.4.0、OpenVINO 2025.2.0 + NNCF 2.17.0 验证** |

测试用的 `fake` / `fake_gpu` 仅在 `QS_ENABLE_FAKE_BACKEND=1` 时注册。

### `onnx_qdq_ptq`（需要 `calibration_id`）

输出 ONNX 保留原算子并插入 QuantizeLinear/DequantizeLinear 对，供 TensorRT（显式量化）、OpenVINO、ORT 融合。
产物（平铺）：`model_qdq.onnx`、`report.json`、`calibration_summary.json`。未知 option 返回 400 并点名。

| option | 默认 | 说明 |
| --- | --- | --- |
| `target` | `tensorrt` | 预设：`tensorrt`（act int8 对称 / weight int8 对称 / 逐通道 / bias 不量化）、`openvino`（act uint8 非对称 / weight int8 对称 / 逐通道）、`generic`（act uint8 / weight int8 / 逐张量）；下列显式项覆盖预设 |
| `activation_type` `weight_type` | 随预设 | `int8` / `uint8` |
| `symmetric_activation` `symmetric_weight` `per_channel` `quantize_bias` | 随预设 | 布尔 |
| `calibrate_method` | `minmax` | `minmax` / `entropy` / `percentile` |
| `percentile` | 99.999 | 仅 percentile，(50,100] |
| `op_types_to_quantize` | Conv MatMul Gemm Add Mul Concat Resize MaxPool AveragePool | 必须是当前 ORT 量化注册表支持的算子（ORT 默认是其全集） |
| `nodes_to_exclude` | [] | 精确节点名（不存在则任务失败） |
| `exclude_regex` | [] | 正则列表，`re.search` 匹配节点名和 `op:<OpType>` |
| `exclude_output_producers` | false | 排除直接产生图输出的节点及其前面的 Conv/MatMul/Gemm（检测头敏感层） |
| `max_images` / `shuffle_seed` | 200 / 0 | 1..5000；固定种子打乱后取前 N 张，可复现 |
| `input_name` | 唯一的非 initializer 输入 | 多输入必须指定；其它输入以 0 填充（需静态形状） |
| `input_shape` | 无 | `[1,3,H,W]`；输入含动态维度时**必填**，静态维度须一致 |
| `preprocess` | 见下 | `resize` letterbox/stretch、`color` rgb/bgr、`scale` 1/255、`mean` 0、`std` 1、`pad_value` 114、`dtype` float32 |
| `skip_preprocess_optimization` | false | 跳过 `quant_pre_process` 的优化（仍做形状推断；失败则回退原模型并告警） |
| `parity_images` | 16 | 浮点 vs QDQ 对比用图数（0 关闭） |
| `layer_report` `layer_report_top_n` `layer_report_images` | true / 10 / 4 | 逐层定位 |

示例：

```bash
MID=$(curl -s -H "$H" -F file=@model.onnx localhost:8000/api/v1/models | jq -r .model_id)
CID=$(curl -s -H "$H" -F file=@calib.zip localhost:8000/api/v1/calibration-sets | jq -r .calibration_id)
JID=$(curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs -d \
  "{\"type\":\"onnx_qdq_ptq\",\"model_id\":\"$MID\",\"calibration_id\":\"$CID\",
    \"options\":{\"target\":\"tensorrt\",\"calibrate_method\":\"percentile\",\"exclude_output_producers\":true}}" | jq -r .id)
curl -s -H "$H" localhost:8000/api/v1/jobs/$JID            # 轮询到 succeeded
curl -s -H "$H" -o report.json localhost:8000/api/v1/jobs/$JID/artifacts/report.json
curl -s -H "$H" -o model_qdq.onnx localhost:8000/api/v1/jobs/$JID/artifacts/model_qdq.onnx
```

`report.json`（`sort_keys`，不含时间戳/路径，同输入两次运行逐字节一致）：`schema`、`onnxruntime_version`、
`options`（实际生效的完整选项）、`input`、`pre_process`、`model_size`（float/qdq 字节与比值）、
`nodes`（`quantize_linear`/`dequantize_linear` 计数，`quantized`、`excluded`（含原因）、`not_quantized_candidates`）、
`dtypes`（激活/权重 dtype 计数、逐通道/逐张量权重数、量化 bias 数）、`nonzero_zero_points`、
`warnings`（`code`/`severity`/`message`：`trt_asymmetric_activation`、`trt_asymmetric_weight`、
`symmetric_*_nonzero_zp`、`qdq_scale_mismatch`（Add/Concat 输入 DQ scale 不一致）、`qdq_not_adjacent_to_compute`、
`parity_low`…）、`parity`（每个输出的 cosine/max|diff|/mean|diff|/SQNR dB；`overall.pass`，阈值 cosine<0.98 或
SQNR<10 dB 即 warn）、`layer_report`（`first_divergence`、`worst` 排名；不可用时 `{"available": false, "reason"}`，
不会使任务失败）。`JobResult.summary` 是其精简版。方法与限制见 `docs/DESIGN.md`。

### `tensorrt_build` / `tensorrt_ptq`（GPU 任务，走 GPU 信号量）

> **状态：未经真机验证。** 全部测试使用假 `trtexec` 与假 `tensorrt`/CUDA 模块（无 GPU 的 Mac 上）。所有
> trtexec 参数名、输出格式、JSON 形状都来自对 TensorRT 8.6 的记忆。上真机请按
> [docs/TENSORRT_TESTING.md](docs/TENSORRT_TESTING.md) 逐项验证，并把失败时的日志贴回。
> 目标：TensorRT 8.6.1.6（`QS_TENSORRT_ROOT`，默认 `/opt/navidia/TensorRT-8.6.1.6`）；8.6.1 官方面向
> CUDA 11.8/12.0，跑在 CUDA 12.4 镜像上是否可用**需要验证**。

任务开头预检：`<root>/bin/trtexec` 不存在 -> 失败并点名路径与 `QS_TENSORRT_ROOT`；`nvidia-smi` 不存在或无 GPU ->
`没有可用的 GPU`（仅测试用 `QS_SKIP_GPU_CHECK=1` 跳过）。

**`tensorrt_build`**（ONNX -> engine，调用 `trtexec`；`calibration_id` 可选，用作 parity 输入）

| option | 默认 | 说明 |
| --- | --- | --- |
| `precision` | `fp16` | `fp32`/`fp16`/`int8`/`best`；`int8`/`best` 见 `int8_mode` |
| `int8_mode` | `auto` | `auto`：模型含 Q/DQ -> 显式量化（只加 `--int8`，`fp16_fallback` 时再加 `--fp16`）；无 Q/DQ 但给了 `calibration_cache_job_id` -> 用缓存；都没有 -> 任务失败并提示改用 QDQ 模型（`onnx_qdq_ptq`）或 `tensorrt_ptq`。`explicit_qdq`：强制要求 Q/DQ。`calib_cache`：`--int8 --calib=<cache>` |
| `fp16_fallback` | true | INT8 时同时允许 FP16 |
| `calibration_cache_job_id` | 无 | 复用该任务产物 `calibration.cache` |
| `min_shape` `opt_shape` `max_shape` | 无 | `{输入名: [维度]}`（单输入可用列表 + `input_name`），三者必须同时给，且 min<=opt<=max；动态输入必填，静态输入须与 ONNX 一致；渲染成 `--minShapes/--optShapes/--maxShapes=name:1x3x640x640` |
| `workspace_mib` | 4096 | `--memPoolSize=workspace:<n>MiB` |
| `timing_cache` | true | `data/timing_cache/<gpu-slug>-trt<ver>.cache`，按 GPU 型号 + TensorRT 版本分文件，不跨卡/版本共享 |
| `builder_optimization_level` | 无 | 0..5，仅给定时传 |
| `precision_constraints` | `none` | `none/obey/prefer` |
| `layer_precisions` `layer_output_types` | 无 | `{层名: fp32/fp16/int8}`，需 `precision_constraints` 为 obey/prefer |
| `sparsity` | `disable` | `disable/enable/force` |
| `export_layer_info` | true | `--profilingVerbosity=detailed --exportLayerInfo` -> `layers.json`，并在报告里按精度统计层数 |
| `verbose` | false | `--verbose` |
| `extra_trtexec_args` | [] | **白名单**：`--noTF32 --refit --maxAuxStreams= --avgTiming= --tacticSources= --hardwareCompatibilityLevel= --versionCompatible --inputIOFormats= --outputIOFormats= --noBuilderCache`；其它一律 400 |
| `benchmark` `benchmark_iterations` `benchmark_warmup_ms` `benchmark_duration_s` | true / 200 / 500 / 3 | 1..100000 / 0..60000 / 0..600；`trtexec --loadEngine --noDataTransfers --useSpinWait` |
| `parity_images` `shuffle_seed` `preprocess` `input_name` | 4 / 0 / 同其它后端 / 自动 | 0 关闭 parity；有 `calibration_id` 用校准图，否则种子随机输入 |

产物（平铺）：`model.engine`、`build.log`（裁剪后的 trtexec 输出）、`layers.json`、`benchmark.json`、`report.json`。

**`tensorrt_ptq`**（**需要 `calibration_id`**，或 `calibration_cache_job_id` 复用缓存）：子进程
`python -m app.backends.tensorrt_worker` 用 TensorRT Python API 构建 INT8 引擎，校准器按
`calibration_algorithm` 选 `IInt8EntropyCalibrator2`/`MinMax`/`Entropy`/`Legacy`。device 内存用
`cuda-python`（`from cuda import cudart` 或 `cuda.bindings.runtime`），否则 `pycuda`，都没有则报错并点名两种安装方式。

| option | 默认 | 说明 |
| --- | --- | --- |
| `calibration_algorithm` | `entropy2` | `entropy2`/`minmax`/`entropy`/`legacy` |
| `batch_size` | 随输入形状 | 须等于输入（静态或 opt）的 batch；不一致报错 |
| `max_images` `shuffle_seed` | 500 / 0 | 1..100000；固定种子打乱后取前 N 张，不足一批的尾巴丢弃 |
| 其余 | | 同 build：`workspace_mib`、`timing_cache`、`builder_optimization_level`、形状三件套、`fp16_fallback`、`export_layer_info`（用 `IEngineInspector`，best-effort）、`verbose`、`benchmark*`、`parity_images`、`preprocess`、`input_name` |

产物：`model.engine`、`calibration.cache`、`layers.json`、`benchmark.json`、`report.json`、`build.log`。

**报告 `report.json`** 含：`tensorrt`（目录名/库文件版本、trtexec 输出版本、Python 绑定版本）、`environment`（GPU 名称、
compute capability、驱动、驱动支持的 CUDA 版本、nvcc 版本）、`engine`（大小、sha256、**portability**：引擎绑定 GPU 架构 +
TensorRT 版本 + CUDA 主版本，换环境需重建）、`build`（实际命令行、trtexec 告警的中文提示）、`layers`、`benchmark`、
`parity`（格式不认识时 `{"available": false, "reason": ...}`，不使任务失败）、`warnings`。

```bash
# 显式 QDQ（先用 onnx_qdq_ptq 生成 QDQ 模型再上传）
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d '{"type":"tensorrt_build","model_id":"<qdq-model>","options":{"precision":"int8"}}'
# 动态形状 FP16
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs -d '{"type":"tensorrt_build",
  "model_id":"<id>","options":{"min_shape":{"images":[1,3,640,640]},"opt_shape":{"images":[4,3,640,640]},
  "max_shape":{"images":[8,3,640,640]}}}'
# 隐式 INT8 校准
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d '{"type":"tensorrt_ptq","model_id":"<id>","calibration_id":"<cid>","options":{"calibration_algorithm":"entropy2"}}'
```

### `openvino_convert`（`calibration_id` 可选）

ONNX -> OpenVINO IR。产物（平铺）：`model.xml`、`model.bin`、`report.json`。
转换在子进程中执行（取消/超时会杀进程组）。OpenVINO 版本在运行时探测：2023.1+ 用 modern API
（`openvino.convert_model/save_model`），更老的用 `openvino.tools.mo` + `openvino.runtime.serialize`，
都不可用则 400/失败并在消息里写出检测到的版本。未知 option 返回 400 并点名。

| option | 默认 | 说明 |
| --- | --- | --- |
| `precision` | `fp16` | `fp32` / `fp16`（modern: `compress_to_fp16`；legacy: `data_type`） |
| `input_shape` | 无 | 列表（作用于唯一/`input_name` 指定的输入）或 `{输入名: 形状}`；动态维度模型必填 |
| `reshape_batch` | 无 | 把所有输入的 batch 设为该整数 |
| `layout` | 无 | 如 `NCHW`；写入 IR 的输入布局 |
| `mean_values` / `scale_values` | 无 | 长度 1 或 3；烘入 IR（`(x-mean)/scale`）。当前版本不支持则 400，不会静默忽略 |
| `device_check` | `true` | 在 CPU 上编译 IR 并推理一次，输出含 NaN/Inf 则任务失败 |
| `parity_images` | 8 | 给了 `calibration_id` 用校准图片，否则用固定种子随机输入；0 关闭。对比 ORT 浮点输出 vs IR |
| `input_name` / `preprocess` / `shuffle_seed` | 同 ORT 后端 | 图像输入名、预处理（letterbox/stretch、RGB/BGR、scale/mean/std）、图片选择种子 |

### `openvino_ptq`（**必须** `calibration_id`，需要 NNCF）

NNCF `quantize` 生成 INT8 IR。产物：`model.xml`、`model.bin`、`report.json`。NNCF 未安装 -> 400，提示 `pip install nncf`。

| option | 默认 | 说明 |
| --- | --- | --- |
| `preset` | `performance` | `performance` / `mixed` |
| `subset_size` | 300 | 校准图片数，受校准集图片数限制；确定性选择（固定种子打乱取前 N） |
| `model_type` | `none` | `none` / `transformer` |
| `fast_bias_correction` | `true` | |
| `ignored_scope` | 无 | `{"names": [...], "patterns": [正则...], "types": ["Add"...]}`，透传 `nncf.IgnoredScope` |
| `target_device` | `cpu` | `cpu` / `gpu` / `npu` / `any`（仅影响 NNCF 量化配置，本机只验证了 cpu） |
| `compress_weights_fp16` | `true` | 非量化权重以 FP16 存储（legacy API 无此能力，报告里 `compress_to_fp16_effective=false`） |
| `benchmark_runs` | 30 | 延迟微基准次数，0 关闭 |
| `input_shape` / `input_name` / `preprocess` / `shuffle_seed` / `parity_images` | 同上 | `parity_images` 默认 8 |

报告字段（`report.json`，键排序）：`openvino{version,api}`、`nncf_version`（仅 ptq）、`options`、`input{shapes,image_input,reshape_applied}`、
`output_names`、`model_size{onnx_bytes,xml_bytes,bin_bytes}`、`ops{total_ops,fake_quantize,int8_constants,op_types,constant_dtypes}`、
`device_check{device,device_name,compile_ms,first_infer_ms,outputs}`、`parity{images,source,output_match_by,outputs{cosine,max_abs_diff,mean_abs_diff,sqnr_db,has_nan},overall{pass,min_cosine,min_sqnr_db,thresholds}}`
（阈值与 ORT 后端一致：cosine<0.98 或 SQNR<10 dB 为 warn；ptq 的 parity 用校准图片，属样本内）、`warnings`、`work_seconds`、`worker`，
ptq 另有 `calibration` 与 `benchmark{indicative_only,note,device_name,runs,float_fp32_onnx{median_ms,p90_ms},int8_ir{...},speedup_median}`。
**benchmark 仅供参考**（单机 CPU、微型模型时 INT8 可能反而更慢）。

```bash
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d '{"type":"openvino_convert","model_id":"<sha256>","calibration_id":"<id>","options":{"precision":"fp16"}}'
curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d '{"type":"openvino_ptq","model_id":"<sha256>","calibration_id":"<id>","options":{"preset":"mixed","subset_size":300}}'
curl -s -H "$H" -o model.xml localhost:8000/api/v1/jobs/<job_id>/artifacts/model.xml   # 同理 model.bin
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `QS_API_TOKEN` | 无 | Bearer 令牌；未设置则启动失败，除非 `QS_ALLOW_NO_AUTH=1` |
| `QS_ALLOW_NO_AUTH` | 0 | 本地开发关闭鉴权 |
| `QS_DATA_DIR` | `./data` | 模型、校准集、任务目录、SQLite |
| `QS_TENSORRT_ROOT` | `/opt/navidia/TensorRT-8.6.1.6` | TensorRT 根目录（亦识别 `TENSORRT_ROOT`） |
| `QS_SKIP_GPU_CHECK` | 0 | **仅测试用**：跳过 TensorRT 任务的 nvidia-smi 预检 |
| `QS_MAX_UPLOAD_MB` | 2048 | 单次上传/下载（含 OSS、直链）的大小上限 |
| `QS_MAX_CONCURRENT_JOBS` | 2 | 同时运行的任务数 |
| `QS_MAX_GPU_JOBS` | 1 | 同时占用 GPU 的任务数 |
| `QS_JOB_TIMEOUT_SECONDS` | 7200 | 单任务总超时 |
| `QS_ALLOWED_MODEL_ROOTS` | 空 | 冒号分隔的服务器目录；仅这些目录下允许 `server_path` 注册（空 = 一律拒绝） |
| `QS_OSS_ACCESS_KEY_ID` / `QS_OSS_ACCESS_KEY_SECRET` | 空 | OSS 凭证（仅服务端；建议只读 RAM 子账号） |
| `QS_OSS_SECURITY_TOKEN` | 空 | 设置后使用 STS 临时凭证（`oss2.StsAuth`） |
| `QS_OSS_ENDPOINT` | `oss-cn-shanghai.aliyuncs.com` | 默认 endpoint；请求里的 `endpoint`/`region` 必须也匹配下载主机白名单 |
| `QS_OSS_ALLOWED_BUCKETS` | 空 | 逗号分隔的 bucket 白名单（空 = 凭证可读的任意 bucket） |
| `QS_OSS_DEFAULT_BUCKET` | 空 | 请求省略 `bucket` 时使用 |
| `QS_ALLOWED_DOWNLOAD_HOSTS` | `*.aliyuncs.com` | 直链主机白名单，逗号分隔的 glob |
| `QS_ALLOW_HTTP_DOWNLOADS` | 0 | **仅测试用**：允许 http / 非 443 端口，并对白名单内主机跳过私网拦截 |
| `QS_DOWNLOAD_TIMEOUT_SECONDS` | 3600 | 单次下载总时限（另有连接 10s、读 60s） |
| `QS_MAX_CONCURRENT_DOWNLOADS` | 2 | 同时进行的后台下载数 |
| `QS_ENABLE_FAKE_BACKEND` | 0 | 注册测试用假后端 |
| `QS_HOST` / `QS_PORT` / `QS_LOG_LEVEL` | `0.0.0.0` / 8000 / info | 监听参数 |
| `QS_STATIC_DIR` | 空 | 非空时作为前端静态目录；空则用当前工作目录下的 `web/dist`。目录中没有 `index.html` 时不托管页面 |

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

## 界面

本地开两个终端。API 在仓库根目录启动。前端开发服务器把 `/api` 和 `/healthz` 代理到 `127.0.0.1:8000`。把令牌写进 `web/.env.local`（从 `web/.env.example` 复制），不要提交。

```bash
# API
export QS_API_TOKEN=dev-token QS_DATA_DIR=./data
.venv/bin/sto-quant-serve

# web/.env.local
# VITE_QS_API_TOKEN=dev-token
npm --prefix web run dev
```

上面注释行是 `web/.env.local` 的内容，不是 shell 导出。生产构建先执行 `npm --prefix web ci && npm --prefix web run build`（生成 gitignore 的 `web/dist`），再 `docker build`。镜像构建不安装 Node。没有 `web/dist` 时 `COPY web/dist` 会使镜像构建失败。

## 验证状态

**已在 Mac（arm64、Python 3.10、无 NVIDIA GPU）验证**
- 全部 T1 核心：鉴权、上传/去重/大小限制、server_path 白名单、安全 zip 解压（含昆仑风格以 `/` 开头的条目）、
  任务生命周期（成功/失败/取消杀进程组/超时/重启恢复/并发上限/GPU 信号量）、日志、产物下载防穿越、
  capabilities 在组件缺失时不抛错。以上由 pytest + 假后端覆盖。
- `sto-quant-serve` 本地启动并响应 `/healthz`、`/api/v1/capabilities`。

**仅能在目标镜像中验证（本机未验证）**
- `docker build` 本身（私有镜像无法拉取，Dockerfile 未实际构建）。
- TensorRT（trtexec、Python wheel 安装脚本在真实 wheel 上的行为）、CUDA/GPU、`nvidia-smi` 探测的真实输出。
  `tensorrt_build`/`tensorrt_ptq` 的代码与解析器只在假 trtexec / 假 tensorrt 模块上测过（`pytest` 全绿不代表真机可用），
  真机清单见 [docs/TENSORRT_TESTING.md](docs/TENSORRT_TESTING.md)，一键冒烟 `scripts/smoke_tensorrt.sh`。
- 镜像内 OpenVINO / NNCF 的实际版本与可用性。OpenVINO 后端只在 macOS arm64 CPU 上验证过 2026.4.1 与 2025.2.0；
  2023.3 / 2024.0 / 2024.6 / 2025.0 的 macOS wheel 在本机（macOS 26）无法加载（dyld `__LINKEDIT` 错误），legacy
  （`openvino.tools.mo`）路径仅用假模块单测，未用真实旧版本跑过；GPU/NPU 插件、`target_device=gpu/npu` 未验证。
- 镜像内 `pip install .` 对已有 numpy/onnx 版本的影响。
- `scripts/install_tensorrt_python.sh` 仅在 Mac 上用空目录/不匹配 wheel 验证了「不失败」路径。
