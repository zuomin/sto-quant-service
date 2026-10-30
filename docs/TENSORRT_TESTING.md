# TensorRT 真机验证清单

> **背景**：`tensorrt_build` / `tensorrt_ptq` 的代码与解析器是在没有 GPU、没有 TensorRT 的 Mac 上用**假 trtexec**
> 和**假 `tensorrt`/CUDA 模块**写出并测试的。`pytest` 全绿只证明服务自己的逻辑（参数拼装、解析、报告、取消）
> 在假环境下正确，**不证明**真实 TensorRT 8.6.1.6 的行为。本文是你在真实镜像（x86_64 / Ubuntu 22.04 / CUDA 12.4.0
> / TensorRT 8.6.1.6 / onnxruntime 1.19.2）上逐项验证的清单。每一步都写了「期望」与「失败时贴回什么」。

快速路径：先做第 0、1 节，然后运行 `scripts/smoke_tensorrt.sh`（覆盖场景 a–c）；d–f 手动做。

## 0. 前置检查（在镜像里逐条执行，把输出留着）

```bash
nvidia-smi                                                        # 有 GPU、驱动版本、右上角 CUDA Version
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader
export QS_TENSORRT_ROOT=/opt/navidia/TensorRT-8.6.1.6
ls -l $QS_TENSORRT_ROOT/bin/trtexec $QS_TENSORRT_ROOT/lib/libnvinfer.so.*
export PATH=$QS_TENSORRT_ROOT/bin:$PATH LD_LIBRARY_PATH=$QS_TENSORRT_ROOT/lib:${LD_LIBRARY_PATH:-}
trtexec --help | head -30
trtexec --version 2>&1 | head                                     # 8.6 是否有 --version 本身也是个待确认点
python -c "import tensorrt; print(tensorrt.__version__)"          # 失败 -> 先 scripts/install_tensorrt_python.sh
pip list 2>/dev/null | grep -i -E "cuda-python|pycuda|onnx|numpy|pillow"
ldd $QS_TENSORRT_ROOT/bin/trtexec | grep -i "not found"           # 不应有输出
```

**期望**：有 GPU；`trtexec` 可执行；`tensorrt.__version__` 以 `8.6.1` 开头；`ldd` 无 `not found`。
**CUDA 12.4 vs TensorRT 8.6.1**：8.6.1 官方面向 CUDA 11.8/12.0，运行在 12.4 镜像上通常可用但**必须在此确认**
（`ldd` 无 not found、第 1 节构建成功）。若出现 `libcudart.so.12`/`libcublas` 相关加载错误，把它贴回。
`tensorrt_ptq` 还需要 `pip install cuda-python`（或 `pycuda`）；两者都没有时任务会报错并点名两种安装方式。

## 1. 启动服务并看 capabilities

```bash
export QS_API_TOKEN=dev-token QS_DATA_DIR=/tmp/qs-data
sto-quant-serve &            # 默认 :8000
H="Authorization: Bearer $QS_API_TOKEN"
curl -s -H "$H" localhost:8000/api/v1/capabilities | python -m json.tool
```

**期望**：`environment.tensorrt` 中 `root_exists:true`、`trtexec_executable:true`、`version:"8.6.1.6"`、
`python_bindings:true`、`cuda_python` 或 `pycuda` 至少一个为 true、`gpus` 非空；`job_types` 含
`tensorrt_build`、`tensorrt_ptq`。
**失败时贴回**：整段 capabilities JSON；`nvidia-smi` 输出。

## 2. 场景（按顺序）

准备（用 smoke 脚本里同样的微型模型，或自己的模型）：

```bash
MID=$(curl -s -H "$H" -F file=@model.onnx localhost:8000/api/v1/models | python -c 'import sys,json;print(json.load(sys.stdin)["model_id"])')
CID=$(curl -s -H "$H" -F file=@calib.zip   localhost:8000/api/v1/calibration-sets | python -c 'import sys,json;print(json.load(sys.stdin)["calibration_id"])')
wait() { while :; do s=$(curl -s -H "$H" localhost:8000/api/v1/jobs/$1 | python -c 'import sys,json;print(json.load(sys.stdin)["status"])'); echo $s; case $s in succeeded|failed|cancelled) break;; esac; sleep 2; done; }
```

### (a) FP16 构建（微型模型）

```bash
J=$(curl -s -H "$H" -H 'content-type: application/json' localhost:8000/api/v1/jobs \
  -d "{\"type\":\"tensorrt_build\",\"model_id\":\"$MID\",\"options\":{\"precision\":\"fp16\"}}" | python -c 'import sys,json;print(json.load(sys.stdin)["id"])'); wait $J
curl -s -H "$H" localhost:8000/api/v1/jobs/$J/artifacts
curl -s -H "$H" localhost:8000/api/v1/jobs/$J/artifacts/report.json | python -m json.tool | head -80
```

**期望**：`succeeded`；产物 `model.engine build.log layers.json benchmark.json report.json`；report 里
`environment.gpu`、`tensorrt.trtexec_version`、`engine.sha256`、`build.command`、`layers.by_precision`（多数 fp16）、
`parity.available:true` 且 `overall.min_cosine` 接近 1（FP16 一般 > 0.999）；`data/timing_cache/<gpu>-trt8.6.1.6.cache`
被创建。再提交一次同样的任务，第二次构建应明显更快（timing cache 生效）。
**失败时贴回**：`GET /jobs/$J` 的 `error`；`/jobs/$J/logs?tail=200`；`build.log`；`report.json`；`trtexec --version`；`nvidia-smi` 输出。

### (b) 显式 QDQ（用 `onnx_qdq_ptq` 的产物）

```bash
Q=$(...提交 onnx_qdq_ptq: {"target":"tensorrt","input_shape":[1,3,H,W]}, calibration_id=$CID...)
curl -s -H "$H" -o qdq.onnx localhost:8000/api/v1/jobs/$Q/artifacts/model_qdq.onnx
QMID=$(上传 qdq.onnx)
# 提交 tensorrt_build {"precision":"int8"}（int8_mode 默认 auto，检测到 Q/DQ 即显式量化）
```

**期望**：`report.build.int8_mode == "explicit_qdq"`；命令行里是 `--int8 --fp16` 且**没有** `--calib`；
`layers.int8_layers` > 0（INT8 层数明显不为 0）；`build.hints` 里可能有 `calibrator_ignored`（info，预期）；
若出现 `qdq_missing_scale` 说明 Q/DQ 不完整。再试一次对**无 QDQ** 的模型提交 `precision:"int8"`：应立即失败，
错误里同时提到 `onnx_qdq_ptq` 与 `tensorrt_ptq`。
**失败时贴回**：同 (a)，另加 `layers.json` 前 100 行（核对 JSON 结构）与 QDQ 模型的 `report.json`（来自 onnx_qdq_ptq）。

### (c) `tensorrt_ptq`（校准 zip）

```bash
# {"type":"tensorrt_ptq","model_id":"$MID","calibration_id":"$CID","options":{"calibration_algorithm":"entropy2","max_images":200}}
```

**期望**：`succeeded`；产物含 `model.engine calibration.cache layers.json benchmark.json report.json build.log`；
`report.build.worker` 里 `cuda_binding`（`cuda-python` 或 `pycuda`）、`calibrator:"IInt8EntropyCalibrator2"`、
`batches_fed` = 图片数 / batch；`calibration.cache` 以 `TRT-8601-EntropyCalibration2`（大致）开头。
然后用 `calibration_cache_job_id` 复用：对同一模型提交 `tensorrt_ptq`（不带 `calibration_id`）
`{"calibration_cache_job_id":"<上一个 job id>"}`：应成功且 `batches_fed=0`、`cache_read:true`。再试 `minmax`、`entropy`、`legacy`
各一次（legacy 的附加回调最可能出问题）。
**失败时贴回**：job `error`；`logs`；`build.log`；`python -c "import cuda, sys; print(cuda.__file__)"` 与 `pip list | grep -i cuda`；`worker_result`
信息在 `report.json` 的 `build.worker`（失败时在日志里）。

### (d) 动态形状 profile

用一个动态输入的模型（如 YOLO，输入 `images` `[N,3,H,W]`）：

```json
{"type":"tensorrt_build","model_id":"$MID","options":{"min_shape":{"images":[1,3,320,320]},
 "opt_shape":{"images":[4,3,640,640]},"max_shape":{"images":[8,3,640,640]}}}
```

**期望**：成功；`build.command` 含 `--minShapes=images:1x3x320x320 --optShapes=... --maxShapes=...`；`benchmark.command`
含 `--shapes=images:4x3x640x640`。不给 shape 提交同一个模型：应失败，错误指出动态维度并提示 `min_shape/opt_shape/max_shape`。
**失败时贴回**：`build.log`、`report.json`。

### (e) 取消

提交一个较慢的构建（大模型，或 `precision:"best"` + `builder_optimization_level:5`），运行中 `POST /jobs/$J/cancel`。

**期望**：数秒内 `cancelled`；`nvidia-smi` 中 trtexec 进程消失、显存释放；`ps aux | grep trtexec` 无残留。
**失败时贴回**：`ps`/`nvidia-smi` 输出与 job 日志。

### (f) parity 与 benchmark

在 (a)/(b)/(c) 的报告里检查：
- `benchmark.json`：`ok:true`，`gpu_compute.median_ms`、`throughput_qps`、`latency.p99_ms` 有值（解析自 trtexec 输出）。
  若 `ok:false` 且 error 为「未能解析延迟统计」，说明输出格式与假设不同，请贴 `build.log` 对应的原始基准输出（见日志）。
- `parity.available`：true 且 cosine/SQNR 合理。若为 false，`reason` 会说明（`--loadInputs` 参数、`--exportOutput` 的 JSON 格式、输出名匹配）。
- 带 `calibration_id` 提交 build，`parity.source` 应为 `calibration_images`。

**失败时贴回**：`benchmark.json`、`report.json` 的 `parity`；手工执行下面的命令并贴输出：

```bash
trtexec --loadEngine=model.engine --iterations=50 --warmUp=200 --duration=2 --noDataTransfers --useSpinWait
trtexec --loadEngine=model.engine --loadInputs=<输入名>:in.bin --exportOutput=out.json --iterations=1 --warmUp=0 --duration=0
head -c 600 out.json
```

## 3. 失败时通用材料（一并贴回）

1. `GET /api/v1/jobs/<id>`（含 `error`、`error_reason`、`options`）
2. `GET /api/v1/jobs/<id>/logs?tail=300`
3. 产物 `build.log`、`report.json`、`layers.json` 前 100 行、`benchmark.json`
4. `trtexec --version`（或 `--help` 前 30 行）
5. `nvidia-smi`、`nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader`
6. `echo $QS_TENSORRT_ROOT; ls $QS_TENSORRT_ROOT/lib | grep nvinfer; pip list | grep -i -E "tensorrt|cuda|onnx"`

## 4. 已知未验证假设（全部来自记忆，逐项确认）

**trtexec 参数（8.6.1）**
- `--memPoolSize=workspace:<n>MiB`（`MiB` 后缀写法）、`--timingCacheFile=`、`--builderOptimizationLevel=`（8.6 新增）、
  `--precisionConstraints=none|obey|prefer`、`--layerPrecisions=a:fp16,b:fp32`、`--layerOutputTypes=`、`--sparsity=disable|enable|force`。
- `--profilingVerbosity=detailed`、`--exportLayerInfo=<file>`、`--skipInference`（构建步骤用它跳过推理，基准另跑）。
- `--minShapes/--optShapes/--maxShapes=name:1x3x640x640`；`--loadEngine` 运行动态引擎时用 `--shapes=`。
- `--calib=<cache>`（与 `--int8` 配合）、`--best`。
- 基准：`--iterations --warmUp(ms) --duration(s) --noDataTransfers --useSpinWait`。
- parity：`--loadInputs=<name>:<file>`（原始二进制，dtype 与引擎输入一致；int64 输入我按 int32 写）、`--exportOutput=<file>`（只在不加 `--noDataTransfers` 时有输出）。
- `extra_trtexec_args` 白名单里的 `--noBuilderCache`、`--refit`、`--hardwareCompatibilityLevel=`、`--versionCompatible`、`--tacticSources=`、`--inputIOFormats=`、`--outputIOFormats=`、`--avgTiming=`、`--maxAuxStreams=` 在 8.6.1 是否全部存在未确认；不存在的话该参数会让 trtexec 报错（任务失败，错误里能看到）。
- `trtexec --version` 是否存在（版本主要取自目录名/`libnvinfer.so.*`/输出里的 `TensorRT version:` 行）。

**输出格式**
- `&&&& PASSED` / `&&&& FAILED`；`[I] Latency: min = .. ms, max = .., mean = .., median = .., percentile(90%) = ..`；`[I] Throughput: .. qps`；
  `GPU Compute Time`、`Enqueue Time`、`H2D Latency`、`D2H Latency`；`[I] Engine built in .. sec.`；`[W]` 告警文案
  （`Missing scale and zero-point for tensor`、`Calibrator won't be used in explicit precision mode`、`Detected N dynamic shapes`、OOM 文案）。
  解析器遇到不认识的格式只会缺字段，不会让任务失败（benchmark 会标 `ok:false` 并说明）。
- `--exportOutput` 的 JSON：`[{"name","dimensions","values"}]`（解析器也容忍几种变体；认不出则 `parity.available:false`）。
- `--exportLayerInfo` 的 JSON：`{"Layers":[{"Name","LayerType","Outputs":[{"Format/Datatype": "Half: ..."}]}],"Bindings":[]}`；
  `Format/Datatype` 里是否含 `Int8/Half/Float` 字样决定了按精度统计是否准确。PTQ 路径的 `IEngineInspector` JSON 形状与之相似但未确认。

**Python API（worker）**
- `trt.OnnxParser.parse_from_file`、`config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, …)`、`config.int8_calibrator`、
  `config.set_calibration_profile`、`config.builder_optimization_level = n`、`config.profiling_verbosity`、
  `config.create_timing_cache/set_timing_cache/get_timing_cache().serialize()`、
  `engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)`；
  校准器基类 `IInt8EntropyCalibrator2/MinMaxCalibrator/EntropyCalibrator/LegacyCalibrator`，`IInt8LegacyCalibrator` 需要的 `get_quantile/get_regression_cutoff/read_histogram_cache/write_histogram_cache` 我给了默认值。
- `get_batch(names)` 返回设备指针整数列表；`cuda-python` 下 `cudart.cudaMalloc/cudaMemcpy/cudaFree` 的返回值结构（`(err, ptr)`）；
  导入路径 `from cuda import cudart` 与 `cuda.bindings.runtime`；pycuda 的 `mem_alloc/memcpy_htod`。
- 隐式校准 + 动态形状时 `set_calibration_profile` 用 opt 形状；`batch_size` 必须等于该形状的 batch（我据此做了校验）。

**环境**
- TensorRT 8.6.1.6 在 CUDA 12.4.0 镜像上能否正常加载与构建（官方面向 CUDA 11.8/12.0）。
- 镜像里 `cuda-python`/`pycuda` 是否可装、版本是否与 CUDA 12.4 匹配。
- `nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total` 的 `compute_cap` 字段（需要较新驱动；旧驱动不认识时代码会退回不带该字段的查询，此时报告里 `compute_cap` 为空）。
- timing cache 按 GPU 名 + TensorRT 版本分文件是否足够（同名不同显存/MIG 切分等边缘情况未考虑）。

测试用开关 `QS_SKIP_GPU_CHECK=1` 仅为无 GPU 的开发机服务，真机验证时**不要**设置。
