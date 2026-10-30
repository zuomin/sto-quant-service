# 设计决策（T1）

## 异步任务
量化/构建耗时分钟到小时，API 只做受理：`POST /jobs` -> 202，状态存 SQLite，客户端轮询。
状态机 `queued -> running -> succeeded | failed | cancelled`；转换用条件更新（CAS），
避免「取消」与「完成」互相覆盖。`error_reason`：`backend_error` / `timeout` / `cancelled` /
`server_restarted` / `backend_missing` / `internal_error`。

任务存储用标准库 sqlite3（WAL，每次操作新连接），不引入 ORM。重启恢复：残留的 `running` **与 `queued`**
都置为 `failed(server_restarted)`——队列在内存中，重启后不会再被执行，留着 queued 只会永远挂起。

## 内容寻址存储
模型以 sha256 为 id，`data/models/<sha>/model.onnx + meta.json`；相同内容去重（200 而非 201）。
写入先落临时文件再 `os.replace`，meta 也原子写。校准集用随机 uuid（图片集合不做哈希去重），
解压到 `.tmp-*` 后原子改名。暂不支持带 external data 的 ONNX（请合并为单文件），上传时明确拒绝。
上传经 starlette 表单解析落盘（>1MB 溢出到磁盘）后再流式复制并计数，磁盘占用约 2x，内存不缓冲。

## 进程组取消
后端通过 `ctx.run_subprocess` 启动子进程：`start_new_session=True`（独立进程组），
输出逐行写入任务日志。取消/超时：对进程组 SIGTERM，3 秒宽限后 SIGKILL（同时清理孙进程），
再抛 `JobCancelled`/`JobTimeout`。整体超时由每任务一个 `threading.Timer` 看门狗触发，对纯 Python
后端则通过 `ctx.is_cancelled()` 协作式中止（超时与用户取消都使其为真）。
纯 Python 长计算若不检查 `is_cancelled()` 无法被强制中断——要求后端把重活放进子进程。

## GPU 信号量
线程池大小 = `QS_MAX_CONCURRENT_JOBS`；`requires_gpu` 的后端额外获取 `BoundedSemaphore(QS_MAX_GPU_JOBS)`。
等待 GPU 的任务保持 `queued` 状态（拿到信号量才转 `running`），等待期间可被取消。
这是并发控制而非显存调度：默认同一时刻只有 1 个 GPU 任务。

## 安全模型
- 鉴权：单一静态 Bearer 令牌，`hmac.compare_digest`；未配置令牌启动失败，除非显式 `QS_ALLOW_NO_AUTH=1`。
  `/healthz` 免鉴权。上传大小中间件在鉴权之前运行（仅看字节数）。
- `server_path` 只允许落在 `QS_ALLOWED_MODEL_ROOTS`（`resolve()` 后比较，符号链接逃逸被拒；空列表 = 全拒）。
- 产物文件名白名单正则、单层、不接受分隔符；下载前再校验 `resolve().parent == artifacts_dir` 且非符号链接。
- zip 解压（自写）：去掉前导 `/`（昆仑风格 zip），拒绝 `..`、反斜杠、盘符、符号链接、加密条目、重复条目；
  限制文件数、总字节（声明值与实际写入值双重检查）、单条目压缩比；先全量校验再写盘；
  只解压图片扩展名，目标文件名平铺（`a/b/c.png -> a__b__c.png`）杜绝目录冲突与越界。
- 错误统一 `{"error": 中文}`；未捕获异常只返回「服务内部错误」，细节仅写服务端日志。

## 输入来源（`app/sources/`）
- **抽象**：`spec.py` 用 pydantic（`extra=forbid`，按 `type` 判别）定义 `local | oss | url`，`parse_source()` 负责
  字符串自动识别（`oss://` / `https://` / 绝对路径）。`local.py` 复用 `resolve_under_roots`；`oss_object.py` 用
  `oss2`（惰性导入）；`http_download.py` 用标准库 `http.client` 做受控直链下载；`fetch.py` 分发，
  校准集 zip 复用 `safe_extract_zip`，OSS 前缀只拉图片。凭证只来自服务端配置，请求体出现任何未知字段（含 AK/SK）即 400。
- **同步 vs 异步**：local 与 multipart 保持同步（201/200）；远端来源下载可能数分钟，POST 立即返回 202，
  由 `DownloadManager`（小线程池，`QS_MAX_CONCURRENT_DOWNLOADS`）后台执行。记录是一等资源：
  `status: downloading|ready|failed` + `error`；`POST /jobs` 对未就绪资源返回 409；`DELETE` 设置取消信号并等待收尾；
  失败/取消不留临时文件；启动时 `downloading` 记录改为 `failed(server_restarted)`。
  同步前置检查（凭证、bucket 白名单、URL 校验）在入队前完成，快速失败为 4xx/503。
- **模型 id 方案**：已就绪模型仍是内容寻址，`model_id` = sha256（上传/本地/下载完成后均如此，旧客户端不变）。
  下载中 sha256 未知，所以另有 `models/_pending/<uuid>.json` 记录；完成时写入 `model_id`/`sha256`，
  blob 已存在则 `duplicate_of=<sha>`（blob 与其首次来源 meta 保持不变）。`POST /jobs` 同时接受 uuid 与 sha256，
  并在任务里固化为 sha256，因此之后 uuid 记录被删除也不影响任务。
- **SSRF 威胁模型（直链）**：攻击者能控制 URL，目标是让服务端访问内网/元数据服务（169.254.169.254）或
  把带凭证请求发往任意主机。对策：仅 https；主机 glob 白名单（默认 `*.aliyuncs.com`）；禁止 userinfo/空白/反斜杠；
  只允许 443；解析**全部**地址，任一为私网/回环/链路本地/组播/保留/CGNAT（含 IPv4 映射 IPv6）即拒；
  连接固定到已校验的 IP（防 DNS rebinding；TLS 仍用原主机名校验证书与 SNI）；手动重定向 ≤3 跳且每跳重做全部检查；
  `Accept-Encoding: identity`，不信任远端文件名；大小同时按 Content-Length 与流式计数限制；连接 10s/读 60s/总时限；
  签名查询串永不进入日志、异常、记录、响应（错误文案不含 URL，日志只打 `scheme://host/path`，后台异常只记类型）。
  OSS 来源中请求给定的 `endpoint`/`region` 也必须匹配同一白名单，避免把服务端 AK 签名发往他处。
- **残余风险**：(1) 白名单 `*.aliyuncs.com` 覆盖所有阿里云客户的 bucket——任何人可在 OSS 上放文件让服务拉取，
  建议用 `QS_OSS_ALLOWED_BUCKETS` + 自有域名白名单收紧；(2) `oss2` 内部自行解析 DNS，不受 IP 固定保护
  （endpoint 仅限白名单域名，风险低于直链）；(3) 预签名链接是 bearer 秘密，在请求体/代理访问日志里仍会出现——
  反向代理/网关不要记录请求体；(4) 对白名单内可信域名的 TLS 依赖系统 CA；(5) `QS_ALLOW_HTTP_DOWNLOADS=1`
  会关闭私网拦截，只用于测试；(6) 进程内线程池，进程崩溃时由启动恢复收尾而非续传。
- **未经真实 OSS 验证**：测试用假 `oss2` 与回环 http.server；`oss2` 的构造/迭代器签名已对照 2.19.1 检查，
  但未对真实 OSS（含 STS、前缀列举、进度回调异常传播）做端到端验证。

## 后端插件接口
`app/backends/base.py`：`Backend` 协议（`name`、`job_types`、`requires_gpu`、`capabilities()`、
`validate(job_type, options)`、`run(ctx)`）。一个后端可服务多个 `job_types`（`ctx.job_type` 区分）。
`JobContext` 提供模型/校准集路径、工作目录、`artifacts_dir`、`log`、`is_cancelled`、`run_subprocess`。
产物写到 `ctx.artifacts_dir`（平铺文件），`JobResult.summary` 为 JSON 摘要。
注册表 `BackendRegistry` 按 job type 路由；`build_default_registry` 是后续任务追加真实后端的位置；
假后端仅在 `QS_ENABLE_FAKE_BACKEND=1` 或测试里显式注册。

## ONNX QDQ PTQ（T2，`onnx_qdq_ptq`）
流程：`quant_pre_process`（失败则告警并回退原模型）-> 补全节点名 -> 排除计划 -> `quantize_static(QDQ)` ->
静态分析 -> 浮点/QDQ parity -> layer report。取消靠 `ctx.is_cancelled()`（逐图片、逐阶段）。

**预设依据**：TensorRT 显式量化要求权重对称 int8（zero_point=0）、推荐逐通道，激活也用对称 int8，故默认
`tensorrt`，并让 bias 保持浮点（`QuantizeBias=False`，避免 TRT 对 int32 bias 的 DQ 处理差异）。OpenVINO/NNCF
惯例是非对称 uint8 激活 + 对称 int8 权重。`generic` 按需求为 QUInt8/QInt8 逐张量（注意 ORT 签名默认其实是
QInt8/QInt8，这里按需求文档取 uint8 激活）。显式 option 覆盖预设；若覆盖后与 target 冲突（如 tensorrt + uint8
激活）不报错，但在 report.warnings 里给 `trt_asymmetric_*`。默认算子集是 ORT 默认（QLinear∪QDQ 注册表）的
常用子集，运行时与实际支持集求交。

**ORT 1.19.2 兼容**：`CalibPercentile`/`QuantizeBias` 按版本守卫；1.19.x 的 entropy/percentile 会把图输入
张量当输出收集，其缓冲直接引用输入数组，数组被回收后出现随机 NaN（"range of [nan, nan] is not finite"），
故校准 reader 在整个校准期间持有所有喂入数组。

**Layer 报告（Layer -> Drill -> Op）**：用 `ORT_DISABLE_ALL` 会话（不融合 Q/DQ，保留逐节点语义）在浮点图
（预处理后的图，QDQ 即由它派生）与 QDQ 图上追加中间张量为输出，对 `layer_report_images` 张图跑一遍，
逐张量累加 SQNR/cosine，按 SQNR 升序排 `worst`，并给出拓扑序上第一个 SQNR < 20 dB 的 `first_divergence`
（含产生它的节点 name/op_type）。匹配规则：ORT 量化保留原张量名；若存在 `QuantizeLinear(t)->DQ`，比较 DQ 输出
（`compare_at=dq_output`，含激活量化误差）；否则同名张量（`same_name`，图输出/未插 Q/DQ 处）；其余（被融合/
改名）计入 `unmatched`。限制：只比较 float 且 shape 可推断的张量；最多 1000 个张量（按拓扑序截断，
`truncated=true`）；SQNR 按能量加权，少数大幅值通道会掩盖小通道误差（小模型 20 dB 阈值常不触发，
可对照 `worst` 排名）；全 0 参考张量无 SQNR，跳过；任何失败只记 `available:false`。
`excluded_nodes` 的"仍被量化"检查只对带权重算子可靠（被排除节点的输入激活可能因其他消费者带 DQ）。

## OpenVINO（T3，`openvino_convert` / `openvino_ptq`）

**版本容忍**（`app/ov_compat.py`）：运行时 `openvino.get_version()`（失败退到 `__version__`、`importlib.metadata`）
取版本；API 模式 `modern`（有 `openvino.convert_model` 与 `save_model`，2023.1+）优先，其次 `legacy`
（`openvino.tools.mo.convert_model` + `openvino.runtime.serialize`，`data_type=FP16/FP32`），都没有则
`OvUnavailable`/400，消息含检测到的版本。modern 路径只用 `convert_model(path)` + `model.reshape(dict)` +
`save_model(compress_to_fp16=)`，避免依赖随版本变化的 `input=` 参数形式。mean/scale 用
`PrePostProcessor`（modern）或 `mean_values/scale_values`（legacy）；做不到时 validate 直接 400，不静默忽略。
烘入后 IR 吃“原始”输入，parity 时给 IR 的输入是 `x*scale+mean`，保证与 ORT 浮点模型等价比较。
NNCF 可选；`openvino_ptq` 在 validate 阶段检查，缺失给出安装提示。`IgnoredScope`、`TargetDevice` 等直接用当前 NNCF。

**子进程与取消**：转换与 `nncf.quantize` 是长时间的原生调用，无法在进程内中断，因此放到
`python -m app.backends.openvino_worker spec.json` 子进程，经 `ctx.run_subprocess` 运行；取消/超时杀进程组
（测试验证取消在数秒内生效）。parity、device_check、基准在主进程内，阶段之间与每张图片/每次推理前轮询
`ctx.is_cancelled()`。worker 通过 `PYTHONPATH` 指向项目根，无需安装包。

**device_check**：用 `Core().compile_model(model, "CPU")` 真实编译产出的 IR 并推理一次（有校准图则用真实图），
输出含 NaN/Inf 即失败；报告记录编译耗时与 CPU 名称。GPU/NPU 不检查。

**基准**：同一输入、5 次预热后 N 次计时，比较“浮点 ONNX（OpenVINO 读入，FP32）”与 INT8 IR，报告 median/p90；
未绑核/锁频、单输入、微型模型时调度开销占主导，因此只标注 `indicative_only`，不作验收依据。

**parity**：ORT 浮点（CPU，无图优化）对 IR；PTQ 用校准图片属样本内对比，真实精度需要独立验证集。

## TensorRT（T4，`tensorrt_build` / `tensorrt_ptq`）

> 状态：只在假 trtexec / 假 tensorrt 模块上测过，未经真机验证（见 docs/TENSORRT_TESTING.md「已知未验证假设」）。

**trtexec 与 Python API 分工**：`tensorrt_build` 走 trtexec 子进程——参数面最全（精度约束、逐层精度、timing cache、
稀疏、layer info 一条命令搞定），输出可解析，且进程组可被 `ctx.run_subprocess` 杀掉。隐式 INT8 校准需要自定义校准器
（喂预处理后的图片、读写 cache），trtexec 只能吃现成的 cache，所以 `tensorrt_ptq` 走 Python API。两者之后共用同一套
`trtexec --loadEngine` 的基准/parity，保证口径一致；PTQ 路径的层信息改用 worker 内的 `IEngineInspector`（best-effort）。

**worker 隔离**：校准构建放进 `python -m app.backends.tensorrt_worker spec.json`，与 OpenVINO 一致——隔离 CUDA 上下文
（崩溃/显存泄漏不拖垮服务），取消/超时杀整个进程组。`tensorrt` 与 CUDA 绑定在 worker 内才 import，所以主进程和
Mac 上的测试都不需要它们；测试用注入 `sys.modules` 的假模块验证流程。CUDA 显存通过一个小抽象（`cuda-python` 的
`cudart`，新旧两种导入路径，其次 `pycuda`）；两者都没有则明确报错。仅复用校准缓存时不需要显存绑定。

**int8 的三条路径**：模型含 Q/DQ -> 显式量化，TensorRT 按 Q/DQ 的 scale 走，**校准器/缓存被忽略**（`Calibrator won't
be used in explicit precision mode` 是预期告警）；无 Q/DQ 但有校准缓存 -> `--calib`；其余 -> 明确报错引导用户选
QDQ 模型或 `tensorrt_ptq`，避免 trtexec 在没有校准时静默用随机/默认 scale 构建出精度很差的 INT8 引擎。

**timing cache 的 key**：`<gpu-name-slug>-trt<版本>.cache`。timing cache 记录的是特定 GPU 上的 tactic 耗时，跨 GPU
型号或 TensorRT 版本共享会导致错误计时甚至被 TensorRT 拒绝，因此不共享；GPU 名取自 nvidia-smi。PTQ worker 用
`IBuilderConfig.create_timing_cache`/`set_timing_cache`/`get_timing_cache().serialize()`（best-effort，失败只记录）。
timing cache 留在 `data/timing_cache/`，不作为产物（可能很大且与机器绑定）。

**extra_trtexec_args 白名单的理由**：该选项会拼进服务器上以服务账号运行的命令行。放开任意参数意味着调用方可以覆盖
`--saveEngine`/`--onnx`/`--loadEngine`/`--calib`/`--exportOutput` 等路径类参数（任意文件写/读）或改变服务依赖的产物。
所以只允许少数不涉及路径的构建期开关，值限定为 `[A-Za-z0-9_.:,+*-]`；要加新参数必须显式改白名单。

**为什么层信息对 QDQ 验证重要**：显式量化模型里 Q/DQ 放错位置时，TensorRT 往往不报错，只是把相关层回退到 FP16/FP32
（日志里的 `Missing scale and zero-point` 是线索）。`layers.json`（`--exportLayerInfo`，detailed）逐层给出输出
精度/格式，报告里按精度统计层数（`layers.by_precision`），INT8 层很少就说明 Q/DQ 不完整或融合失败；配合 onnx_qdq_ptq 的
`layer_report` 可以定位是哪一段。

**parity**：`--loadInputs=<name>:<file>` 喂原始 float32，`--exportOutput` 导出输出 JSON，与 ORT 浮点（CPU）比较。导出
格式不认识 -> `parity.available=false` + 原因，而非任务失败。动态形状引擎在 `--loadEngine` 运行时必须带 `--shapes`（取 opt）。

**可移植性**：引擎绑定 GPU 架构、TensorRT 版本（及 CUDA 主版本），报告里每个引擎都带 `portability` 说明和构建时的
GPU/版本记录。

## 其它
- 配置用纯标准库解析（dataclass），不依赖 pydantic-settings，减少镜像内依赖冲突面。
- `core` 依赖不含 onnxruntime（镜像已预装 1.19.2，避免重装/替换 GPU 版）；本机通过 `dev` extra 安装。
