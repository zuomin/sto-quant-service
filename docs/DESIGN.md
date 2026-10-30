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

## 后端插件接口
`app/backends/base.py`：`Backend` 协议（`name`、`job_types`、`requires_gpu`、`capabilities()`、
`validate(job_type, options)`、`run(ctx)`）。一个后端可服务多个 `job_types`（`ctx.job_type` 区分）。
`JobContext` 提供模型/校准集路径、工作目录、`artifacts_dir`、`log`、`is_cancelled`、`run_subprocess`。
产物写到 `ctx.artifacts_dir`（平铺文件），`JobResult.summary` 为 JSON 摘要。
注册表 `BackendRegistry` 按 job type 路由；`build_default_registry` 是后续任务追加真实后端的位置；
假后端仅在 `QS_ENABLE_FAKE_BACKEND=1` 或测试里显式注册。

## 其它
- 配置用纯标准库解析（dataclass），不依赖 pydantic-settings，减少镜像内依赖冲突面。
- `core` 依赖不含 onnxruntime（镜像已预装 1.19.2，避免重装/替换 GPU 版）；本机通过 `dev` extra 安装。
