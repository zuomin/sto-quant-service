"""FastAPI 应用工厂。"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import api_docs as D
from . import capabilities
from .backends.base import OptionsError
from .backends.option_schema import defaults_of
from .backends.registry import BackendRegistry, build_default_registry
from .config import Settings
from .errors import ApiError, bad_request, conflict, not_found
from .jobs.models import Job, JobCreate
from .jobs.runner import JobManager
from .jobs.store import JobStore
from .schemas import (
    ArtifactList,
    CalibrationList,
    CalibrationView,
    HealthResponse,
    JobList,
    JobTypeList,
    ModelList,
    ModelView,
)
from .security import make_auth_dependency, sanitize_filename
from .sources import fetch, local
from .sources.progress import Budget, DownloadCancelled
from .sources.spec import LocalSource, parse_source
from .sources.tasks import DownloadManager
from .storage import CalibrationStore, ModelStore, spool_upload

log = logging.getLogger("sto_quant")
UPLOAD_PATHS = ("/api/v1/models", "/api/v1/calibration-sets")
_RESERVED_EXACT = frozenset({"/docs", "/redoc", "/openapi.json", "/healthz"})


def resolve_static_dir(static_dir: str | Path | None) -> Path | None:
    """传入路径优先，其次 QS_STATIC_DIR，否则 cwd/web/dist。没有 index.html 则不托管。"""
    if static_dir is not None:
        root = Path(static_dir)
    else:
        env = os.environ.get("QS_STATIC_DIR", "").strip()
        root = Path(env) if env else Path.cwd() / "web" / "dist"
    if not (root / "index.html").is_file():
        return None
    return root


def _is_reserved_path(path: str) -> bool:
    if path in _RESERVED_EXACT:
        return True
    if path == "/api" or path.startswith("/api/"):
        return True
    if path.startswith("/docs/") or path.startswith("/redoc/"):
        return True
    # 离线 Swagger/ReDoc 资源挂在 /static/docs；文档关闭时也不要把它们回落到 SPA。
    if path == "/static/docs" or path.startswith("/static/docs/"):
        return True
    return False


def mount_static(app: FastAPI, static_dir: str | Path | None) -> None:
    root = resolve_static_dir(static_dir)
    if root is None:
        return
    assets = root / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")
    index = root / "index.html"

    def spa_file(path: str) -> FileResponse:
        if _is_reserved_path(path):
            raise StarletteHTTPException(status_code=404)
        return FileResponse(index, media_type="text/html")

    @app.get("/", include_in_schema=False)
    def spa_root() -> FileResponse:
        return spa_file("/")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> FileResponse:
        return spa_file("/" + full_path)


class _BodyTooLarge(Exception):
    pass


class UploadLimitMiddleware:
    """纯 ASGI 中间件：对上传路径在流式接收时限制请求体大小（不依赖 Content-Length）。"""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes + 1024 * 1024  # multipart 开销余量

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in UPLOAD_PATHS
        ):
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        cl = headers.get(b"content-length")
        started = False

        async def reject():
            resp = JSONResponse({"error": "请求体超过大小上限"}, status_code=413)
            await resp(scope, receive, send)

        if cl and cl.isdigit() and int(cl) > self.max_bytes:
            return await reject()
        seen = 0

        async def counting_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.max_bytes:
                    raise _BodyTooLarge()
            return msg

        async def tracking_send(msg):
            nonlocal started
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            if not started:
                await reject()


def create_app(
    settings: Settings | None = None,
    registry: BackendRegistry | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()
    data = settings.data_dir
    data.mkdir(parents=True, exist_ok=True)
    models = ModelStore(data / "models")
    calibs = CalibrationStore(
        data / "calibration",
        max_files=settings.max_calib_files,
        max_bytes=settings.max_calib_bytes,
        max_ratio=settings.max_calib_ratio,
    )
    store = JobStore(data / "jobs.sqlite3")
    registry = registry or build_default_registry(settings)
    manager = JobManager(settings, store, registry, models, calibs)
    tmp_dir = data / "tmp"
    downloads = DownloadManager(settings.max_concurrent_downloads)
    # 启动恢复：上次进程退出时仍在下载的记录标记为失败（server_restarted），并清理残留临时文件
    recovered = models.recover_pending() + calibs.recover_pending()
    for leftover in tmp_dir.glob("dl-*") if tmp_dir.exists() else []:
        leftover.unlink(missing_ok=True)
    if recovered:
        log.warning("启动恢复：%d 个下载记录标记为 failed(server_restarted)", recovered)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        downloads.shutdown()
        manager.shutdown()

    title = "sto-quant-service"
    app = FastAPI(
        title=title,
        version=D.package_version(),
        description=D.DESCRIPTION,
        openapi_tags=D.OPENAPI_TAGS,
        lifespan=lifespan,
        docs_url=None,  # 默认 /docs、/redoc 从公网 CDN 加载资源；改为下方的离线版本
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    if settings.docs_enabled:
        D.install_openapi(app)
        D.install_docs_routes(app, title)
    app.state.settings = settings
    app.state.manager = manager
    app.state.registry = registry
    app.add_middleware(UploadLimitMiddleware, max_bytes=settings.max_upload_bytes)

    # ---- 错误处理 ----
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return JSONResponse({"error": e.message}, status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        return JSONResponse({"error": f"请求参数不合法: {loc or '请求体'}"}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, e: StarletteHTTPException):
        msgs = {404: "资源不存在", 405: "不支持的请求方法", 401: "未授权"}
        return JSONResponse(
            {"error": msgs.get(e.status_code, "请求失败")}, status_code=e.status_code
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, e: Exception):
        log.exception("unhandled error")
        return JSONResponse({"error": "服务内部错误"}, status_code=500)

    @app.get(
        "/healthz",
        tags=[D.TAG_HEALTH],
        summary="存活检查",
        description='进程存活即返回 `{"status": "ok"}`。**无需鉴权**，'
        "用于容器 HEALTHCHECK / 负载均衡探针。",
        responses={200: {"model": HealthResponse}},
    )
    def healthz():
        return {"status": "ok"}

    auth = make_auth_dependency(settings.api_token, settings.allow_no_auth)
    api = APIRouter(prefix="/api/v1", dependencies=[Depends(auth)])

    @api.get(
        "/capabilities",
        tags=[D.TAG_CAPS],
        summary="查看环境能力",
        description="同步探测并返回本机环境：Python/平台、ONNX Runtime、OpenVINO/NNCF、TensorRT"
        "（trtexec 与 Python 绑定）、GPU（nvidia-smi）、已注册任务类型、上传/下载限制等。"
        "探测尽力而为，不可用的组件以 `available=false` 与原因表示，不会报错。",
        responses={200: {"description": "环境能力（字段随环境而变）"}, **D.errors(401)},
    )
    def get_capabilities():
        return capabilities.collect(settings, registry)

    # ---- models ----
    async def _body_json(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as e:  # noqa: BLE001
            raise bad_request("请求体不是合法 JSON") from e
        if not isinstance(body, dict):
            raise bad_request("请求体必须是 JSON 对象")
        return body

    def _is_json(request: Request) -> bool:
        return request.headers.get("content-type", "").lower().startswith("application/json")

    def _source_from_body(body: dict[str, Any]):
        """source 优先；server_path 是 {"type":"local","path":...} 的别名。"""
        has_src, has_sp = "source" in body, "server_path" in body
        if has_src and has_sp:
            raise bad_request("source 与 server_path 不能同时提供")
        if has_src:
            return parse_source(body["source"])
        sp = body.get("server_path")
        if not isinstance(sp, str) or not sp:
            raise bad_request("缺少 source（或 server_path）")
        return LocalSource(type="local", path=sp)

    def _fail_msg(e: Exception) -> str:
        if isinstance(e, ApiError):
            return e.message
        log.warning("下载失败 err=%s", type(e).__name__)  # 只记录类型，避免泄露带签名的 URL
        return "下载失败（内部错误）"

    @api.post(
        "/models",
        tags=[D.TAG_MODELS],
        summary="注册模型（上传 / 本地路径 / OSS / 直链）",
        description="""按 Content-Type 分两种用法：

- **`multipart/form-data`**：字段 `file` 上传 `.onnx`。同步校验后入库，返回 **201**；
  内容与已入库模型相同则返回 **200** 且 `duplicate=true`。
- **`application/json`**：`{"source": ...}`（或旧写法 `{"server_path": "/abs/path"}`）。
  - `local`（本地绝对路径，须在 `QS_ALLOWED_MODEL_ROOTS` 内）：同步入库，201/200。
  - `oss` / `url`：同步做前置检查（bucket/主机白名单、SSRF 防护）后返回 **202**，
    `status=downloading`；后台下载完成后 `GET /api/v1/models/{id}` 变为 `ready`
    （或 `failed` 并带 `error`）。下载记录 id 不是 sha256，就绪后用返回中的 `model_id`。

模型以 sha256 内容寻址。请求体超过 `QS_MAX_UPLOAD_MB` 返回 413。""",
        status_code=201,
        responses={
            201: {"model": ModelView, "description": "已入库（上传或本地路径）"},
            200: {"model": ModelView, "description": "重复模型（duplicate=true）"},
            202: {"model": ModelView, "description": "OSS/直链：已受理，后台下载中"},
            **D.errors(400, 401, 403, 404, 413, 503),
        },
        openapi_extra=D.upload_request_body("ONNX 模型文件", D.MODEL_JSON_EXAMPLES),
    )
    async def post_model(request: Request):
        if _is_json(request):
            body = await _body_json(request)
            spec = _source_from_body(body)
            if isinstance(spec, LocalSource):
                src = local.resolve_model_file(spec, settings)
                meta = models.add_file(
                    src,
                    move=False,
                    original_name=sanitize_filename(src.name),
                    source=local.provenance(src),
                )
            else:
                prov = fetch.preflight(spec, settings, calibration=False)
                rec = models.new_pending(prov)
                rid = rec["id"]
                name = sanitize_filename(fetch.basename_of(spec), "model.onnx")

                def work(cancel):
                    tmp = tmp_dir / f"dl-{rid}.onnx"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        budget = Budget(
                            settings.max_upload_bytes, settings.download_timeout_seconds, cancel
                        )
                        fetch.fetch_to_file(spec, tmp, settings, budget)
                        m = models.add_file(tmp, move=True, original_name=name, source=prov)
                        models.finish_pending(rid, m)
                    except DownloadCancelled:
                        models.delete_pending(rid)
                    except Exception as e:  # noqa: BLE001
                        models.fail_pending(rid, _fail_msg(e))
                    finally:
                        tmp.unlink(missing_ok=True)

                downloads.submit(f"model:{rid}", work)
                return JSONResponse(
                    {"id": rid, "status": "downloading", "source": prov}, status_code=202
                )
        else:
            form = await request.form()
            up = form.get("file")
            if up is None or not hasattr(up, "read"):
                raise bad_request("缺少上传文件字段 file")
            tmp = await spool_upload(up, tmp_dir, settings.max_upload_bytes)
            try:
                meta = models.add_file(
                    tmp, move=True, original_name=sanitize_filename(getattr(up, "filename", None))
                )
            finally:
                tmp.unlink(missing_ok=True)
        return JSONResponse(_model_view(meta), status_code=200 if meta.get("duplicate") else 201)

    def _model_view(m: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "model_id",
            "sha256",
            "size",
            "inputs",
            "outputs",
            "opset",
            "producer",
            "original_name",
            "duplicate",
            "duplicate_of",
            "source",
        )
        out = {k: m[k] for k in keys if k in m}
        out["id"] = m.get("id") or m.get("model_id")
        out["status"] = m.get("status", "ready")
        if out["status"] in ("downloading", "failed"):
            out["error"] = m.get("error")
        return out

    def _find_model(model_id: str) -> dict[str, Any] | None:
        m = models.get(model_id)
        return m if m is not None else models.get_pending(model_id)

    @api.get(
        "/models",
        tags=[D.TAG_MODELS],
        summary="列出模型",
        description="返回已入库模型，以及仍在下载中或下载失败的记录（status 区分）。",
        responses={200: {"model": ModelList}, **D.errors(401)},
    )
    def list_models():
        items = [_model_view(m) for m in models.list()]
        items += [_model_view(r) for r in models.list_pending() if r["status"] != "ready"]
        return {"models": items}

    @api.get(
        "/models/{model_id}",
        tags=[D.TAG_MODELS],
        summary="查询模型 / 下载进度",
        description="`model_id` 可以是 sha256，也可以是异步下载返回的记录 id。"
        "下载完成后 `status=ready` 且带 `model_id`（sha256）；失败为 `status=failed` 与 `error`。",
        responses={200: {"model": ModelView}, **D.errors(401, 404)},
    )
    def get_model(model_id: str):
        m = _find_model(model_id)
        if m is None:
            raise not_found("模型不存在")
        return _model_view(m)

    @api.delete(
        "/models/{model_id}",
        status_code=204,
        tags=[D.TAG_MODELS],
        summary="取消下载 / 删除下载记录",
        description="只针对异步下载记录：下载中则取消，失败则删除记录，返回 204。"
        "已入库（sha256）的模型不可删除，返回 409。",
        responses=D.errors(401, 404, 409),
    )
    def delete_model(model_id: str):
        """取消下载 / 删除下载记录。内容寻址的已入库模型（model_id=sha256）不可删除。"""
        rec = models.get_pending(model_id)
        if rec is None:
            if models.get(model_id) is not None:
                raise conflict("已入库的模型（sha256）不支持删除")
            raise not_found("模型不存在")
        downloads.cancel(f"model:{model_id}")
        models.delete_pending(model_id)

    # ---- calibration sets ----
    def _calib_view(m: dict[str, Any]) -> dict[str, Any]:
        out = {
            "calibration_id": m["calibration_id"],
            "id": m["calibration_id"],
            "status": m.get("status", "ready"),
            "images": m["images"],
            "bytes": m["bytes"],
            "source": m.get("source"),
        }
        if out["status"] in ("downloading", "failed"):
            out["error"] = m.get("error")
        return out

    @api.post(
        "/calibration-sets",
        tags=[D.TAG_CALIB],
        summary="注册校准集（上传 zip / 本地 / OSS / 直链）",
        description="""按 Content-Type 分两种用法：

- **`multipart/form-data`**：字段 `file` 上传图片 zip，安全解压
  （数量/总字节/压缩比上限）后返回 **201**。
- **`application/json`**：`{"source": ...}`（或 `{"server_path": ...}`）。
  - `local`：本地目录或 `.zip`（须在 `QS_ALLOWED_MODEL_ROOTS` 内），同步处理，201。
  - `oss`：`.zip` 对象，或以 `/` 结尾的前缀（下载其中图片，受 `max_objects` /
    `max_total_bytes` 限制）；`url`：https `.zip` 直链。前置检查后返回 **202**
    `status=downloading`，轮询 `GET /api/v1/calibration-sets/{id}`。

支持的图片：jpg/jpeg/png/bmp/webp/tif/tiff。""",
        status_code=201,
        responses={
            201: {"model": CalibrationView, "description": "已就绪"},
            202: {"model": CalibrationView, "description": "OSS/直链：已受理，后台下载中"},
            **D.errors(400, 401, 403, 404, 413, 503),
        },
        openapi_extra=D.upload_request_body("校准图片 zip", D.CALIB_JSON_EXAMPLES),
    )
    async def post_calibration(request: Request):
        if _is_json(request):
            body = await _body_json(request)
            spec = _source_from_body(body)
            if isinstance(spec, LocalSource):
                src = local.resolve_calibration_path(spec, settings)
                if src.is_dir():
                    meta = calibs.add_dir(src, source=local.provenance(src))
                else:
                    meta = calibs.add_zip(src, source=local.provenance(src))
            else:
                prov = fetch.preflight(spec, settings, calibration=True)
                rec = calibs.new_pending(prov)
                cid = rec["calibration_id"]

                def work(cancel):
                    try:
                        budget = Budget(
                            settings.max_upload_bytes, settings.download_timeout_seconds, cancel
                        )
                        n, b = fetch.fetch_calibration(spec, calibs.work_dir(cid), settings, budget)
                        calibs.finish_pending(cid, n, b)
                    except DownloadCancelled:
                        calibs.delete(cid)
                    except Exception as e:  # noqa: BLE001
                        calibs.fail_pending(cid, _fail_msg(e))

                downloads.submit(f"calib:{cid}", work)
                return JSONResponse(_calib_view(rec), status_code=202)
        else:
            form = await request.form()
            up = form.get("file")
            if up is None or not hasattr(up, "read"):
                raise bad_request("缺少上传文件字段 file（zip）")
            tmp = await spool_upload(up, tmp_dir, settings.max_upload_bytes)
            try:
                meta = calibs.add_zip(tmp)
            finally:
                tmp.unlink(missing_ok=True)
        return JSONResponse(_calib_view(meta), status_code=201)

    @api.get(
        "/calibration-sets",
        tags=[D.TAG_CALIB],
        summary="列出校准集",
        description="包括就绪、下载中与下载失败的校准集。",
        responses={200: {"model": CalibrationList}, **D.errors(401)},
    )
    def list_calibrations():
        return {"calibration_sets": [_calib_view(m) for m in calibs.list()]}

    @api.get(
        "/calibration-sets/{cid}",
        tags=[D.TAG_CALIB],
        summary="查询校准集 / 下载进度",
        description="返回图片数、字节数、来源与状态（ready / downloading / failed）。",
        responses={200: {"model": CalibrationView}, **D.errors(401, 404)},
    )
    def get_calibration(cid: str):
        m = calibs.get(cid)
        if m is None:
            raise not_found("校准集不存在")
        return _calib_view(m)

    @api.delete(
        "/calibration-sets/{cid}",
        status_code=204,
        tags=[D.TAG_CALIB],
        summary="取消下载 / 删除失败的校准集",
        description="下载中则取消，失败则删除，返回 204。已就绪的校准集不可删除（409）。",
        responses=D.errors(401, 404, 409),
    )
    def delete_calibration(cid: str):
        m = calibs.get(cid)
        if m is None:
            raise not_found("校准集不存在")
        if m.get("status", "ready") == "ready":
            raise conflict("已就绪的校准集不支持删除")
        downloads.cancel(f"calib:{cid}")
        calibs.delete(cid)

    # ---- jobs ----
    @api.get(
        "/job-types",
        tags=[D.TAG_JOBS],
        summary="列出任务类型及其 options",
        description="返回本服务已注册的每种任务类型：所属后端、是否需要 GPU / 校准集、中文说明、"
        "真实环境验证情况、`options` 的 JSON Schema 与默认值。提交任务前先看这里。",
        responses={200: {"model": JobTypeList}, **D.errors(401)},
    )
    def list_job_types():
        out = []
        for t in registry.types():
            b = registry.for_type(t)
            schema_fn = getattr(b, "options_schema", None)
            doc_fn = getattr(b, "job_type_doc", None)
            schema = schema_fn(t) if schema_fn else {"type": "object"}
            doc = doc_fn(t) if doc_fn else {}
            out.append(
                {
                    "type": t,
                    "backend": b.name,
                    "requires_gpu": bool(b.requires_gpu),
                    "requires_calibration": bool(doc.get("requires_calibration", False)),
                    "description": doc.get("description", ""),
                    "verification": doc.get("verification", "未知"),
                    "options_schema": schema,
                    "defaults": defaults_of(schema),
                }
            )
        return {"job_types": out}

    @api.post(
        "/jobs",
        status_code=202,
        tags=[D.TAG_JOBS],
        summary="提交任务（异步）",
        description="""校验后入队，立即返回 **202** 与 `status=queued` 的任务；之后轮询
`GET /api/v1/jobs/{job_id}`。

- `type`：任务类型；每种类型的 `options` JSON Schema、默认值、是否需要 `calibration_id`
  见 **`GET /api/v1/job-types`**。未知 options 键会被拒绝（400）。
- `model_id`：已就绪模型的 sha256（异步下载的记录 id 在就绪后也可用）。
- 错误：400 类型/options 不合法；404 模型或校准集不存在；409 模型/校准集尚未就绪或下载失败。
- TensorRT 任务（`tensorrt_build` / `tensorrt_ptq`）走 GPU 信号量，**未经真机验证**。""",
        responses={
            202: {"model": Job, "description": "已入队"},
            **D.errors(400, 401, 404, 409, 422),
        },
    )
    def create_job(body: Annotated[JobCreate, Body(openapi_examples=D.JOB_EXAMPLES)]):
        backend = registry.for_type(body.type)
        if backend is None:
            raise bad_request(f"未知任务类型 {body.type!r}，已注册类型: {registry.types()}")
        sha, rec = models.resolve_ready(body.model_id)
        if sha is None:
            if rec is None:
                raise not_found("模型不存在")
            if rec["status"] == "failed":
                raise conflict(f"模型下载失败，无法创建任务：{rec.get('error')}")
            raise conflict("模型尚未就绪（status=downloading），请等待下载完成")
        if body.calibration_id:
            cal = calibs.get(body.calibration_id)
            if cal is None:
                raise not_found("校准集不存在")
            if cal.get("status", "ready") != "ready":
                raise conflict(f"校准集尚未就绪（status={cal['status']}），请等待下载完成")
        try:
            options = backend.validate(body.type, dict(body.options))
        except OptionsError as e:
            raise bad_request(f"options 不合法: {e}") from e
        return manager.submit(body.type, sha, body.calibration_id, options)

    @api.get(
        "/jobs",
        tags=[D.TAG_JOBS],
        summary="列出任务",
        description="按创建时间倒序，可按 status / type 过滤。",
        responses={200: {"model": JobList}, **D.errors(401, 422)},
    )
    def list_jobs(
        status: str | None = None,
        type: str | None = None,
        limit: int = Query(50, ge=1, le=500),
    ):
        return {"jobs": store.list(status=status, type_=type, limit=limit)}

    def _job(job_id: str):
        j = store.get(job_id)
        if j is None:
            raise not_found("任务不存在")
        return j

    @api.get(
        "/jobs/{job_id}",
        tags=[D.TAG_JOBS],
        summary="查询任务状态与结果",
        description="`status`：queued → running → succeeded / failed / cancelled。成功时 `result` "
        "为后端摘要（精度对比、测速等）；失败时 `error` 与 `error_reason`"
        "（timeout / server_restarted / backend_error 等）。",
        responses={200: {"model": Job}, **D.errors(401, 404)},
    )
    def get_job(job_id: str):
        return _job(job_id)

    @api.get(
        "/jobs/{job_id}/logs",
        response_class=PlainTextResponse,
        tags=[D.TAG_JOBS],
        summary="任务日志（纯文本）",
        description="返回任务日志最后 `tail` 行（text/plain）。",
        responses={200: {"content": {"text/plain": {}}}, **D.errors(401, 404, 422)},
    )
    def get_logs(job_id: str, tail: int = Query(200, ge=1, le=100000)):
        _job(job_id)
        return PlainTextResponse(manager.tail_log(job_id, tail))

    @api.get(
        "/jobs/{job_id}/artifacts",
        tags=[D.TAG_JOBS],
        summary="列出任务产物",
        description="产物文件名、字节数与 sha256。",
        responses={200: {"model": ArtifactList}, **D.errors(401, 404)},
    )
    def list_artifacts(job_id: str):
        _job(job_id)
        return {"artifacts": manager.list_artifacts(job_id)}

    @api.get(
        "/jobs/{job_id}/artifacts/{name}",
        tags=[D.TAG_JOBS],
        summary="下载任务产物",
        description="以附件形式下载单个产物（文件名只允许单层安全字符，否则 400）。",
        response_class=FileResponse,
        responses={
            200: {
                "description": "产物文件",
                "content": {
                    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
                },
            },
            **D.errors(400, 401, 404),
        },
    )
    def get_artifact(job_id: str, name: str):
        _job(job_id)
        p = manager.artifact_path(job_id, name)
        return FileResponse(p, filename=p.name)

    @api.post(
        "/jobs/{job_id}/cancel",
        tags=[D.TAG_JOBS],
        summary="取消任务",
        description="取消排队中或运行中的任务（运行中会杀掉整个子进程组），返回任务当前状态。"
        "已结束的任务返回 409。",
        responses={200: {"model": Job}, **D.errors(401, 404, 409)},
    )
    def cancel_job(job_id: str):
        return manager.cancel(job_id)

    @api.delete(
        "/jobs/{job_id}",
        status_code=204,
        tags=[D.TAG_JOBS],
        summary="删除任务",
        description="删除已结束任务的记录、日志与产物，返回 204。"
        "未结束的任务返回 409（请先取消）。",
        responses=D.errors(401, 404, 409),
    )
    def delete_job(job_id: str):
        manager.delete(job_id)

    app.include_router(api)
    mount_static(app, static_dir)
    return app
