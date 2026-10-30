"""FastAPI 应用工厂。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import capabilities
from .backends.base import OptionsError
from .backends.registry import BackendRegistry, build_default_registry
from .config import Settings
from .errors import ApiError, bad_request, not_found
from .jobs.models import JobCreate
from .jobs.runner import JobManager
from .jobs.store import JobStore
from .security import make_auth_dependency, resolve_under_roots, sanitize_filename
from .storage import CalibrationStore, ModelStore, spool_upload

log = logging.getLogger("sto_quant")
UPLOAD_PATHS = ("/api/v1/models", "/api/v1/calibration-sets")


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
    settings: Settings | None = None, registry: BackendRegistry | None = None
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

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        manager.shutdown()

    app = FastAPI(title="sto-quant-service", version="0.1.0", lifespan=lifespan)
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

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    auth = make_auth_dependency(settings.api_token, settings.allow_no_auth)
    api = APIRouter(prefix="/api/v1", dependencies=[Depends(auth)])

    @api.get("/capabilities")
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

    @api.post("/models")
    async def post_model(request: Request):
        if _is_json(request):
            body = await _body_json(request)
            sp = body.get("server_path")
            if not isinstance(sp, str) or not sp:
                raise bad_request("缺少 server_path")
            src = resolve_under_roots(sp, settings.allowed_model_roots)
            if not src.is_file():
                raise bad_request("server_path 必须是文件")
            meta = models.add_file(src, move=False, original_name=sanitize_filename(src.name))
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
        )
        return {k: m[k] for k in keys if k in m}

    @api.get("/models")
    def list_models():
        return {"models": [_model_view(m) for m in models.list()]}

    @api.get("/models/{model_id}")
    def get_model(model_id: str):
        m = models.get(model_id)
        if m is None:
            raise not_found("模型不存在")
        return _model_view(m)

    # ---- calibration sets ----
    @api.post("/calibration-sets")
    async def post_calibration(request: Request):
        if _is_json(request):
            body = await _body_json(request)
            sp = body.get("server_path")
            if not isinstance(sp, str) or not sp:
                raise bad_request("缺少 server_path")
            src = resolve_under_roots(sp, settings.allowed_model_roots)
            if not src.is_dir():
                raise bad_request("server_path 必须是目录")
            meta = calibs.add_dir(src)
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
        return JSONResponse(
            {k: meta[k] for k in ("calibration_id", "images", "bytes")}, status_code=201
        )

    @api.get("/calibration-sets/{cid}")
    def get_calibration(cid: str):
        m = calibs.get(cid)
        if m is None:
            raise not_found("校准集不存在")
        return {k: m[k] for k in ("calibration_id", "images", "bytes")}

    # ---- jobs ----
    @api.post("/jobs", status_code=202)
    def create_job(body: JobCreate):
        backend = registry.for_type(body.type)
        if backend is None:
            raise bad_request(f"未知任务类型 {body.type!r}，已注册类型: {registry.types()}")
        if models.get(body.model_id) is None:
            raise not_found("模型不存在")
        if body.calibration_id and calibs.get(body.calibration_id) is None:
            raise not_found("校准集不存在")
        try:
            options = backend.validate(body.type, dict(body.options))
        except OptionsError as e:
            raise bad_request(f"options 不合法: {e}") from e
        return manager.submit(body.type, body.model_id, body.calibration_id, options)

    @api.get("/jobs")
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

    @api.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return _job(job_id)

    @api.get("/jobs/{job_id}/logs", response_class=PlainTextResponse)
    def get_logs(job_id: str, tail: int = Query(200, ge=1, le=100000)):
        _job(job_id)
        return PlainTextResponse(manager.tail_log(job_id, tail))

    @api.get("/jobs/{job_id}/artifacts")
    def list_artifacts(job_id: str):
        _job(job_id)
        return {"artifacts": manager.list_artifacts(job_id)}

    @api.get("/jobs/{job_id}/artifacts/{name}")
    def get_artifact(job_id: str, name: str):
        _job(job_id)
        p = manager.artifact_path(job_id, name)
        return FileResponse(p, filename=p.name)

    @api.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return manager.cancel(job_id)

    @api.delete("/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str):
        manager.delete(job_id)

    app.include_router(api)
    return app
