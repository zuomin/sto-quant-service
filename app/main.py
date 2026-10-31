"""FastAPI 应用工厂。"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import capabilities
from .backends.base import OptionsError
from .backends.registry import BackendRegistry, build_default_registry
from .config import Settings
from .errors import ApiError, bad_request, conflict, not_found
from .jobs.models import JobCreate
from .jobs.runner import JobManager
from .jobs.store import JobStore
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

    @api.post("/models")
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

    @api.get("/models")
    def list_models():
        items = [_model_view(m) for m in models.list()]
        items += [_model_view(r) for r in models.list_pending() if r["status"] != "ready"]
        return {"models": items}

    @api.get("/models/{model_id}")
    def get_model(model_id: str):
        m = _find_model(model_id)
        if m is None:
            raise not_found("模型不存在")
        return _model_view(m)

    @api.delete("/models/{model_id}", status_code=204)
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

    @api.post("/calibration-sets")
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

    @api.get("/calibration-sets")
    def list_calibrations():
        return {"calibration_sets": [_calib_view(m) for m in calibs.list()]}

    @api.get("/calibration-sets/{cid}")
    def get_calibration(cid: str):
        m = calibs.get(cid)
        if m is None:
            raise not_found("校准集不存在")
        return _calib_view(m)

    @api.delete("/calibration-sets/{cid}", status_code=204)
    def delete_calibration(cid: str):
        m = calibs.get(cid)
        if m is None:
            raise not_found("校准集不存在")
        if m.get("status", "ready") == "ready":
            raise conflict("已就绪的校准集不支持删除")
        downloads.cancel(f"calib:{cid}")
        calibs.delete(cid)

    # ---- jobs ----
    @api.post("/jobs", status_code=202)
    def create_job(body: JobCreate):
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
    mount_static(app, static_dir)
    return app
