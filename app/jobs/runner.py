"""任务管理器：线程池 + 信号量，取消/超时杀进程组，状态流转。"""

from __future__ import annotations

import hashlib
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..backends.base import JobCancelled, JobContext, JobTimeout
from ..backends.registry import BackendRegistry
from ..config import Settings
from ..errors import conflict, not_found
from ..security import safe_artifact_name
from ..storage import CalibrationStore, ModelStore
from .models import FINISHED, Job, JobStatus
from .store import JobStore, now_iso


class JobManager:
    def __init__(
        self,
        settings: Settings,
        store: JobStore,
        registry: BackendRegistry,
        models: ModelStore,
        calibrations: CalibrationStore,
    ):
        self.settings = settings
        self.store = store
        self.registry = registry
        self.models = models
        self.calibrations = calibrations
        self.jobs_dir = settings.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs, thread_name_prefix="qs-job"
        )
        self.gpu_sem = threading.BoundedSemaphore(settings.max_gpu_jobs)
        self._ctxs: dict[str, JobContext] = {}
        self._pending_cancel: set[str] = set()
        self._lock = threading.Lock()
        self.recovered = store.recover_stale()

    def shutdown(self) -> None:
        with self._lock:
            ctxs = list(self._ctxs.values())
        for c in ctxs:
            c.request_cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)

    # ---- 路径 ----
    def workdir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def log_path(self, job_id: str) -> Path:
        return self.workdir(job_id) / "job.log"

    def artifacts_dir(self, job_id: str) -> Path:
        return self.workdir(job_id) / "artifacts"

    # ---- API ----
    def submit(self, job_type: str, model_id: str, calibration_id: str | None, options: dict):
        job_id = uuid.uuid4().hex
        self.workdir(job_id).mkdir(parents=True)
        job = self.store.create(job_id, job_type, model_id, calibration_id, options)
        self.pool.submit(self._worker, job_id)
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise not_found("任务不存在")
        if job.status in FINISHED:
            raise conflict("任务已结束，无法取消")
        with self._lock:
            ctx = self._ctxs.get(job_id)
            if ctx is None:
                self._pending_cancel.add(job_id)
        if ctx is not None:
            ctx.request_cancel()  # 运行中：worker 负责落库
        else:
            # 排队中（或正在等待 GPU）：直接转 cancelled，worker 取到后会跳过
            self.store.transition(
                job_id,
                (JobStatus.queued,),
                JobStatus.cancelled,
                error="用户取消",
                reason="cancelled",
            )
        return self.store.get(job_id)  # type: ignore[return-value]

    def delete(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None:
            raise not_found("任务不存在")
        if job.status not in FINISHED:
            raise conflict("任务尚未结束，请先取消")
        shutil.rmtree(self.workdir(job_id), ignore_errors=True)
        self.store.delete(job_id)

    def tail_log(self, job_id: str, tail: int) -> str:
        p = self.log_path(job_id)
        if not p.exists():
            return ""
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            block = 64 * 1024
            data = b""
            pos = size
            while pos > 0 and data.count(b"\n") <= tail:
                step = min(block, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
        lines = data.decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:]) + ("\n" if lines else "")

    def list_artifacts(self, job_id: str) -> list[dict]:
        d = self.artifacts_dir(job_id)
        out = []
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and not p.is_symlink():
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for chunk in iter(lambda: f.read(1024 * 1024), b""):
                            h.update(chunk)
                    out.append({"name": p.name, "size": p.stat().st_size, "sha256": h.hexdigest()})
        return out

    def artifact_path(self, job_id: str, name: str) -> Path:
        safe_artifact_name(name)
        d = self.artifacts_dir(job_id).resolve()
        p = d / name
        if p.is_symlink() or not p.is_file() or p.resolve().parent != d:
            raise not_found("产物不存在")
        return p

    # ---- worker ----
    def _worker(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.status != JobStatus.queued:
            with self._lock:
                self._pending_cancel.discard(job_id)
            return
        backend = self.registry.for_type(job.type)
        logf = None
        log_lock = threading.Lock()
        try:
            self.workdir(job_id).mkdir(parents=True, exist_ok=True)
            logf = open(self.log_path(job_id), "a", encoding="utf-8", buffering=1)

            def log(msg: str) -> None:
                with log_lock:
                    if logf and not logf.closed:
                        logf.write(f"[{now_iso()}] {msg}\n")

            if backend is None:
                self.store.transition(
                    job_id,
                    (JobStatus.queued,),
                    JobStatus.failed,
                    error=f"后端未注册: {job.type}",
                    reason="backend_missing",
                )
                return
            ctx = JobContext(
                job_id=job_id,
                job_type=job.type,
                model_path=self.models.path(job.model_id),
                calibration_dir=(
                    self.calibrations.images_dir(job.calibration_id) if job.calibration_id else None
                ),
                workdir=self.workdir(job_id),
                options=job.options,
                log_fn=log,
                timeout_seconds=self.settings.job_timeout_seconds,
                extra={"settings": self.settings},
            )
            with self._lock:
                self._ctxs[job_id] = ctx
                if job_id in self._pending_cancel:
                    self._pending_cancel.discard(job_id)
                    ctx.request_cancel()
            gpu_held = False
            try:
                if backend.requires_gpu:
                    while not self.gpu_sem.acquire(timeout=0.2):
                        if ctx.is_cancelled():
                            break
                    else:
                        gpu_held = True
                    if not gpu_held:
                        self._finish_cancelled(job_id, ctx, queued=True)
                        return
                if ctx.user_cancelled:
                    self._finish_cancelled(job_id, ctx, queued=True)
                    return
                if not self.store.transition(job_id, (JobStatus.queued,), JobStatus.running):
                    return  # 排队期间已被取消
                # 整体超时看门狗
                timer = threading.Timer(self.settings.job_timeout_seconds, ctx.mark_timed_out)
                timer.daemon = True
                timer.start()
                try:
                    log(f"任务开始 type={job.type}")
                    result = backend.run(ctx)
                    if ctx.user_cancelled:
                        raise JobCancelled()
                    if ctx.timed_out:
                        raise JobTimeout()
                    log("任务成功")
                    self.store.transition(
                        job_id, (JobStatus.running,), JobStatus.succeeded, result=result.summary
                    )
                except JobCancelled:
                    log("任务已取消")
                    self._finish_cancelled(job_id, ctx, queued=False)
                except JobTimeout:
                    self._fail_timeout(job_id, log)
                except BaseException as e:  # noqa: BLE001 - 后端任何异常都落库为 failed
                    if ctx.user_cancelled:
                        log("任务已取消")
                        self._finish_cancelled(job_id, ctx, queued=False)
                    elif ctx.timed_out:
                        self._fail_timeout(job_id, log)
                    else:
                        log(f"任务失败: {type(e).__name__}: {e}")
                        self.store.transition(
                            job_id,
                            (JobStatus.running,),
                            JobStatus.failed,
                            error=f"任务执行失败: {str(e)[:500]}",
                            reason="backend_error",
                        )
                finally:
                    timer.cancel()
                    ctx.kill_all()
            finally:
                if gpu_held:
                    self.gpu_sem.release()
                with self._lock:
                    self._ctxs.pop(job_id, None)
        except BaseException as e:  # noqa: BLE001
            self.store.transition(
                job_id,
                (JobStatus.queued, JobStatus.running),
                JobStatus.failed,
                error=f"内部错误: {type(e).__name__}",
                reason="internal_error",
            )
        finally:
            if logf:
                logf.close()

    def _finish_cancelled(self, job_id: str, ctx: JobContext, queued: bool) -> None:
        self.store.transition(
            job_id,
            (JobStatus.queued, JobStatus.running),
            JobStatus.cancelled,
            error="用户取消",
            reason="cancelled",
        )

    def _fail_timeout(self, job_id: str, log) -> None:
        log("任务超时")
        self.store.transition(
            job_id,
            (JobStatus.running,),
            JobStatus.failed,
            error=f"任务超过 {self.settings.job_timeout_seconds} 秒超时被终止",
            reason="timeout",
        )
