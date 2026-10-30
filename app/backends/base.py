"""后端插件接口。后续 ort / tensorrt / openvino 后端实现 `Backend` 协议即可。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class OptionsError(ValueError):
    """Backend.validate 发现 options 不合法时抛出，消息会作为 400 的中文说明返回。"""


class JobCancelled(Exception):
    """后端可在检测到取消时抛出（或直接返回）；runner 会把任务标记为 cancelled。"""


class JobTimeout(Exception):
    pass


@dataclass
class JobResult:
    """summary 为 JSON 可序列化的摘要；产物请写到 ctx.artifacts_dir（平铺文件）。"""

    summary: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Backend(Protocol):
    name: str
    job_types: Sequence[str]
    requires_gpu: bool

    def capabilities(self) -> dict[str, Any]:
        """环境能力探测；尽力而为，绝不抛异常。"""
        ...

    def validate(self, job_type: str, options: dict[str, Any]) -> dict[str, Any]:
        """校验并规范化 options（可补默认值）；非法抛 OptionsError。"""
        ...

    def run(self, ctx: JobContext) -> JobResult:
        """执行任务。应周期性检查 ctx.is_cancelled()；子进程请用 ctx.run_subprocess。"""
        ...


class JobContext:
    """由 runner 构造并交给 Backend.run。"""

    def __init__(
        self,
        *,
        job_id: str,
        job_type: str,
        model_path: Path,
        calibration_dir: Path | None,
        workdir: Path,
        options: dict[str, Any],
        log_fn: Callable[[str], None],
        timeout_seconds: float,
        extra: Mapping[str, Any] | None = None,
    ):
        self.job_id = job_id
        self.job_type = job_type
        self.model_path = model_path
        self.calibration_dir = calibration_dir
        self.workdir = workdir
        self.artifacts_dir = workdir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.options = options
        self.extra = dict(extra or {})
        self._log = log_fn
        self._cancel = threading.Event()
        self._timed_out = threading.Event()
        self._deadline = time.monotonic() + timeout_seconds
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    # ---- 日志/状态 ----
    def log(self, msg: str) -> None:
        self._log(msg)

    def is_cancelled(self) -> bool:
        """用户取消或整体超时都视为需要中止。"""
        return self._cancel.is_set() or self.timed_out

    @property
    def timed_out(self) -> bool:
        if self._timed_out.is_set():
            return True
        if time.monotonic() > self._deadline:
            self._timed_out.set()
        return self._timed_out.is_set()

    @property
    def user_cancelled(self) -> bool:
        return self._cancel.is_set()

    def request_cancel(self) -> None:
        self._cancel.set()
        self.kill_all()

    def mark_timed_out(self) -> None:
        self._timed_out.set()
        self.kill_all()

    # ---- 子进程 ----
    def kill_all(self) -> None:
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            _kill_group(p)

    def run_subprocess(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        capture: list[str] | None = None,
    ) -> int:
        """运行子进程（独立进程组），输出逐行写入任务日志。

        取消/超时会杀掉整个进程组并抛 JobCancelled / JobTimeout；正常结束返回退出码
        （非 0 不抛异常，由后端决定如何处理）。传入 capture 列表时，输出行也会追加进去。
        """
        if self.is_cancelled():
            raise JobTimeout() if self.timed_out else JobCancelled()
        self.log(f"$ {' '.join(map(str, cmd))}")
        full_env = dict(os.environ)
        if env:
            full_env.update(env)
        proc = subprocess.Popen(
            list(map(str, cmd)),
            cwd=str(cwd or self.workdir),
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            text=True,
            errors="replace",
            bufsize=1,
        )
        with self._lock:
            self._procs.add(proc)

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip("\n")
                if capture is not None:
                    capture.append(text)
                self._log(text)

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        local_deadline = time.monotonic() + timeout if timeout else None
        local_timeout = False
        try:
            while proc.poll() is None:
                if self.is_cancelled():
                    break
                if local_deadline and time.monotonic() > local_deadline:
                    local_timeout = True
                    break
                time.sleep(0.1)
            if proc.poll() is None:
                _kill_group(proc)
            proc.wait()
            t.join(timeout=5)
        finally:
            with self._lock:
                self._procs.discard(proc)
        if self.user_cancelled:
            raise JobCancelled()
        if self.timed_out or local_timeout:
            raise JobTimeout()
        return int(proc.returncode)


def _kill_group(proc: subprocess.Popen) -> None:
    """先 SIGTERM 进程组，宽限 3 秒后 SIGKILL。"""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.monotonic() + 3
    while time.monotonic() < end:
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)  # 清理可能残留的子孙进程
    except ProcessLookupError:
        pass
