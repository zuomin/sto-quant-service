"""测试用假后端：仅在 QS_ENABLE_FAKE_BACKEND=1 或测试中显式注册。"""

from __future__ import annotations

import threading
import time
from typing import Any

from .base import JobContext, JobResult, OptionsError

_lock = threading.Lock()
active = 0
max_active = 0


def reset_counters() -> None:
    global active, max_active
    with _lock:
        active = max_active = 0


class FakeBackend:
    name = "fake"
    job_types = ("fake",)
    requires_gpu = False

    def capabilities(self) -> dict[str, Any]:
        return {"fake": True}

    def options_schema(self, job_type: str) -> dict[str, Any]:
        return {
            "type": "object",
            "description": "测试用假任务（仅 QS_ENABLE_FAKE_BACKEND=1 时注册）",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["ok", "fail", "sleep", "spawn"],
                    "default": "ok",
                },
                "seconds": {"type": "number", "minimum": 0, "default": 0.0},
                "pidfile": {"type": "string"},
            },
        }

    def job_type_doc(self, job_type: str) -> dict[str, Any]:
        return {
            "description": "测试用假任务，不做任何量化",
            "verification": "仅测试用",
            "requires_calibration": False,
        }

    def validate(self, job_type: str, options: dict[str, Any]) -> dict[str, Any]:
        mode = options.get("mode", "ok")
        if mode not in {"ok", "fail", "sleep", "spawn"}:
            raise OptionsError(f"未知 mode: {mode}")
        seconds = options.get("seconds", 0.0)
        if not isinstance(seconds, (int, float)) or seconds < 0:
            raise OptionsError("seconds 必须是非负数")
        return {**options, "mode": mode, "seconds": float(seconds)}

    def run(self, ctx: JobContext) -> JobResult:
        global active, max_active
        mode = ctx.options["mode"]
        seconds = ctx.options["seconds"]
        with _lock:
            active += 1
            max_active = max(max_active, active)
        try:
            ctx.log(f"fake start mode={mode}")
            if mode == "fail":
                raise RuntimeError("fake failure")
            if mode == "sleep":
                end = time.monotonic() + seconds
                while time.monotonic() < end and not ctx.is_cancelled():
                    time.sleep(0.02)
            elif mode == "spawn":
                pidfile = ctx.options.get("pidfile", str(ctx.workdir / "child.pid"))
                # 启动一个后台孙进程再等待，验证取消时整个进程组被杀
                script = f"sleep {int(seconds) or 60} & echo $! > '{pidfile}'; echo spawned; wait"
                code = ctx.run_subprocess(["sh", "-c", script])
                if code != 0:
                    raise RuntimeError(f"exit {code}")
            else:
                time.sleep(seconds)
            (ctx.artifacts_dir / "out.txt").write_text("hello", "utf-8")
            return JobResult(summary={"mode": mode, "model_bytes": ctx.model_path.stat().st_size})
        finally:
            with _lock:
                active -= 1


class FakeGpuBackend(FakeBackend):
    name = "fake_gpu"
    job_types = ("fake_gpu",)
    requires_gpu = True


def register_fakes(reg) -> None:
    reg.register(FakeBackend())
    reg.register(FakeGpuBackend())
