"""环境能力探测：全部尽力而为，绝不抛异常。"""

from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def _mod_version(name: str) -> str | None:
    def f():
        m = importlib.import_module(name)
        return str(getattr(m, "__version__", "unknown"))

    return _safe(f)


def onnxruntime_info() -> dict[str, Any]:
    def f():
        ort = importlib.import_module("onnxruntime")
        return {"version": ort.__version__, "providers": list(ort.get_available_providers())}

    return _safe(f, {"version": None, "providers": []})


def tensorrt_info(root: str) -> dict[str, Any]:
    def f():
        r = Path(root)
        trtexec = r / "bin" / "trtexec"
        which = shutil.which("trtexec")
        return {
            "root": root,
            "root_exists": r.is_dir(),
            "trtexec": str(trtexec) if trtexec.exists() else which,
            "python_version": _mod_version("tensorrt"),
        }

    return _safe(f, {"root": root, "root_exists": False, "trtexec": None, "python_version": None})


def openvino_info() -> dict[str, Any]:
    return {
        "version": _mod_version("openvino"),
        "nncf": _mod_version("nncf") is not None,
        "nncf_version": _mod_version("nncf"),
    }


def gpu_info() -> list[dict[str, str]] | None:
    def f():
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0], "memory": parts[1], "driver": parts[2]})
        return gpus or None

    return _safe(f)


def collect(settings, registry) -> dict[str, Any]:
    backends: dict[str, Any] = {}
    for b in registry.backends():
        caps = _safe(b.capabilities, {"error": "capabilities 探测失败"})
        backends[b.name] = {
            "job_types": list(b.job_types),
            "requires_gpu": b.requires_gpu,
            **(caps if isinstance(caps, dict) else {}),
        }
    return {
        "job_types": registry.types(),
        "environment": {
            "onnxruntime": onnxruntime_info(),
            "tensorrt": tensorrt_info(settings.tensorrt_root),
            "openvino": openvino_info(),
            "gpu": gpu_info(),
        },
        "backends": backends,
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_concurrent_jobs": settings.max_concurrent_jobs,
            "max_gpu_jobs": settings.max_gpu_jobs,
            "job_timeout_seconds": settings.job_timeout_seconds,
        },
    }
