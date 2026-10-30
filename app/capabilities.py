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


def _spec_found(name: str) -> bool:
    import importlib.util

    def f():
        return importlib.util.find_spec(name) is not None

    return bool(_safe(f, False))


def tensorrt_info(root: str) -> dict[str, Any]:
    """TensorRT 环境探测（绝不抛异常；字段缺失即不可用）。"""
    import os

    base = {"root": root, "root_exists": False, "trtexec": None, "python_version": None}

    def f():
        from .backends.tensorrt_backend import probe_gpus, version_from_root

        r = Path(root)
        trtexec = r / "bin" / "trtexec"
        which = shutil.which("trtexec")
        exe = str(trtexec) if trtexec.exists() else which
        gpus = _safe(probe_gpus, [])
        return {
            "root": root,
            "root_exists": r.is_dir(),
            "trtexec": exe,
            "trtexec_executable": bool(exe and os.access(exe, os.X_OK)),
            "version": _safe(lambda: version_from_root(r)),
            "python_version": _mod_version("tensorrt"),
            "python_bindings": _spec_found("tensorrt"),
            "cuda_python": _spec_found("cuda.cudart") or _spec_found("cuda.bindings"),
            "pycuda": _spec_found("pycuda"),
            "gpus": gpus,
        }

    return _safe(f, base)


def openvino_info() -> dict[str, Any]:
    """OpenVINO/NNCF 探测：版本、API 模式（modern/legacy/none）、可用设备；绝不抛异常。"""
    from . import ov_compat

    info = _safe(ov_compat.detect)
    version = info.version if info else None
    out: dict[str, Any] = {
        "version": version,
        "api": info.mode if info and info.installed else None,
        "devices": _safe(ov_compat.available_devices, []) if version else [],
        "nncf": False,
        "nncf_version": None,
    }
    nv = _mod_version("nncf")
    out["nncf"], out["nncf_version"] = nv is not None, nv
    if info and info.reason and info.installed:
        out["reason"] = info.reason
    return out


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
