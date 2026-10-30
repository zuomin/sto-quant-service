"""本地路径来源：必须落在 QS_ALLOWED_MODEL_ROOTS 内（复用 resolve_under_roots 的检查）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Settings
from ..errors import bad_request
from ..security import resolve_under_roots
from .spec import LocalSource


def resolve_model_file(spec: LocalSource, settings: Settings) -> Path:
    p = resolve_under_roots(spec.path, settings.allowed_model_roots)
    if not p.is_file():
        raise bad_request("local 路径必须是文件")
    return p


def resolve_calibration_path(spec: LocalSource, settings: Settings) -> Path:
    p = resolve_under_roots(spec.path, settings.allowed_model_roots)
    if p.is_dir() or (p.is_file() and p.suffix.lower() == ".zip"):
        return p
    raise bad_request("local 路径必须是图片目录或 .zip 文件")


def provenance(path: Path) -> dict[str, Any]:
    return {"type": "local", "path": str(path)}
