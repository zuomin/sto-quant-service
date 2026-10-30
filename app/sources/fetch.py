"""来源分发：远端（oss/url）下载到文件 / 校准集目录。本地来源由 local.py 同步处理。"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from ..config import Settings
from ..errors import ApiError, bad_request
from ..security import UnsafeZipError, safe_extract_zip
from . import oss_object
from .http_download import check_url, download_to_file, redact_url
from .progress import Budget
from .spec import LocalSource, OssSource, UrlSource


def preflight(source: OssSource | UrlSource, settings: Settings, *, calibration: bool) -> dict:
    """同步前置检查，返回可持久化的 provenance（不含任何密钥/签名查询串）。"""
    if isinstance(source, OssSource):
        oss_object.preflight(source, settings)
        if calibration and not (
            source.object.endswith("/") or source.object.lower().endswith(".zip")
        ):
            raise bad_request("校准集的 object 必须是 .zip 对象，或以 / 结尾的前缀")
        if not calibration and source.object.endswith("/"):
            raise bad_request("模型的 object 不能以 / 结尾")
        return oss_object.provenance(source, settings)
    if isinstance(source, UrlSource):
        t = check_url(source.url, settings)
        path = urlsplit(source.url).path
        if calibration and not path.lower().endswith(".zip"):
            raise bad_request("校准集直链必须指向 .zip 文件")
        return {"type": "url", "host": t.host, "path_redacted": redact_url(source.url)}
    raise TypeError(source)  # pragma: no cover


def basename_of(source: OssSource | UrlSource | LocalSource) -> str:
    if isinstance(source, OssSource):
        return source.object.rsplit("/", 1)[-1]
    if isinstance(source, UrlSource):
        return urlsplit(source.url).path.rsplit("/", 1)[-1]
    return Path(source.path).name


def fetch_to_file(
    source: OssSource | UrlSource, dest: Path, settings: Settings, budget: Budget
) -> int:
    if isinstance(source, OssSource):
        return oss_object.download_object(source, dest, settings, budget)
    if isinstance(source, UrlSource):
        return download_to_file(source.url, dest, settings, budget=budget)
    raise TypeError(source)  # pragma: no cover


def _extract(zip_path: Path, out_dir: Path, settings: Settings) -> tuple[int, int]:
    try:
        return safe_extract_zip(
            zip_path,
            out_dir,
            max_files=settings.max_calib_files,
            max_total_bytes=settings.max_calib_bytes,
            max_ratio=settings.max_calib_ratio,
        )
    except UnsafeZipError as e:
        raise ApiError(400, f"校准集 zip 不合法: {e}") from None


def fetch_calibration(
    source: OssSource | UrlSource, work_dir: Path, settings: Settings, budget: Budget
) -> tuple[int, int]:
    """下载校准集到 work_dir/images；返回 (图片数, 字节数)。zip 走安全解压，前缀只拉图片。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    images = work_dir / "images"
    if isinstance(source, OssSource) and source.object.endswith("/"):
        return oss_object.download_prefix(
            source, images, settings, budget, max_bytes=settings.max_calib_bytes
        )
    zip_path = work_dir / "source.zip"
    try:
        fetch_to_file(source, zip_path, settings, budget)
        return _extract(zip_path, images, settings)
    finally:
        zip_path.unlink(missing_ok=True)
