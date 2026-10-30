"""阿里云 OSS 对象下载（oss2，惰性导入）。

凭证只来自服务端配置（QS_OSS_*），请求体里永远不接受凭证。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from ..config import Settings
from ..errors import ApiError, bad_request, too_large
from ..security import IMAGE_EXTS
from .http_download import _host_allowed
from .progress import Budget, DownloadCancelled
from .spec import OssSource

log = logging.getLogger("sto_quant.oss")
INSTALL_HINT = "服务器未安装 OSS SDK，请执行 pip install oss2（或 pip install '.[oss]'）"


def _import_oss2():
    try:
        import oss2
        import oss2.exceptions  # noqa: F401
    except ImportError:
        raise ApiError(503, INSTALL_HINT) from None
    return oss2


def resolve_endpoint(spec: OssSource, settings: Settings) -> str:
    """请求里的 endpoint/region 必须符合下载主机白名单（防止把服务端凭证发往任意主机）。"""
    if spec.endpoint:
        host = spec.endpoint.lower()
    elif spec.region:
        host = f"oss-{re.sub(r'^oss-', '', spec.region.lower())}.aliyuncs.com"
    else:
        return settings.oss_endpoint
    if not _host_allowed(host, settings.allowed_download_hosts):
        raise ApiError(403, "OSS endpoint 不在允许范围内（QS_ALLOWED_DOWNLOAD_HOSTS）")
    return host


def preflight(spec: OssSource, settings: Settings) -> tuple[str, str]:
    """同步前置检查，返回 (bucket, endpoint)。失败直接给 4xx/503，避免排队后才失败。"""
    bucket = spec.bucket or settings.oss_default_bucket
    if not bucket:
        raise bad_request("未指定 bucket，且服务器未配置 QS_OSS_DEFAULT_BUCKET")
    if settings.oss_allowed_buckets and bucket not in settings.oss_allowed_buckets:
        raise ApiError(403, f"bucket {bucket!r} 不在允许列表（QS_OSS_ALLOWED_BUCKETS）内")
    if not settings.oss_access_key_id or not settings.oss_access_key_secret:
        raise ApiError(
            503, "服务器未配置 OSS 凭证（QS_OSS_ACCESS_KEY_ID / QS_OSS_ACCESS_KEY_SECRET）"
        )
    endpoint = resolve_endpoint(spec, settings)
    _import_oss2()
    return bucket, endpoint


def provenance(spec: OssSource, settings: Settings) -> dict[str, Any]:
    bucket = spec.bucket or settings.oss_default_bucket
    return {
        "type": "oss",
        "bucket": bucket,
        "object": spec.object,
        "host": resolve_endpoint(spec, settings),
    }


def _bucket(spec: OssSource, settings: Settings):
    bucket, endpoint = preflight(spec, settings)
    oss2 = _import_oss2()
    if settings.oss_security_token:
        auth = oss2.StsAuth(
            settings.oss_access_key_id, settings.oss_access_key_secret, settings.oss_security_token
        )
    else:
        auth = oss2.Auth(settings.oss_access_key_id, settings.oss_access_key_secret)
    return oss2.Bucket(
        auth, f"https://{endpoint}", bucket, connect_timeout=settings.download_connect_timeout
    )


def _map_error(e: Exception, oss2) -> ApiError:
    exc = oss2.exceptions
    name = type(e).__name__
    if isinstance(e, getattr(exc, "NoSuchKey", ())) or name == "NoSuchKey":
        return ApiError(404, "OSS 对象不存在")
    if isinstance(e, getattr(exc, "NoSuchBucket", ())) or name == "NoSuchBucket":
        return ApiError(404, "OSS Bucket 不存在")
    status = getattr(e, "status", None)
    if isinstance(e, getattr(exc, "AccessDenied", ())) or name == "AccessDenied" or status == 403:
        return ApiError(
            403, "OSS 访问被拒绝：服务端凭证无权读取该对象（需要 oss:GetObject/oss:ListObjects）"
        )
    if status == 404:
        return ApiError(404, "OSS 对象不存在")
    if isinstance(e, getattr(exc, "RequestError", ())) or name in ("RequestError", "ClientError"):
        return ApiError(502, "连接 OSS 失败（网络/endpoint）")
    return ApiError(502, f"OSS 请求失败（{name}）")


def _oss_call(oss2, fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (ApiError, DownloadCancelled):
        raise
    except Exception as e:  # noqa: BLE001 - 统一映射，不回显原始文案
        if isinstance(e, getattr(oss2.exceptions, "OssError", ())) or hasattr(e, "status"):
            raise _map_error(e, oss2) from None
        if isinstance(e, TimeoutError):
            raise ApiError(504, "访问 OSS 超时") from None
        if isinstance(e, OSError):
            raise ApiError(502, "连接 OSS 失败（网络/endpoint）") from None
        raise


def download_object(spec: OssSource, dest: Path, settings: Settings, budget: Budget) -> int:
    if spec.object.endswith("/"):
        raise bad_request("object 不能以 / 结尾（前缀仅用于校准集）")
    oss2 = _import_oss2()
    bucket = _bucket(spec, settings)
    log.info("OSS 下载开始 %s", provenance(spec, settings))
    try:
        head = _oss_call(oss2, bucket.head_object, spec.object)
        size = getattr(head, "content_length", None)
        if isinstance(size, int):
            budget.check(size)
        _oss_call(
            oss2,
            bucket.get_object_to_file,
            spec.object,
            str(dest),
            progress_callback=budget.callback(),
        )
        total = dest.stat().st_size
        budget.check(total)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return total


def download_prefix(
    spec: OssSource, out_dir: Path, settings: Settings, budget: Budget, *, max_bytes: int
) -> tuple[int, int]:
    """把前缀下的图片对象平铺下载到 out_dir（000000.ext ...）。返回 (张数, 总字节)。

    前缀是字面字符串前缀（OSS 无真正目录）：`calib/` 会匹配 `calib/a.png`、`calib/x/b.png`，
    但不匹配 `calib2/c.png`。仅下载图片扩展名的对象，跳过其余对象与"目录占位"对象。
    """
    prefix = spec.object
    oss2 = _import_oss2()
    bucket = _bucket(spec, settings)
    limit = min(spec.max_total_bytes or max_bytes, max_bytes)
    out_dir.mkdir(parents=True, exist_ok=True)
    it_cls = getattr(oss2, "ObjectIteratorV2", None) or oss2.ObjectIterator
    count = 0
    total = 0
    try:
        for obj in _oss_iter(oss2, it_cls(bucket, prefix=prefix)):
            key = obj.key
            ext = Path(key).suffix.lower()
            if key.endswith("/") or ext not in IMAGE_EXTS:
                continue
            count += 1
            if count > spec.max_objects:
                raise bad_request(f"前缀下图片对象数超过 max_objects={spec.max_objects}")
            size = getattr(obj, "size", None)
            if isinstance(size, int) and total + size > limit:
                raise too_large("前缀下图片总大小超过上限（max_total_bytes）")
            budget.check()
            target = out_dir / f"{count - 1:06d}{ext}"
            sub = budget.with_limit(limit)
            _oss_call(
                oss2,
                bucket.get_object_to_file,
                key,
                str(target),
                progress_callback=sub.callback(total),
            )
            total += target.stat().st_size
            if total > limit:
                raise too_large("前缀下图片总大小超过上限（max_total_bytes）")
    except BaseException:
        for p in out_dir.glob("*"):
            p.unlink(missing_ok=True)
        raise
    if count == 0:
        raise bad_request("OSS 前缀下没有可用的图片对象")
    return count, total


def _oss_iter(oss2, iterator):
    it = iter(iterator)
    while True:
        try:
            yield next(it)
        except StopIteration:
            return
        except (ApiError, DownloadCancelled):
            raise
        except Exception as e:  # noqa: BLE001
            if isinstance(e, getattr(oss2.exceptions, "OssError", ())) or hasattr(e, "status"):
                raise _map_error(e, oss2) from None
            raise
