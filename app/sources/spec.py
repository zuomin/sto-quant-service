"""source 的数据模型与解析（含字符串自动识别）。

错误信息一律不回显请求中的 URL/密钥，只指出字段名。
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from ..errors import ApiError

_BUCKET = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_ENDPOINT = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_REGION = re.compile(r"^(oss-)?[a-z0-9-]{2,40}$")

FORMS_HINT = (
    "source 支持三种形式：本地绝对路径（/abs/path）、OSS（oss://bucket/key 或 "
    '{"type":"oss","bucket":...,"object":...}）、https 直链（https://...）'
)


def _has_ctl_or_space(v: str) -> bool:
    return any(ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\" for c in v)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LocalSource(_Base):
    type: Literal["local"]
    path: str = Field(min_length=1, max_length=4096)

    @field_validator("path")
    @classmethod
    def _abs(cls, v: str) -> str:
        if "\x00" in v or not v.startswith("/"):
            raise ValueError("path 必须是服务器上的绝对路径")
        return v


class OssSource(_Base):
    type: Literal["oss"]
    bucket: str | None = None  # 缺省时使用 QS_OSS_DEFAULT_BUCKET
    object: str = Field(min_length=1, max_length=1024)
    endpoint: str | None = None
    region: str | None = None
    max_objects: int = Field(default=2000, ge=1, le=100000)  # 仅校准集前缀
    max_total_bytes: int | None = Field(default=None, ge=1)  # 仅校准集前缀

    @field_validator("bucket")
    @classmethod
    def _bucket_ok(cls, v: str | None) -> str | None:
        if v is not None and not _BUCKET.match(v):
            raise ValueError("bucket 名称不合法")
        return v

    @field_validator("object")
    @classmethod
    def _object_ok(cls, v: str) -> str:
        if "\x00" in v or v.startswith("/"):
            raise ValueError("object 不合法（不能以 / 开头）")
        return v

    @field_validator("endpoint")
    @classmethod
    def _endpoint_ok(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = re.sub(r"^https://", "", v)
        if not _ENDPOINT.match(v):
            raise ValueError("endpoint 不合法")
        return v

    @field_validator("region")
    @classmethod
    def _region_ok(cls, v: str | None) -> str | None:
        if v is not None and not _REGION.match(v):
            raise ValueError("region 不合法")
        return v


class UrlSource(_Base):
    type: Literal["url"]
    url: str = Field(min_length=8, max_length=8192)

    @field_validator("url")
    @classmethod
    def _url_ok(cls, v: str) -> str:
        if _has_ctl_or_space(v):
            raise ValueError("url 含非法字符")
        try:
            u = urlsplit(v)
            _ = u.port
        except ValueError:
            raise ValueError("url 不合法") from None
        if u.scheme not in ("https", "http") or not u.hostname:
            raise ValueError("url 必须是 https 链接")
        if u.username is not None or u.password is not None or "@" in u.netloc:
            raise ValueError("url 不允许包含用户名/密码")
        return v


Source = Annotated[LocalSource | OssSource | UrlSource, Field(discriminator="type")]
_adapter: TypeAdapter[Any] = TypeAdapter(Source)


def _from_string(raw: str) -> LocalSource | OssSource | UrlSource:
    if raw.startswith("oss://"):
        rest = raw[len("oss://") :]
        bucket, _, key = rest.partition("/")
        if not bucket or not key:
            raise ApiError(400, "oss:// 链接格式应为 oss://bucket/object。" + FORMS_HINT)
        return OssSource(type="oss", bucket=bucket, object=key)
    if raw.startswith("https://"):
        return UrlSource(type="url", url=raw)
    if raw.startswith("/"):
        return LocalSource(type="local", path=raw)
    raise ApiError(400, "无法识别的 source。" + FORMS_HINT)


def _fields_of(e: ValidationError) -> str:
    names = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err.get("loc", []) if x not in ("local", "oss", "url"))
        names.append(f"{loc or 'source'}（{err.get('type', '')}）")
    return "、".join(dict.fromkeys(names))


def parse_source(raw: Any) -> LocalSource | OssSource | UrlSource:
    """解析 source：dict（按 type 判别）或字符串（自动识别）。失败抛 ApiError(400)。"""
    try:
        if isinstance(raw, str):
            return _from_string(raw.strip())
        if isinstance(raw, dict):
            if raw.get("type") not in ("local", "oss", "url"):
                raise ApiError(400, "source.type 必须是 local / oss / url 之一。" + FORMS_HINT)
            return _adapter.validate_python(raw)
    except ValidationError as e:
        raise ApiError(400, f"source 不合法，请检查字段：{_fields_of(e)}") from None
    raise ApiError(400, "source 必须是对象或字符串。" + FORMS_HINT)
