"""鉴权、安全文件名/路径、安全 zip 解压。"""

from __future__ import annotations

import hmac
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .errors import ApiError, bad_request

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,199}$")


# ---------- 鉴权 ----------
def token_ok(expected: str, given: str | None) -> bool:
    if given is None:
        return False
    return hmac.compare_digest(expected.encode(), given.encode())


# 仅用于 OpenAPI：声明 components.securitySchemes.BearerAuth，让 Swagger UI 出现 Authorize 按钮。
# auto_error=False：它从不拒绝请求，真正的校验仍由下面的 dep 完成（错误格式/常量时间比较不变）。
bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="填入 QS_API_TOKEN（不带 Bearer 前缀），请求头为 Authorization: Bearer <令牌>",
)


def make_auth_dependency(token: str | None, allow_no_auth: bool):
    def dep(
        request: Request,
        _doc: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        authorization = request.headers.get("authorization")
        if token is None:
            if allow_no_auth:
                return
            raise ApiError(401, "服务未配置鉴权令牌")
        given = None
        if authorization and authorization.lower().startswith("bearer "):
            given = authorization[7:].strip()
        if not token_ok(token, given):
            raise ApiError(401, "未授权：缺少或错误的 Bearer 令牌")

    return dep


# ---------- 文件名/路径 ----------
def safe_artifact_name(name: str) -> str:
    """校验产物文件名：单层、无路径分隔、无 ..、字符白名单。"""
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not _SAFE_NAME.match(name)
    ):
        raise bad_request("非法的文件名")
    return name


def sanitize_filename(name: str | None, default: str = "upload") -> str:
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[^A-Za-z0-9._\-]", "_", base).lstrip(".-_") or default
    return base[:200]


def resolve_under_roots(path_str: str, roots: list[Path]) -> Path:
    """server_path 必须落在允许根目录内（解析符号链接后比较）。"""
    if not roots:
        raise ApiError(403, "服务器未配置 QS_ALLOWED_MODEL_ROOTS，不允许 server_path 注册")
    if "\x00" in path_str:
        raise bad_request("非法路径")
    try:
        p = Path(path_str).resolve(strict=True)
    except (OSError, RuntimeError) as e:
        raise ApiError(404, "server_path 指向的路径不存在") from e
    for r in roots:
        try:
            p.relative_to(r.resolve())
            return p
        except ValueError:
            continue
    raise ApiError(403, "server_path 不在允许的目录范围内")


# ---------- 安全 zip 解压 ----------
class UnsafeZipError(ValueError):
    pass


def _clean_member(name: str) -> PurePosixPath | None:
    if "\\" in name:
        raise UnsafeZipError(f"zip 条目含反斜杠: {name!r}")
    if "\x00" in name:
        raise UnsafeZipError("zip 条目含空字符")
    stripped = name.lstrip("/")  # 昆仑风格 zip：条目以 '/' 开头，按相对路径处理
    if re.match(r"^[A-Za-z]:", stripped):
        raise UnsafeZipError(f"zip 条目含盘符: {name!r}")
    parts = PurePosixPath(stripped).parts
    if ".." in parts:
        raise UnsafeZipError(f"zip 条目含 '..': {name!r}")
    parts = tuple(p for p in parts if p not in ("", "."))
    if not parts:
        return None
    return PurePosixPath(*parts)


def safe_extract_zip(
    zip_path: Path,
    dest: Path,
    *,
    max_files: int = 20000,
    max_total_bytes: int = 4 * 1024**3,
    max_ratio: int = 200,
    allowed_exts: set[str] | None = None,
) -> tuple[int, int]:
    """安全解压到 dest，返回 (文件数, 总字节)。非允许扩展名的文件被忽略（如 __MACOSX 垃圾）。

    拒绝：.. / 反斜杠 / 盘符 / 符号链接 / 加密条目 / 重复条目 / 超限（文件数、总字节、压缩比）。
    """
    allowed_exts = IMAGE_EXTS if allowed_exts is None else allowed_exts
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise UnsafeZipError("不是有效的 zip 文件") from e
    seen: set[str] = set()
    files = 0
    total = 0
    with zf:
        infos = zf.infolist()
        # 第一遍：只校验，不写盘
        plan: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        for info in infos:
            if info.flag_bits & 0x1:
                raise UnsafeZipError(f"zip 含加密条目: {info.filename!r}")
            mode = info.external_attr >> 16
            if mode and stat.S_ISLNK(mode):
                raise UnsafeZipError(f"zip 含符号链接: {info.filename!r}")
            rel = _clean_member(info.filename)
            if rel is None:
                continue
            if info.is_dir():
                continue
            key = str(rel)
            if key in seen:
                raise UnsafeZipError(f"zip 含重复条目: {key}")
            seen.add(key)
            if any(p.startswith("__MACOSX") or p == ".DS_Store" for p in rel.parts):
                continue
            if rel.suffix.lower() not in allowed_exts:
                continue
            files += 1
            if files > max_files:
                raise UnsafeZipError(f"zip 文件数超过上限 {max_files}")
            total += info.file_size
            if total > max_total_bytes:
                raise UnsafeZipError("zip 解压后总大小超过上限")
            if info.compress_size > 0 and info.file_size / info.compress_size > max_ratio:
                raise UnsafeZipError(f"zip 条目压缩比异常（疑似压缩炸弹）: {key}")
            plan.append((info, rel))
        # 第二遍：流式写入，并以实际字节数再次限制
        written_total = 0
        used: dict[str, int] = {}
        for info, rel in plan:
            # 平铺命名，避免目录结构冲突；保留原始相对路径信息用 _ 连接
            flat = "__".join(rel.parts)
            flat = re.sub(r"[^A-Za-z0-9._\-]", "_", flat)
            n = used.get(flat, 0)
            used[flat] = n + 1
            if n:
                flat = f"{n}_{flat}"
            target = (dest_root / flat).resolve()
            if target.parent != dest_root:
                raise UnsafeZipError("解压目标越界")
            with zf.open(info) as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    written_total += len(chunk)
                    if written_total > max_total_bytes:
                        raise UnsafeZipError("zip 解压后总大小超过上限")
                    out.write(chunk)
    if files == 0:
        raise UnsafeZipError("zip 中没有可用的图片文件")
    return files, written_total
