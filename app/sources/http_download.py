"""直链（通常是预签名链接）下载，带 SSRF 防护。

防护清单（每条都有测试，见 tests/test_ssrf_guard.py / tests/test_url_download.py）：
  * 只允许 https（QS_ALLOW_HTTP_DOWNLOADS=1 仅测试用）与 443 端口；
  * 主机必须匹配 QS_ALLOWED_DOWNLOAD_HOSTS（默认 *.aliyuncs.com）；
    URL 中不得有 userinfo/空白/反斜杠；
  * 解析主机，任一地址为私网/回环/链路本地/组播/保留/CGNAT（含 IPv4 映射 IPv6）即拒绝；
  * 连接固定到已校验的 IP（防 DNS rebinding），TLS 仍按原主机名校验证书与 SNI；
  * 手动跟随重定向，最多 3 跳，每一跳重做全部检查；
  * 超时：连接 10s、单次读 60s、总时限；大小上限同时检查 Content-Length 与流式计数；
  * Accept-Encoding: identity，按原始字节落盘，不按远端文件名命名；
  * 签名查询串绝不进入日志/异常/返回值：错误文案不含 URL，仅 redact_url() 的 scheme://host/path。
"""

from __future__ import annotations

import fnmatch
import http.client
import ipaddress
import logging
import socket
import ssl
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from ..config import Settings
from ..errors import ApiError
from .progress import Budget

log = logging.getLogger("sto_quant.download")

MAX_REDIRECTS = 3
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_DENIED_CODES = {401, 403, 404, 410}
EXPIRED_MSG = "下载链接已过期或无权限"

Resolver = Callable[[str, int], list[str]]


@dataclass
class Target:
    scheme: str
    host: str
    port: int
    path_query: str
    ips: list[str]


def redact_url(url: str) -> str:
    """只保留 scheme://host/path，丢弃 userinfo/query/fragment。"""
    try:
        u = urlsplit(url)
        host = u.hostname or ""
        port = f":{u.port}" if u.port and u.port not in (80, 443) else ""
        return f"{u.scheme}://{host}{port}{u.path}"
    except ValueError:
        return "<invalid-url>"


def default_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(i[4][0] for i in infos))


def _ip_is_public(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _host_allowed(host: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(host, p.lower()) for p in patterns)


def check_url(url: str, settings: Settings, resolver: Resolver | None = None) -> Target:
    """校验 URL 与解析结果；失败抛 ApiError（文案不含 URL）。"""
    resolver = resolver or default_resolver
    if any(ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\" for c in url):
        raise ApiError(400, "下载链接含非法字符")
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError:
        raise ApiError(400, "下载链接格式不合法") from None
    scheme = u.scheme.lower()
    if scheme == "http" and settings.allow_http_downloads:
        pass
    elif scheme != "https":
        raise ApiError(400, "仅支持 https 下载链接")
    if u.username is not None or u.password is not None or "@" in u.netloc:
        raise ApiError(400, "下载链接不允许包含用户名/密码")
    host = (u.hostname or "").lower().rstrip(".")
    if not host or not host.isascii():
        raise ApiError(400, "下载链接主机不合法")
    default_port = 443 if scheme == "https" else 80
    port = port or default_port
    if port != 443 and not settings.allow_http_downloads:
        raise ApiError(400, "下载链接仅允许 443 端口")
    if not _host_allowed(host, settings.allowed_download_hosts):
        raise ApiError(403, "下载链接的主机不在允许范围内（QS_ALLOWED_DOWNLOAD_HOSTS）")
    try:
        ips = resolver(host, port)
    except OSError:
        raise ApiError(400, "无法解析下载链接的主机名") from None
    if not ips:
        raise ApiError(400, "无法解析下载链接的主机名")
    # 测试开关：对白名单内主机跳过私网拦截（生产环境不要开启）
    if not settings.allow_http_downloads and not all(_ip_is_public(i) for i in ips):
        raise ApiError(403, "下载链接解析到内网/保留地址，已拒绝")
    path_query = (u.path or "/") + (f"?{u.query}" if u.query else "")
    return Target(scheme, host, port, path_query, ips)


# ---------------- 连接（固定到已校验 IP） ----------------
class _Resp:
    def __init__(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse):
        self._conn, self._resp = conn, resp
        self.status = resp.status

    def getheader(self, name: str, default=None):
        return self._resp.getheader(name, default)

    def read(self, n: int = -1) -> bytes:
        return self._resp.read(n)

    def close(self) -> None:
        try:
            self._resp.close()
        finally:
            self._conn.close()


def _connect_pinned(ips: list[str], port: int, connect_timeout: float, read_timeout: float):
    last: Exception | None = None
    for ip in ips:
        try:
            sock = socket.create_connection((ip, port), timeout=connect_timeout)
            sock.settimeout(read_timeout)
            return sock
        except OSError as e:
            last = e
    raise last or OSError("connect failed")


def default_opener(target: Target, headers: dict[str, str], settings: Settings) -> _Resp:
    ct, rt = settings.download_connect_timeout, settings.download_read_timeout

    if target.scheme == "https":
        ctx = ssl.create_default_context()

        class Conn(http.client.HTTPSConnection):
            def connect(self):
                sock = _connect_pinned(target.ips, target.port, ct, rt)
                self.sock = ctx.wrap_socket(sock, server_hostname=target.host)

        conn: http.client.HTTPConnection = Conn(target.host, target.port, timeout=ct, context=ctx)
    else:

        class PConn(http.client.HTTPConnection):
            def connect(self):
                self.sock = _connect_pinned(target.ips, target.port, ct, rt)

        conn = PConn(target.host, target.port, timeout=ct)
    try:
        conn.request("GET", target.path_query, headers=headers)
        return _Resp(conn, conn.getresponse())
    except BaseException:
        conn.close()
        raise


def open_checked(
    url: str,
    settings: Settings,
    *,
    resolver: Resolver | None = None,
    opener: Callable | None = None,
):
    """发起 GET，手动处理重定向（最多 3 跳，每跳重做校验）。返回 200 响应。"""
    opener = opener or default_opener
    current = url
    seen: set[str] = set()
    for hop in range(MAX_REDIRECTS + 1):
        if current in seen:
            raise ApiError(400, "下载链接出现重定向循环")
        seen.add(current)
        target = check_url(current, settings, resolver)
        headers = {
            "Host": target.host if target.port in (80, 443) else f"{target.host}:{target.port}",
            "Accept-Encoding": "identity",
            "User-Agent": "sto-quant-service",
        }
        try:
            resp = opener(target, headers, settings)
        except TimeoutError:
            raise ApiError(504, "连接下载服务器超时") from None
        except (OSError, http.client.HTTPException, ssl.SSLError):
            raise ApiError(502, "连接下载服务器失败") from None
        st = resp.status
        if st in _REDIRECT_CODES:
            loc = resp.getheader("Location")
            resp.close()
            if hop >= MAX_REDIRECTS:
                raise ApiError(400, f"下载链接重定向次数超过 {MAX_REDIRECTS} 次")
            if not loc:
                raise ApiError(502, "下载服务器返回了无效的重定向")
            current = urljoin(current, loc)
            continue
        if st == 200:
            return resp
        resp.close()
        if st in _DENIED_CODES:
            raise ApiError(400, EXPIRED_MSG)
        raise ApiError(502, f"下载服务器返回状态码 {st}")
    raise ApiError(400, f"下载链接重定向次数超过 {MAX_REDIRECTS} 次")  # pragma: no cover


def download_to_file(
    url: str,
    dest: Path,
    settings: Settings,
    *,
    budget: Budget,
    resolver: Resolver | None = None,
    opener: Callable | None = None,
) -> int:
    """流式下载到 dest；任何失败都会删除 dest。返回字节数。"""
    log.info("下载开始 %s", redact_url(url))
    resp = open_checked(url, settings, resolver=resolver, opener=opener)
    total = 0
    try:
        cl = resp.getheader("Content-Length")
        expected = int(cl) if cl and cl.isdigit() else None
        if expected is not None:
            budget.check(expected)
        with open(dest, "wb") as out:
            while True:
                budget.check(total)
                try:
                    chunk = resp.read(1024 * 1024)
                except TimeoutError:
                    raise ApiError(504, "读取下载数据超时") from None
                except (OSError, http.client.HTTPException):
                    raise ApiError(502, "下载中断") from None
                if not chunk:
                    break
                total += len(chunk)
                budget.check(total)
                out.write(chunk)
        if expected is not None and total != expected:
            raise ApiError(502, "下载内容不完整（长度与 Content-Length 不符）")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        resp.close()
    log.info("下载完成 %s bytes=%d", redact_url(url), total)
    return total
