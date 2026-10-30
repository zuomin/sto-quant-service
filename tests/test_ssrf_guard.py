"""直链下载的 SSRF 防护：假解析器 + 假 opener，不触网。"""

import pytest

from app.config import Settings
from app.errors import ApiError
from app.sources.http_download import check_url, download_to_file, open_checked, redact_url
from app.sources.progress import Budget

SIGNED = "https://bkt.oss-cn-shanghai.aliyuncs.com/dir/m.onnx?Expires=1&OSSAccessKeyId=AKID&Signature=SIG%2Fxyz"
PUBLIC = "47.100.1.1"


def settings(**kw):
    return Settings(api_token="t", **kw)


def resolver_for(mapping, default=PUBLIC):
    def r(host, port):
        return mapping.get(host, [default])

    return r


def msg_of(fn, *a, **k):
    with pytest.raises(ApiError) as e:
        fn(*a, **k)
    return e.value


def test_ok_and_redact():
    t = check_url(SIGNED, settings(), resolver_for({}))
    assert t.host == "bkt.oss-cn-shanghai.aliyuncs.com" and t.port == 443 and t.ips == [PUBLIC]
    assert redact_url(SIGNED) == "https://bkt.oss-cn-shanghai.aliyuncs.com/dir/m.onnx"


@pytest.mark.parametrize(
    "url",
    [
        "http://bkt.oss-cn-shanghai.aliyuncs.com/k",  # 非 https
        "ftp://bkt.oss-cn-shanghai.aliyuncs.com/k",
        "https://evil.example.com/k",  # 不在白名单
        "https://aliyuncs.com.evil.com/k",
        "https://u:p@bkt.oss-cn-shanghai.aliyuncs.com/k",  # userinfo
        "https://bkt.oss-cn-shanghai.aliyuncs.com:8443/k",  # 非 443 端口
        "https://bkt.oss-cn-shanghai.aliyuncs.com\\@evil.com/k",
        "https://bkt.oss-cn-shanghai.aliyuncs.com/k\r\nHost: x",
        "https://127.0.0.1/k",
    ],
)
def test_rejects_url_shape(url):
    e = msg_of(check_url, url, settings(), resolver_for({}))
    assert e.status in (400, 403)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "::1",
        "fe80::1",
        "169.254.169.254",
        "10.1.2.3",
        "172.16.0.5",
        "192.168.1.1",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "ff02::1",
        "::ffff:127.0.0.1",  # IPv4 映射 IPv6
        "::ffff:10.0.0.1",
        "fc00::1",
        "240.0.0.1",
    ],
)
def test_rejects_private_resolution(ip):
    e = msg_of(check_url, SIGNED, settings(), resolver_for({}, default=ip))
    assert e.status == 403 and "内网" in e.message


def test_rejects_if_any_resolved_address_is_private():
    r = resolver_for({"bkt.oss-cn-shanghai.aliyuncs.com": [PUBLIC, "10.0.0.8"]})
    assert msg_of(check_url, SIGNED, settings(), r).status == 403


def test_rejects_unresolvable():
    def boom(host, port):
        raise OSError("nope")

    assert msg_of(check_url, SIGNED, settings(), boom).status == 400


def test_custom_allowlist_globs():
    s = settings(allowed_download_hosts=["files.example.com", "*.cdn.example.org"])
    check_url("https://files.example.com/a", s, resolver_for({}))
    check_url("https://x.cdn.example.org/a", s, resolver_for({}))
    assert msg_of(check_url, SIGNED, s, resolver_for({})).status == 403


def test_http_flag_allows_http_and_loopback_only_if_allowlisted():
    s = settings(allow_http_downloads=True, allowed_download_hosts=["127.0.0.1"])
    t = check_url("http://127.0.0.1:8123/x", s, resolver_for({}, default="127.0.0.1"))
    assert t.scheme == "http" and t.port == 8123
    # 不在白名单的主机即使开了测试开关也拒绝
    assert msg_of(check_url, "http://localhost:1/x", s, resolver_for({})).status == 403


# ---------------- 重定向 / 响应处理 ----------------
class FakeResp:
    def __init__(self, status=200, headers=None, body=b"", chunk=65536):
        self.status = status
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._b = body
        self._pos = 0
        self.closed = False

    def getheader(self, name, default=None):
        return self.headers.get(name.lower(), default)

    def read(self, n=-1):
        out = self._b[self._pos : self._pos + n]
        self._pos += len(out)
        return out

    def close(self):
        self.closed = True


def scripted(responses):
    """按调用顺序返回响应；记录每一跳连接的 (host, ips)。"""
    calls = []
    it = iter(responses)

    def opener(target, headers, s):
        calls.append((target.host, list(target.ips), dict(headers)))
        return next(it)

    opener.calls = calls
    return opener


def redirect(loc, status=302):
    return FakeResp(status, {"Location": loc})


def test_follow_redirect_and_pins_ip_and_identity_encoding():
    op = scripted(
        [
            redirect("https://b2.oss-cn-hangzhou.aliyuncs.com/k2?Signature=S2"),
            FakeResp(200, {"Content-Length": "3"}, b"abc"),
        ]
    )
    r = open_checked(SIGNED, settings(), resolver=resolver_for({}), opener=op)
    assert r.status == 200 and r.read(10) == b"abc"
    assert [c[0] for c in op.calls] == [
        "bkt.oss-cn-shanghai.aliyuncs.com",
        "b2.oss-cn-hangzhou.aliyuncs.com",
    ]
    assert op.calls[0][1] == [PUBLIC]  # 连接目标为已校验的 IP
    assert op.calls[0][2]["Accept-Encoding"] == "identity"


def test_redirect_to_private_address_rejected():
    r = resolver_for({"internal.oss-cn-hangzhou.aliyuncs.com": ["169.254.169.254"]})
    op = scripted([redirect("https://internal.oss-cn-hangzhou.aliyuncs.com/x"), FakeResp()])
    e = msg_of(open_checked, SIGNED, settings(), resolver=r, opener=op)
    assert e.status == 403 and len(op.calls) == 1


def test_redirect_to_non_allowlisted_or_http_rejected():
    for loc in ("https://evil.example.com/x", "http://b.aliyuncs.com/x", "ftp://a.aliyuncs.com/x"):
        op = scripted([redirect(loc), FakeResp()])
        assert msg_of(
            open_checked, SIGNED, settings(), resolver=resolver_for({}), opener=op
        ).status in (
            400,
            403,
        )


def test_redirect_loop_and_too_many_hops():
    op = scripted([redirect(SIGNED)] * 10)
    e = msg_of(open_checked, SIGNED, settings(), resolver=resolver_for({}), opener=op)
    assert "重定向" in e.message
    hops = [redirect(f"https://h{i}.aliyuncs.com/k") for i in range(4)] + [FakeResp()]
    op2 = scripted(hops)
    e2 = msg_of(open_checked, SIGNED, settings(), resolver=resolver_for({}), opener=op2)
    assert "重定向" in e2.message and len(op2.calls) == 4  # 初始 + 3 次跳转，第 4 次跳转被拒
    # 恰好 3 跳成功
    ok = scripted([redirect(f"https://h{i}.aliyuncs.com/k") for i in range(3)] + [FakeResp()])
    assert open_checked(SIGNED, settings(), resolver=resolver_for({}), opener=ok).status == 200


@pytest.mark.parametrize("status", [401, 403, 404, 410])
def test_expired_or_denied_message_without_url(status):
    op = scripted([FakeResp(status, body=b"<Error>SIG</Error>")])
    e = msg_of(open_checked, SIGNED, settings(), resolver=resolver_for({}), opener=op)
    assert "已过期或无权限" in e.message
    assert "Signature" not in e.message and "SIG" not in e.message and "aliyuncs" not in e.message


def test_other_status():
    op = scripted([FakeResp(500)])
    e = msg_of(open_checked, SIGNED, settings(), resolver=resolver_for({}), opener=op)
    assert e.status == 502 and "500" in e.message


# ---------------- 大小 / 流式 ----------------
def test_size_cap_by_content_length(tmp_path):
    big = 5 * 1024 * 1024
    op = scripted([FakeResp(200, {"Content-Length": str(big)}, b"x" * 10)])
    dest = tmp_path / "o.bin"
    e = msg_of(
        download_to_file,
        SIGNED,
        dest,
        settings(max_upload_mb=1),
        budget=Budget(1024 * 1024, 100),
        resolver=resolver_for({}),
        opener=op,
    )
    assert e.status == 413 and not dest.exists()


def test_size_cap_while_streaming_without_content_length(tmp_path):
    op = scripted([FakeResp(200, {}, b"x" * 3000)])
    dest = tmp_path / "o.bin"
    e = msg_of(
        download_to_file,
        SIGNED,
        dest,
        settings(),
        budget=Budget(1000, 100),
        resolver=resolver_for({}),
        opener=op,
    )
    assert e.status == 413 and not dest.exists()
    assert op.calls  # 已发起请求


def test_truncated_body_is_error(tmp_path):
    op = scripted([FakeResp(200, {"Content-Length": "100"}, b"x" * 10)])
    dest = tmp_path / "o.bin"
    e = msg_of(
        download_to_file,
        SIGNED,
        dest,
        settings(),
        budget=Budget(10**6, 100),
        resolver=resolver_for({}),
        opener=op,
    )
    assert "不完整" in e.message and not dest.exists()


def test_download_ok_writes_file(tmp_path):
    op = scripted([FakeResp(200, {"Content-Length": "5"}, b"hello")])
    dest = tmp_path / "o.bin"
    n = download_to_file(
        SIGNED, dest, settings(), budget=Budget(10**6, 100), resolver=resolver_for({}), opener=op
    )
    assert n == 5 and dest.read_bytes() == b"hello"
