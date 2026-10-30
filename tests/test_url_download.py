"""用本地 http.server（回环）验证真实的连接/流式/超时行为。仅在这里打开 QS_ALLOW_HTTP_DOWNLOADS。"""

import logging
import threading

import pytest

from app.config import Settings
from app.errors import ApiError
from app.sources.http_download import download_to_file
from app.sources.progress import Budget, DownloadCancelled
from tests.http_server import PAYLOAD, drip, serve, slow


@pytest.fixture
def srv():
    holder = {}

    def _start(routes):
        s, base = serve(routes)
        holder["s"] = s
        return base

    yield _start
    if "s" in holder:
        holder["s"].shutdown()


def st(**kw):
    base = dict(
        api_token="t",
        allow_http_downloads=True,
        allowed_download_hosts=["127.0.0.1"],
        download_connect_timeout=2,
        download_read_timeout=0.5,
    )
    base.update(kw)
    return Settings(**base)


def get(url, dest, s=None, max_bytes=10**6, timeout=30, cancel=None):
    s = s or st()
    return download_to_file(url, dest, s, budget=Budget(max_bytes, timeout, cancel))


def test_download_ok_with_query_not_in_log(srv, tmp_path, caplog):
    base = srv({"/m.onnx": lambda h: h.ok()})
    caplog.set_level(logging.DEBUG)
    n = get(f"{base}/m.onnx?Signature=TOPSECRETSIG&OSSAccessKeyId=AKIDSECRET", tmp_path / "o")
    assert n == len(PAYLOAD) and (tmp_path / "o").read_bytes() == PAYLOAD
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "m.onnx" in text and "TOPSECRETSIG" not in text and "AKIDSECRET" not in text


def test_redirect_followed_and_hop_limit(srv, tmp_path):
    def mk(to):
        def f(h):
            h.send_response(302)
            h.send_header("Location", to)
            h.end_headers()

        return f

    routes = {"/ok": lambda h: h.ok(), "/r1": mk("/ok"), "/loop": mk("/loop")}
    for i in range(5):
        routes[f"/c{i}"] = mk(f"/c{i + 1}")
    base = srv(routes)
    assert get(f"{base}/r1", tmp_path / "a") == len(PAYLOAD)
    with pytest.raises(ApiError) as e:
        get(f"{base}/loop", tmp_path / "b")
    assert "重定向" in e.value.message
    with pytest.raises(ApiError) as e:
        get(f"{base}/c0", tmp_path / "c")
    assert "重定向" in e.value.message


def test_redirect_to_unlisted_host_rejected(srv, tmp_path):
    def f(h):
        h.send_response(302)
        h.send_header("Location", "http://localhost:1/x?Signature=ZZ")
        h.end_headers()

    base = srv({"/r": f})
    with pytest.raises(ApiError) as e:
        get(f"{base}/r", tmp_path / "a")
    assert e.value.status == 403 and "ZZ" not in e.value.message


def test_denied_and_missing(srv, tmp_path):
    def deny(h):
        h.send_response(403)
        h.end_headers()
        h.wfile.write(b"<Error><Message>Request has expired</Message></Error>")

    base = srv({"/deny": deny})
    for p in ("/deny", "/nothing"):
        with pytest.raises(ApiError) as e:
            get(f"{base}{p}?Signature=SIGSIG", tmp_path / "a")
        assert "已过期或无权限" in e.value.message and "SIGSIG" not in e.value.message
        assert "127.0.0.1" not in e.value.message


def test_cap_by_content_length_and_streaming(srv, tmp_path):
    base = srv(
        {
            "/cl": lambda h: h.ok(b"x" * 5000),
            "/nocl": lambda h: h.ok(b"x" * 5000, with_len=False),
        }
    )
    for p in ("/cl", "/nocl"):
        d = tmp_path / p.strip("/")
        with pytest.raises(ApiError) as e:
            get(f"{base}{p}", d, max_bytes=1000)
        assert e.value.status == 413 and not d.exists()


def test_content_encoding_ignored_raw_bytes(srv, tmp_path):
    base = srv({"/gz": lambda h: h.ok(b"not-really-gzip", {"Content-Encoding": "gzip"})})
    get(f"{base}/gz", tmp_path / "o")
    assert (tmp_path / "o").read_bytes() == b"not-really-gzip"


def test_read_timeout(srv, tmp_path):
    base = srv({"/slow": slow})
    with pytest.raises(ApiError) as e:
        get(f"{base}/slow", tmp_path / "o")
    assert e.value.status == 504 and not (tmp_path / "o").exists()


def test_total_timeout_while_dripping(srv, tmp_path):
    base = srv({"/drip": drip})
    with pytest.raises(ApiError) as e:
        get(f"{base}/drip", tmp_path / "o", timeout=0.3)
    assert e.value.status == 504 and not (tmp_path / "o").exists()


def test_cancel(srv, tmp_path):
    base = srv({"/drip": drip})
    ev = threading.Event()
    ev.set()
    with pytest.raises(DownloadCancelled):
        get(f"{base}/drip", tmp_path / "o", cancel=ev)
    assert not (tmp_path / "o").exists()


def test_connect_refused(tmp_path):
    with pytest.raises(ApiError) as e:
        get("http://127.0.0.1:1/x?Signature=Q", tmp_path / "o")
    assert e.value.status in (502, 504) and "Q" not in e.value.message


def test_http_rejected_without_flag(srv, tmp_path):
    base = srv({"/m": lambda h: h.ok()})
    with pytest.raises(ApiError):
        get(f"{base}/m", tmp_path / "o", s=st(allow_http_downloads=False))
