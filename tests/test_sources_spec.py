import pytest

from app.config import Settings
from app.errors import ApiError
from app.sources.spec import LocalSource, OssSource, UrlSource, parse_source


def test_settings_from_env_sources():
    s = Settings.from_env(
        {
            "QS_API_TOKEN": "t",
            "QS_OSS_ACCESS_KEY_ID": "id",
            "QS_OSS_ACCESS_KEY_SECRET": "SEKRET123",
            "QS_OSS_SECURITY_TOKEN": "STSTOK456",
            "QS_OSS_ALLOWED_BUCKETS": "a, b",
            "QS_ALLOWED_DOWNLOAD_HOSTS": "x.example.com,*.y.com",
            "QS_ALLOW_HTTP_DOWNLOADS": "1",
            "QS_DOWNLOAD_TIMEOUT_SECONDS": "10",
        }
    )
    assert s.oss_allowed_buckets == ["a", "b"] and s.allow_http_downloads
    assert s.allowed_download_hosts == ["x.example.com", "*.y.com"]
    assert s.download_timeout_seconds == 10
    assert "SEKRET123" not in repr(s) and "STSTOK456" not in repr(s)
    d = Settings.from_env({"QS_API_TOKEN": "t"})
    assert d.allowed_download_hosts == ["*.aliyuncs.com"] and not d.allow_http_downloads
    assert d.download_timeout_seconds == 3600 and d.oss_endpoint.endswith("aliyuncs.com")


def test_parse_string_forms():
    assert parse_source("oss://bkt/dir/m.onnx") == OssSource(
        type="oss", bucket="bkt", object="dir/m.onnx"
    )
    u = parse_source("https://b.oss-cn-shanghai.aliyuncs.com/k?Signature=zz")
    assert isinstance(u, UrlSource)
    assert parse_source("/data/m.onnx") == LocalSource(type="local", path="/data/m.onnx")


@pytest.mark.parametrize("raw", ["relative/path", "ftp://x/y", "http://x/y", "", "oss://", 5, None])
def test_parse_string_rejects(raw):
    with pytest.raises(ApiError) as e:
        parse_source(raw)
    assert e.value.status == 400
    if isinstance(raw, str) and raw:
        assert "oss://" in e.value.message and "https://" in e.value.message


def test_parse_dict_forms():
    s = parse_source({"type": "oss", "bucket": "b", "object": "p/", "region": "cn-hangzhou"})
    assert s.type == "oss" and s.object == "p/" and s.region == "cn-hangzhou"
    assert parse_source({"type": "local", "path": "/a"}).path == "/a"
    assert parse_source({"type": "url", "url": "https://h.aliyuncs.com/k"}).type == "url"


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "oss", "bucket": "b", "object": "k", "access_key_id": "x"},  # 禁止多余字段/凭证
        {"type": "oss", "bucket": "b"},
        {"type": "oss", "bucket": "B_ad!", "object": "k"},
        {"type": "oss", "bucket": "b", "object": ""},
        {"type": "oss", "bucket": "b", "object": "k", "endpoint": "evil.com/x"},
        {"type": "local"},
        {"type": "ftp", "path": "x"},
        {"type": "url", "url": "https://u:p@h.aliyuncs.com/k"},
        {"type": "url", "url": "https://h.aliyuncs.com/k\nx"},
        {"type": "url", "url": "https://h.aliyuncs.com/a b"},
        {"type": "url", "url": "ftp://h.aliyuncs.com/k"},
        {"path": "/a"},
        [],
    ],
)
def test_parse_dict_rejects(raw):
    with pytest.raises(ApiError) as e:
        parse_source(raw)
    assert e.value.status == 400


def test_parse_error_does_not_echo_url():
    bad = "https://u:pw@h.aliyuncs.com/k?Signature=SECRETSIG"
    with pytest.raises(ApiError) as e:
        parse_source({"type": "url", "url": bad})
    assert "SECRETSIG" not in e.value.message and "u:pw" not in e.value.message
