import sys
import threading

import pytest

from app.config import Settings
from app.errors import ApiError
from app.sources import oss_object
from app.sources.progress import Budget, DownloadCancelled
from app.sources.spec import OssSource
from tests.conftest import png_bytes


def st(**kw):
    base = dict(
        api_token="t",
        oss_access_key_id="AKID_X",
        oss_access_key_secret="SEKRET_X",
        oss_endpoint="oss-cn-shanghai.aliyuncs.com",
    )
    base.update(kw)
    return Settings(**base)


def src(**kw):
    base = dict(type="oss", bucket="bkt", object="dir/model.onnx")
    base.update(kw)
    return OssSource(**base)


def test_download_object_ok(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"abcdefghij")
    d = tmp_path / "o"
    n = oss_object.download_object(src(), d, st(), Budget(1000, 100))
    assert n == 10 and d.read_bytes() == b"abcdefghij"
    assert fake_oss.auth_calls == [("Auth", ("AKID_X", "SEKRET_X"))]
    assert fake_oss.bucket_calls == [("https://oss-cn-shanghai.aliyuncs.com", "bkt")]


def test_sts_when_token_configured(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"x")
    oss_object.download_object(src(), tmp_path / "o", st(oss_security_token="TOK"), Budget(9, 9))
    assert fake_oss.auth_calls == [("StsAuth", ("AKID_X", "SEKRET_X", "TOK"))]


def test_endpoint_and_region_overrides(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"x")
    oss_object.download_object(
        src(endpoint="oss-cn-hangzhou.aliyuncs.com"), tmp_path / "a", st(), Budget(9, 9)
    )
    oss_object.download_object(src(region="cn-beijing"), tmp_path / "b", st(), Budget(9, 9))
    oss_object.download_object(src(region="oss-cn-shenzhen"), tmp_path / "c", st(), Budget(9, 9))
    assert [c[0] for c in fake_oss.bucket_calls] == [
        "https://oss-cn-hangzhou.aliyuncs.com",
        "https://oss-cn-beijing.aliyuncs.com",
        "https://oss-cn-shenzhen.aliyuncs.com",
    ]


def test_client_endpoint_must_match_allowlist(fake_oss):
    with pytest.raises(ApiError) as e:
        oss_object.preflight(src(endpoint="evil.example.com"), st())
    assert e.value.status == 403


def test_missing_credentials(fake_oss):
    with pytest.raises(ApiError) as e:
        oss_object.preflight(src(), st(oss_access_key_id=None))
    assert e.value.status == 503 and "QS_OSS_ACCESS_KEY_ID" in e.value.message


def test_oss2_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "oss2", None)
    with pytest.raises(ApiError) as e:
        oss_object.preflight(src(), st())
    assert e.value.status == 503 and "pip install oss2" in e.value.message


def test_allowed_buckets_enforced(fake_oss):
    s = st(oss_allowed_buckets=["ok-bucket"])
    with pytest.raises(ApiError) as e:
        oss_object.preflight(src(bucket="other"), s)
    assert e.value.status == 403
    assert oss_object.preflight(src(bucket="ok-bucket"), s)[0] == "ok-bucket"


def test_default_bucket(fake_oss):
    assert oss_object.preflight(src(bucket=None), st(oss_default_bucket="dflt"))[0] == "dflt"
    with pytest.raises(ApiError) as e:
        oss_object.preflight(src(bucket=None), st())
    assert e.value.status == 400


def test_error_mapping(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"x")
    with pytest.raises(ApiError) as e:
        oss_object.download_object(src(object="nope"), tmp_path / "o", st(), Budget(9, 9))
    assert e.value.status == 404 and "不存在" in e.value.message
    fake_oss.keys_denied.add(("bkt", "dir/model.onnx"))
    with pytest.raises(ApiError) as e:
        oss_object.download_object(src(), tmp_path / "o", st(), Budget(9, 9))
    assert e.value.status == 403 and "AKID_X" not in e.value.message
    fake_oss.missing_buckets.add("bkt")
    with pytest.raises(ApiError) as e:
        oss_object.download_object(src(), tmp_path / "o", st(), Budget(9, 9))
    assert "Bucket" in e.value.message
    assert not (tmp_path / "o").exists()


def test_size_cap_precheck_and_streaming(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"x" * 100)
    with pytest.raises(ApiError) as e:
        oss_object.download_object(src(), tmp_path / "o", st(), Budget(10, 9))
    assert e.value.status == 413 and fake_oss.downloaded == []  # head_object 即拒绝
    # 即使 head 报告偏小，下载过程中也会被进度回调截断
    fake_oss.chunk = 5
    mod = sys.modules["oss2"]
    real_head = mod.Bucket.head_object
    mod.Bucket.head_object = lambda self, key: type("H", (), {"content_length": 1})()
    try:
        with pytest.raises(ApiError) as e:
            oss_object.download_object(src(), tmp_path / "o2", st(), Budget(10, 9))
        assert e.value.status == 413 and not (tmp_path / "o2").exists()
    finally:
        mod.Bucket.head_object = real_head


def test_cancel(fake_oss, tmp_path):
    fake_oss.put("bkt", "dir/model.onnx", b"x" * 100)
    ev = threading.Event()
    ev.set()
    with pytest.raises(DownloadCancelled):
        oss_object.download_object(src(), tmp_path / "o", st(), Budget(10**6, 9, ev))
    assert not (tmp_path / "o").exists()


def test_object_must_not_be_prefix_for_model(fake_oss, tmp_path):
    with pytest.raises(ApiError) as e:
        oss_object.download_object(src(object="dir/"), tmp_path / "o", st(), Budget(9, 9))
    assert e.value.status == 400


# ---------------- 前缀 / zip ----------------
def put_imgs(fake_oss, n, prefix="calib/"):
    for i in range(n):
        fake_oss.put("bkt", f"{prefix}img{i}.png", png_bytes())
    fake_oss.put("bkt", f"{prefix}readme.txt", b"hi")
    fake_oss.put("bkt", f"{prefix}sub/deep.JPG", png_bytes())


def test_prefix_downloads_only_images(fake_oss, tmp_path):
    put_imgs(fake_oss, 3)
    fake_oss.put("bkt", "calibration2/other.png", png_bytes())  # 不同前缀不应被拉取
    out = tmp_path / "images"
    n, nbytes = oss_object.download_prefix(
        src(object="calib/"), out, st(), Budget(10**7, 60), max_bytes=10**7
    )
    assert n == 4 and nbytes == 4 * len(png_bytes())
    assert sorted(p.name for p in out.iterdir()) == [
        "000000.png", "000001.png", "000002.png", "000003.jpg",
    ]  # fmt: skip
    assert "calib/readme.txt" not in fake_oss.downloaded
    assert fake_oss.list_calls == ["calib/"]


def test_prefix_bounds(fake_oss, tmp_path):
    put_imgs(fake_oss, 5)
    with pytest.raises(ApiError) as e:
        oss_object.download_prefix(
            src(object="calib/", max_objects=3), tmp_path / "a", st(), Budget(10**7, 60),
            max_bytes=10**7,
        )  # fmt: skip
    assert e.value.status == 400 and "max_objects" in e.value.message
    with pytest.raises(ApiError) as e:
        oss_object.download_prefix(
            src(object="calib/", max_total_bytes=100), tmp_path / "b", st(), Budget(10**7, 60),
            max_bytes=10**7,
        )  # fmt: skip
    assert e.value.status == 413
    with pytest.raises(ApiError) as e:
        oss_object.download_prefix(
            src(object="empty/"), tmp_path / "c", st(), Budget(10**7, 60), max_bytes=10**7
        )
    assert "没有" in e.value.message


def test_provenance_has_no_secrets(fake_oss):
    p = oss_object.provenance(src(), st(oss_security_token="TOK"))
    assert p == {
        "type": "oss",
        "bucket": "bkt",
        "object": "dir/model.onnx",
        "host": "oss-cn-shanghai.aliyuncs.com",
    }
    assert "SEKRET" not in str(p) and "TOK" not in str(p)
