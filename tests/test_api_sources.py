"""统一 source 机制的 API 测试：local / oss（假 oss2）/ url（本地 http.server）。"""

import io
import json
import logging
import threading
import time
import zipfile

import pytest

from app.main import create_app
from app.storage import ModelStore
from tests.conftest import (
    TOKEN,
    build_calibration_zip,
    build_onnx_bytes,
    build_small_cnn_bytes,
    make_zip,
    png_bytes,
    submit_qdq,
    wait_status,
)
from tests.http_server import serve

OSS_KW = dict(oss_access_key_id="AKID_X", oss_access_key_secret="SEKRET_X")


def wait_ready(client, path, rid, want=("ready", "failed"), timeout=15):
    end = time.time() + timeout
    j = None
    while time.time() < end:
        j = client.get(f"{path}/{rid}").json()
        if j["status"] in want:
            return j
        time.sleep(0.05)
    raise AssertionError(f"timeout, last={j}")


M = "/api/v1/models"
C = "/api/v1/calibration-sets"


# ------------------------------------------------------------ local 来源
def test_local_forms_and_alias(make_client, tmp_path, onnx_bytes):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "m.onnx").write_bytes(onnx_bytes)
    c = make_client(allowed_model_roots=[root.resolve()])
    p = str((root / "m.onnx").resolve())
    r1 = c.post(M, json={"source": {"type": "local", "path": p}})
    assert r1.status_code == 201, r1.text
    j = r1.json()
    assert j["status"] == "ready" and j["source"] == {"type": "local", "path": p}
    assert j["id"] == j["model_id"] == j["sha256"]
    r2 = c.post(M, json={"source": p})  # 纯字符串自动识别
    assert r2.status_code == 200 and r2.json()["model_id"] == j["model_id"]
    r3 = c.post(M, json={"server_path": p})  # 别名
    assert r3.status_code == 200 and r3.json()["model_id"] == j["model_id"]
    assert c.get(f"{M}/{j['model_id']}").json()["source"]["type"] == "local"
    assert c.get(M).json()["models"][0]["source"]["type"] == "local"


def test_local_allowlist_traversal_symlink(make_client, tmp_path, onnx_bytes):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "m.onnx").write_bytes(onnx_bytes)
    (tmp_path / "outside.onnx").write_bytes(onnx_bytes)
    (root / "link.onnx").symlink_to(tmp_path / "outside.onnx")
    c = make_client(allowed_model_roots=[root.resolve()])
    for bad in (
        str(tmp_path / "outside.onnx"),
        str(root / ".." / "outside.onnx"),
        str(root / "link.onnx"),  # 符号链接指向根外
        "/etc/passwd",
    ):
        for body in ({"source": bad}, {"source": {"type": "local", "path": bad}}):
            r = c.post(M, json=body)
            assert r.status_code in (403, 404), (body, r.text)
    # 校准集同理
    (tmp_path / "outdir").mkdir()
    (root / "dirlink").symlink_to(tmp_path / "outdir")
    r = c.post(C, json={"source": str(root / "dirlink")})
    assert r.status_code == 403
    assert make_client().post(M, json={"source": str(root / "m.onnx")}).status_code == 403


def test_source_validation_errors(make_client):
    c = make_client()
    r = c.post(M, json={"source": "relative/x.onnx"})
    assert (
        r.status_code == 400 and "oss://" in r.json()["error"] and "https://" in r.json()["error"]
    )
    assert c.post(M, json={"source": 5}).status_code == 400
    assert c.post(M, json={"source": {"type": "oss", "bucket": "b"}}).status_code == 400
    assert c.post(M, json={"source": {"type": "oss", "bucket": "b", "object": "k",
                                      "access_key_secret": "x"}}).status_code == 400  # fmt: skip
    both = c.post(M, json={"source": "/a", "server_path": "/a"})
    assert both.status_code == 400
    assert c.post(M, json={}).status_code == 400


def test_calibration_local_zip_and_dir(make_client, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "c.zip").write_bytes(make_zip({"a.png": png_bytes(), "b.png": png_bytes()}))
    d = root / "imgs"
    d.mkdir()
    (d / "a.png").write_bytes(png_bytes())
    c = make_client(allowed_model_roots=[root.resolve()])
    rz = c.post(C, json={"source": {"type": "local", "path": str(root / "c.zip")}})
    assert rz.status_code == 201 and rz.json()["images"] == 2 and rz.json()["status"] == "ready"
    assert rz.json()["source"]["type"] == "local"
    rd = c.post(C, json={"server_path": str(d)})
    assert rd.status_code == 201 and rd.json()["images"] == 1
    (root / "x.txt").write_text("x")
    assert c.post(C, json={"source": str(root / "x.txt")}).status_code == 400
    up = c.post(C, files={"file": ("c.zip", make_zip({"a.png": png_bytes()}))})
    assert up.status_code == 201 and up.json()["source"] == {"type": "upload"}
    assert len(c.get(C).json()["calibration_sets"]) == 3


# ------------------------------------------------------------ oss 来源（模型）
def test_oss_model_async_ready_and_compat(make_client, fake_oss, onnx_bytes):
    c = make_client(**OSS_KW)
    fake_oss.put("bkt", "models/m.onnx", onnx_bytes)
    r = c.post(M, json={"source": "oss://bkt/models/m.onnx"})
    assert r.status_code == 202, r.text
    j = r.json()
    assert j["status"] == "downloading" and len(j["id"]) == 32
    assert j["source"] == {
        "type": "oss",
        "bucket": "bkt",
        "object": "models/m.onnx",
        "host": "oss-cn-shanghai.aliyuncs.com",
    }
    done = wait_ready(c, M, j["id"])
    assert done["status"] == "ready" and "error" not in done
    # 兼容：model_id 即 sha256，与上传同内容得到的 id 相同，且上传判为重复
    up = c.post(M, files={"file": ("m.onnx", onnx_bytes)})
    assert up.status_code == 200 and up.json()["model_id"] == done["model_id"]
    assert up.json()["sha256"] == done["sha256"] and done["original_name"] == "m.onnx"
    assert done["duplicate_of"] is None and done["size"] == len(onnx_bytes)
    # 以 sha256 访问返回 blob 记录（含来源）
    blob = c.get(f"{M}/{done['model_id']}").json()
    assert blob["status"] == "ready" and blob["source"]["type"] == "oss"
    # 以 uuid 或 sha 创建任务都可以，任务里记录的是 sha256
    for ident in (j["id"], done["model_id"]):
        r = c.post("/api/v1/jobs", json={"type": "fake", "model_id": ident, "options": {}})
        assert r.status_code == 202, r.text
        assert r.json()["model_id"] == done["model_id"]
    assert fake_oss.auth_calls[0][0] == "Auth"
    assert not list((c.app.state.settings.data_dir / "tmp").glob("dl-*"))


def test_oss_duplicate_of(make_client, fake_oss, onnx_bytes):
    c = make_client(**OSS_KW)
    first = c.post(M, files={"file": ("m.onnx", onnx_bytes)}).json()
    fake_oss.put("bkt", "again.onnx", onnx_bytes)
    rid = c.post(M, json={"source": "oss://bkt/again.onnx"}).json()["id"]
    done = wait_ready(c, M, rid)
    assert done["model_id"] == first["model_id"] and done["duplicate_of"] == first["model_id"]
    assert len(c.get(M).json()["models"]) == 1  # 已就绪的别名记录不重复列出


def test_oss_failures_are_recorded(make_client, fake_oss):
    c = make_client(**OSS_KW)
    rid = c.post(M, json={"source": "oss://bkt/nope.onnx"}).json()["id"]
    j = wait_ready(c, M, rid)
    assert j["status"] == "failed" and "不存在" in j["error"]
    fake_oss.put("bkt", "bad.onnx", b"not onnx")
    j = wait_ready(c, M, c.post(M, json={"source": "oss://bkt/bad.onnx"}).json()["id"])
    assert j["status"] == "failed" and "ONNX" in j["error"]
    fake_oss.keys_denied.add(("bkt", "den.onnx"))
    fake_oss.put("bkt", "den.onnx", b"x")
    j = wait_ready(c, M, c.post(M, json={"source": "oss://bkt/den.onnx"}).json()["id"])
    assert j["status"] == "failed" and "拒绝" in j["error"] and "SEKRET_X" not in json.dumps(j)
    # 失败记录出现在列表里，且不留临时文件
    assert any(m["status"] == "failed" for m in c.get(M).json()["models"])
    assert not list((c.app.state.settings.data_dir / "tmp").glob("dl-*"))
    # 失败的模型不能用于任务
    r = c.post("/api/v1/jobs", json={"type": "fake", "model_id": rid, "options": {}})
    assert r.status_code == 409 and "失败" in r.json()["error"]


def test_oss_size_cap(make_client, fake_oss):
    c = make_client(max_upload_mb=1, **OSS_KW)
    fake_oss.put("bkt", "big.onnx", b"x" * (2 * 1024 * 1024))
    j = wait_ready(c, M, c.post(M, json={"source": "oss://bkt/big.onnx"}).json()["id"])
    assert j["status"] == "failed" and "大小上限" in j["error"]


def test_oss_sync_preflight_errors(make_client, fake_oss):
    r = make_client().post(M, json={"source": "oss://bkt/k.onnx"})  # 无凭证
    assert r.status_code == 503 and "QS_OSS_ACCESS_KEY_ID" in r.json()["error"]
    c = make_client(oss_allowed_buckets=["only"], **OSS_KW)
    assert c.post(M, json={"source": "oss://other/k.onnx"}).status_code == 403
    assert c.post(M, json={"source": "oss://only/dir/"}).status_code == 400
    d = make_client(oss_default_bucket="dflt", **OSS_KW)
    fake_oss.put("dflt", "k.onnx", build_onnx_bytes())
    r = d.post(M, json={"source": {"type": "oss", "object": "k.onnx"}})
    assert r.status_code == 202 and r.json()["source"]["bucket"] == "dflt"


def test_oss_credentials_never_accepted_from_body(make_client, fake_oss):
    c = make_client(**OSS_KW)
    r = c.post(M, json={"source": {"type": "oss", "bucket": "b", "object": "k",
                                   "access_key_id": "evil"}})  # fmt: skip
    assert r.status_code == 400 and "evil" not in r.text
    assert fake_oss.auth_calls == []


def test_job_blocked_until_ready_and_cancel_by_delete(make_client, fake_oss, onnx_bytes):
    c = make_client(**OSS_KW)
    fake_oss.put("bkt", "m.onnx", onnx_bytes)
    fake_oss.gate = threading.Event()
    rid = c.post(M, json={"source": "oss://bkt/m.onnx"}).json()["id"]
    assert fake_oss.started.wait(5)
    assert c.get(f"{M}/{rid}").json()["status"] == "downloading"
    r = c.post("/api/v1/jobs", json={"type": "fake", "model_id": rid, "options": {}})
    assert r.status_code == 409 and "尚未就绪" in r.json()["error"]
    assert any(m["id"] == rid for m in c.get(M).json()["models"])
    # DELETE 取消下载
    assert c.delete(f"{M}/{rid}").status_code == 204
    assert c.get(f"{M}/{rid}").status_code == 404
    tmp = c.app.state.settings.data_dir / "tmp"
    assert not list(tmp.glob("dl-*"))
    assert c.get(M).json()["models"] == []
    assert c.delete(f"{M}/{rid}").status_code == 404


def test_delete_sha_model_refused(client, model_id):
    assert client.delete(f"{M}/{model_id}").status_code == 409


# ------------------------------------------------------------ oss 来源（校准集）
def put_calib_prefix(fake_oss, n=3):
    for i in range(n):
        fake_oss.put("bkt", f"calib/i{i}.png", png_bytes())
    fake_oss.put("bkt", "calib/notes.txt", b"x")


def test_oss_calibration_prefix_and_zip(make_client, fake_oss):
    c = make_client(**OSS_KW)
    put_calib_prefix(fake_oss)
    fake_oss.put("bkt", "sets/c.zip", make_zip({"a.png": png_bytes(), "b.png": png_bytes()}))
    r = c.post(C, json={"source": "oss://bkt/calib/"})
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "downloading" and r.json()["id"] == r.json()["calibration_id"]
    j = wait_ready(c, C, r.json()["id"])
    assert j["status"] == "ready" and j["images"] == 3 and j["source"]["object"] == "calib/"
    imgs = sorted(p.name for p in (c.app.state.settings.data_dir / "calibration" / j["id"]
                                   / "images").iterdir())  # fmt: skip
    assert imgs == ["000000.png", "000001.png", "000002.png"]
    z = wait_ready(c, C, c.post(C, json={"source": "oss://bkt/sets/c.zip"}).json()["id"])
    assert z["status"] == "ready" and z["images"] == 2
    # 既不是 zip 也不是前缀
    assert c.post(C, json={"source": "oss://bkt/calib/i0.png"}).status_code == 400


def test_oss_calibration_failures(make_client, fake_oss):
    c = make_client(**OSS_KW)
    fake_oss.put("bkt", "bad.zip", make_zip({"../evil.png": png_bytes()}))
    j = wait_ready(c, C, c.post(C, json={"source": "oss://bkt/bad.zip"}).json()["id"])
    assert j["status"] == "failed" and "校准集 zip 不合法" in j["error"]
    j = wait_ready(c, C, c.post(C, json={"source": "oss://bkt/empty/"}).json()["id"])
    assert j["status"] == "failed" and "没有" in j["error"]
    # 失败后没有半成品目录（只剩 meta.json）
    d = c.app.state.settings.data_dir / "calibration" / j["id"]
    assert sorted(p.name for p in d.iterdir()) == ["meta.json"]
    # 受限：max_objects
    put_calib_prefix(fake_oss, 5)
    r = c.post(C, json={"source": {"type": "oss", "bucket": "bkt", "object": "calib/",
                                   "max_objects": 2}})  # fmt: skip
    assert "max_objects" in wait_ready(c, C, r.json()["id"])["error"]
    # 失败/下载中的校准集不能用于任务；删除失败记录
    r = c.post("/api/v1/jobs", json={"type": "fake", "model_id": "0" * 64,
                                     "calibration_id": j["id"], "options": {}})  # fmt: skip
    assert r.status_code == 404  # 先校验模型
    assert c.delete(f"{C}/{j['id']}").status_code == 204
    assert c.get(f"{C}/{j['id']}").status_code == 404


def test_job_409_when_calibration_not_ready_and_cancel(make_client, fake_oss):
    c = make_client(**OSS_KW)
    mid = c.post(M, files={"file": ("m.onnx", build_onnx_bytes())}).json()["model_id"]
    put_calib_prefix(fake_oss)
    fake_oss.gate = threading.Event()
    cid = c.post(C, json={"source": "oss://bkt/calib/"}).json()["id"]
    assert fake_oss.started.wait(5)
    r = c.post("/api/v1/jobs", json={"type": "fake", "model_id": mid, "calibration_id": cid,
                                     "options": {}})  # fmt: skip
    assert r.status_code == 409 and "尚未就绪" in r.json()["error"]
    assert c.delete(f"{C}/{cid}").status_code == 204
    assert c.get(f"{C}/{cid}").status_code == 404
    assert not (c.app.state.settings.data_dir / "calibration" / cid).exists()
    ready = c.post(C, files={"file": ("c.zip", make_zip({"a.png": png_bytes()}))}).json()
    assert c.delete(f"{C}/{ready['calibration_id']}").status_code == 409


# ------------------------------------------------------------ 启动恢复
def test_startup_recovery(make_settings):
    s = make_settings()
    create_app(s)
    models = ModelStore(s.data_dir / "models")
    rec = models.new_pending({"type": "oss"})
    from app.storage import CalibrationStore

    cs = CalibrationStore(s.data_dir / "calibration", max_files=10, max_bytes=10**6, max_ratio=100)
    crec = cs.new_pending({"type": "oss"})
    (s.data_dir / "tmp").mkdir(exist_ok=True)
    (s.data_dir / "tmp" / "dl-leftover.onnx").write_bytes(b"x")
    from starlette.testclient import TestClient

    with TestClient(create_app(s), headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        m = c.get(f"{M}/{rec['id']}").json()
        assert m["status"] == "failed" and m["error"] == "server_restarted"
        k = c.get(f"{C}/{crec['calibration_id']}").json()
        assert k["status"] == "failed" and k["error"] == "server_restarted"
    assert not list((s.data_dir / "tmp").glob("dl-*"))


# ------------------------------------------------------------ url 来源
@pytest.fixture
def web():
    holder = []

    def _start(routes):
        s, base = serve(routes)
        holder.append(s)
        return base

    yield _start
    for s in holder:
        s.shutdown()


def url_client(make_client, **kw):
    return make_client(
        allow_http_downloads=True,
        allowed_download_hosts=["127.0.0.1"],
        download_read_timeout=2,
        **kw,
    )


def test_url_model_and_calibration_with_secret_query(make_client, web, caplog, onnx_bytes):
    z = make_zip({"a.png": png_bytes(), "b.png": png_bytes()})
    base = web({"/dir/m.onnx": lambda h: h.ok(onnx_bytes), "/c.zip": lambda h: h.ok(z)})
    q = "?Expires=9&OSSAccessKeyId=AKIDLEAK&Signature=SIGLEAK%2Fxx&x-oss-security-token=TOKLEAK"
    secrets = ["AKIDLEAK", "SIGLEAK", "TOKLEAK", "Expires=9", "x-oss-security-token"]
    caplog.set_level(logging.DEBUG)
    c = url_client(make_client)
    r = c.post(M, json={"source": {"type": "url", "url": f"{base}/dir/m.onnx{q}"}})
    assert r.status_code == 202, r.text
    seen = [r.text]
    rid = r.json()["id"]
    assert r.json()["source"] == {
        "type": "url",
        "host": "127.0.0.1",
        "path_redacted": f"{base}/dir/m.onnx",
    }
    done = wait_ready(c, M, rid)
    assert done["status"] == "ready"
    seen += [json.dumps(done), c.get(M).text, c.get(f"{M}/{done['model_id']}").text]
    rc = c.post(C, json={"source": {"type": "url", "url": f"{base}/c.zip{q}"}})
    assert rc.status_code == 202
    cal = wait_ready(c, C, rc.json()["id"])
    assert cal["status"] == "ready" and cal["images"] == 2
    seen += [rc.text, json.dumps(cal), c.get(C).text]
    j = c.post("/api/v1/jobs", json={"type": "fake", "model_id": rid, "options": {}}).json()
    wait_status(c, j["id"], {"succeeded", "failed"})
    seen += [json.dumps(c.get(f"/api/v1/jobs/{j['id']}").json()), c.get("/api/v1/jobs").text,
             c.get(f"/api/v1/jobs/{j['id']}/logs").text]  # fmt: skip
    # 磁盘上的元数据也不含签名
    data = c.app.state.settings.data_dir
    for p in list((data / "models").rglob("*.json")) + list((data / "calibration").rglob("*.json")):
        seen.append(p.read_text("utf-8"))
    seen.append("\n".join(r.getMessage() + str(r.exc_info) for r in caplog.records))
    blob = "\n".join(seen)
    for sec in secrets:
        assert sec not in blob, sec


def test_url_failure_messages_do_not_echo_url(make_client, web):
    def deny(h):
        h.send_response(403)
        h.end_headers()

    base = web({"/gone": deny})
    c = url_client(make_client)
    r = c.post(M, json={"source": {"type": "url", "url": f"{base}/gone?Signature=SIGLEAK"}})
    j = wait_ready(c, M, r.json()["id"])
    assert j["status"] == "failed" and j["error"] == "下载链接已过期或无权限"
    assert "SIGLEAK" not in json.dumps(j)


def test_url_sync_rejections(make_client):
    c = make_client()  # 默认：仅 https + *.aliyuncs.com
    for u in (
        "http://b.oss-cn-shanghai.aliyuncs.com/k?Signature=SIGLEAK",
        "https://evil.example.com/k?Signature=SIGLEAK",
        "https://u:p@b.oss-cn-shanghai.aliyuncs.com/k?Signature=SIGLEAK",
        "https://127.0.0.1/k?Signature=SIGLEAK",
    ):
        r = c.post(M, json={"source": {"type": "url", "url": u}})
        assert r.status_code in (400, 403), (u, r.text)
        assert "SIGLEAK" not in r.text
    r = c.post(M, json={"source": "http://b.aliyuncs.com/k"})
    assert r.status_code == 400
    # 解析到私网地址的白名单域名
    import app.sources.http_download as hd

    orig = hd.default_resolver
    hd.default_resolver = lambda host, port: ["10.0.0.5"]
    try:
        r = c.post(M, json={"source": "https://b.oss-cn-shanghai.aliyuncs.com/k?Signature=SIGLEAK"})
    finally:
        hd.default_resolver = orig
    assert r.status_code == 403 and "SIGLEAK" not in r.text


def test_url_calibration_must_be_zip(make_client, web):
    base = web({"/x.png": lambda h: h.ok(png_bytes())})
    c = url_client(make_client)
    r = c.post(C, json={"source": {"type": "url", "url": f"{base}/x.png"}})
    assert r.status_code == 400


# ------------------------------------------------------------ 端到端
def test_end_to_end_oss_model_oss_prefix_qdq(qdq_client, fake_oss):
    c = qdq_client(**OSS_KW)
    fake_oss.put("bkt", "m/cnn.onnx", build_small_cnn_bytes())
    with zipfile.ZipFile(io.BytesIO(build_calibration_zip())) as z:
        for name in z.namelist():
            fake_oss.put("bkt", f"calib/{name.split('/')[-1]}", z.read(name))
    mid = c.post(M, json={"source": "oss://bkt/m/cnn.onnx"}).json()["id"]
    cid = c.post(C, json={"source": "oss://bkt/calib/"}).json()["id"]
    m = wait_ready(c, M, mid)
    k = wait_ready(c, C, cid)
    assert m["status"] == "ready" and k["status"] == "ready" and k["images"] == 12
    r = submit_qdq(c, mid, cid)  # 用下载记录 id 也可创建任务
    assert r.status_code == 202, r.text
    j = wait_status(c, r.json()["id"], {"succeeded", "failed", "cancelled"}, timeout=90)
    assert j["status"] == "succeeded", j.get("error")
    assert j["model_id"] == m["model_id"]
