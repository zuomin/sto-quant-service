import pytest
from starlette.testclient import TestClient

from app.backends.registry import BackendRegistry
from app.config import ConfigError, Settings
from app.main import create_app
from tests.conftest import TOKEN, build_onnx_bytes, make_zip, png_bytes


def test_healthz_open_and_auth(make_client):
    c = make_client()
    anon = TestClient(c.app)
    assert anon.get("/healthz").json() == {"status": "ok"}
    r = anon.get("/api/v1/models")
    assert r.status_code == 401 and "error" in r.json()
    r = anon.get("/api/v1/models", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    r = anon.get("/api/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert anon.get("/docs").status_code == 200


def test_allow_no_auth(make_settings):
    s = make_settings(api_token=None, allow_no_auth=True)
    with TestClient(create_app(s, BackendRegistry())) as c:
        assert c.get("/api/v1/models").status_code == 200


def test_config_requires_token():
    with pytest.raises(ConfigError):
        Settings.from_env({})
    assert Settings.from_env({"QS_ALLOW_NO_AUTH": "1"}).allow_no_auth
    s = Settings.from_env({"QS_API_TOKEN": "t", "QS_ALLOWED_MODEL_ROOTS": "/a:/b"})
    assert [str(p) for p in s.allowed_model_roots] and s.max_upload_mb == 2048
    assert s.tensorrt_root == "/opt/navidia/TensorRT-8.6.1.6"
    with pytest.raises(ConfigError):
        Settings.from_env({"QS_API_TOKEN": "t", "QS_MAX_UPLOAD_MB": "x"})


def test_upload_dedupe_and_info(client, onnx_bytes):
    r = client.post("/api/v1/models", files={"file": ("../../m.onnx", onnx_bytes)})
    assert r.status_code == 201
    j = r.json()
    assert j["size"] == len(onnx_bytes) and len(j["sha256"]) == 64
    assert j["inputs"] == [{"name": "x", "dtype": "float", "shape": [1, 3, 32, 32]}]
    assert j["outputs"][0]["name"] == "y" and j["opset"] == 13 and j["producer"] == "qs-test"
    r2 = client.post("/api/v1/models", files={"file": ("again.onnx", onnx_bytes)})
    assert r2.status_code == 200 and r2.json()["model_id"] == j["model_id"]
    other = client.post("/api/v1/models", files={"file": ("o.onnx", build_onnx_bytes(seed_bias=1))})
    assert other.json()["model_id"] != j["model_id"]
    assert len(client.get("/api/v1/models").json()["models"]) == 2
    assert client.get(f"/api/v1/models/{j['model_id']}").json()["sha256"] == j["sha256"]
    assert client.get("/api/v1/models/" + "0" * 64).status_code == 404
    assert client.get("/api/v1/models/..%2f..").status_code == 404


def test_upload_invalid_onnx(client):
    r = client.post("/api/v1/models", files={"file": ("m.onnx", b"not onnx at all")})
    assert r.status_code == 400 and "ONNX" in r.json()["error"]
    assert client.post("/api/v1/models", files={"other": ("m", b"x")}).status_code == 400


def test_upload_size_limit(make_client, onnx_bytes):
    c = make_client(max_upload_mb=1)
    big = b"\0" * (3 * 1024 * 1024)
    r = c.post("/api/v1/models", files={"file": ("m.onnx", big)})
    assert r.status_code == 413 and "error" in r.json()
    # 小于总限制但内容超限：spool 阶段拦截（限制 1MB，文件 1MB+1 字节，含余量时由 spool 拒绝）
    r = c.post("/api/v1/models", files={"file": ("m.onnx", b"\0" * (1024 * 1024 + 10))})
    assert r.status_code == 413
    assert c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).status_code == 201


def test_server_path_allowlist(make_client, tmp_path, onnx_bytes):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "m.onnx").write_bytes(onnx_bytes)
    (tmp_path / "outside.onnx").write_bytes(onnx_bytes)
    c = make_client(allowed_model_roots=[root.resolve()])
    ok = c.post("/api/v1/models", json={"server_path": str(root / "m.onnx")})
    assert ok.status_code == 201
    for bad in (
        str(tmp_path / "outside.onnx"),
        str(root / ".." / "outside.onnx"),
        str(root / ".." / ".." / "etc" / "passwd"),
        "/etc/passwd",
    ):
        r = c.post("/api/v1/models", json={"server_path": bad})
        assert r.status_code in (403, 404), (bad, r.text)
    assert (
        c.post("/api/v1/models", json={"server_path": str(root / "nope.onnx")}).status_code == 404
    )
    assert c.post("/api/v1/models", json={}).status_code == 400
    assert c.post("/api/v1/models", json={"server_path": str(root)}).status_code == 400
    # 未配置白名单：一律拒绝
    c2 = make_client()
    assert c2.post("/api/v1/models", json={"server_path": str(root / "m.onnx")}).status_code == 403


def test_calibration_zip_upload(client):
    P = png_bytes()
    z = make_zip({"/imgs/a.png": P, "/imgs/b.png": P, "/imgs/note.txt": b"x"})
    r = client.post("/api/v1/calibration-sets", files={"file": ("c.zip", z)})
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["images"] == 2 and j["bytes"] == 2 * len(P)
    assert client.get(f"/api/v1/calibration-sets/{j['calibration_id']}").json() == j
    assert client.get("/api/v1/calibration-sets/" + "0" * 32).status_code == 404
    bad = client.post(
        "/api/v1/calibration-sets", files={"file": ("c.zip", make_zip({"../x.png": P}))}
    )
    assert bad.status_code == 400 and "error" in bad.json()
    assert (
        client.post("/api/v1/calibration-sets", files={"file": ("c.zip", b"junk")}).status_code
        == 400
    )


def test_calibration_server_path(make_client, tmp_path):
    root = tmp_path / "root"
    d = root / "imgs"
    d.mkdir(parents=True)
    (d / "a.png").write_bytes(png_bytes())
    (d / "b.jpg").write_bytes(png_bytes())
    c = make_client(allowed_model_roots=[root.resolve()])
    r = c.post("/api/v1/calibration-sets", json={"server_path": str(d)})
    assert r.status_code == 201 and r.json()["images"] == 2
    assert (
        c.post("/api/v1/calibration-sets", json={"server_path": str(tmp_path)}).status_code == 403
    )


def test_error_shapes(client):
    r = client.get("/api/v1/nope")
    assert r.status_code == 404 and set(r.json()) == {"error"}
    r = client.post("/api/v1/jobs", json={"type": 1})
    assert r.status_code == 422 and set(r.json()) == {"error"}
    r = client.post("/api/v1/models", content=b"{bad", headers={"content-type": "application/json"})
    assert r.status_code == 400 and set(r.json()) == {"error"}


def test_500_does_not_leak(make_client, monkeypatch):
    c = make_client()
    import app.main as m

    def boom(*a, **k):
        raise RuntimeError("secret /path/trace")

    monkeypatch.setattr(m.capabilities, "collect", boom)
    r = c.get("/api/v1/capabilities")
    assert r.status_code == 500 and r.json() == {"error": "服务内部错误"}
