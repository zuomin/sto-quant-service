import io
import time
import zipfile

import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image
from starlette.testclient import TestClient

from app.backends.fake import register_fakes, reset_counters
from app.backends.registry import BackendRegistry
from app.config import Settings
from app.main import create_app

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def build_onnx_bytes(shape=(1, 3, 32, 32), seed_bias: float = 0.0) -> bytes:
    """Conv + Relu，输入 1x3x32x32。seed_bias 用于生成内容不同的模型。"""
    import numpy as np

    w = helper.make_tensor(
        "W", TensorProto.FLOAT, [4, 3, 3, 3], np.full(4 * 27, 0.1 + seed_bias, "float32").tolist()
    )
    conv = helper.make_node("Conv", ["x", "W"], ["c"], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["c"], ["y"])
    g = helper.make_graph(
        [conv, relu],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [shape[0], 4, 32, 32])],
        initializer=[w],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="qs-test")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m.SerializeToString()


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return buf.getvalue()


@pytest.fixture
def onnx_bytes():
    return build_onnx_bytes()


@pytest.fixture
def make_settings(tmp_path):
    def _mk(**kw):
        base = dict(api_token=TOKEN, data_dir=tmp_path / "data", enable_fake_backend=True)
        base.update(kw)
        return Settings(**base)

    return _mk


@pytest.fixture
def make_client(make_settings):
    clients = []

    def _mk(**kw):
        reset_counters()
        settings = make_settings(**kw)
        reg = BackendRegistry()
        register_fakes(reg)
        tc = TestClient(create_app(settings, reg), headers=AUTH, raise_server_exceptions=False)
        tc.__enter__()
        clients.append(tc)
        return tc

    yield _mk
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def model_id(client, onnx_bytes):
    r = client.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)})
    assert r.status_code == 201, r.text
    return r.json()["model_id"]


def wait_status(client, job_id, want, timeout=15.0):
    end = time.time() + timeout
    j = None
    while time.time() < end:
        j = client.get(f"/api/v1/jobs/{job_id}").json()
        if j["status"] in want:
            return j
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting {want}, last={j}")


def submit(client, model_id, type_="fake", **options):
    r = client.post("/api/v1/jobs", json={"type": type_, "model_id": model_id, "options": options})
    assert r.status_code == 202, r.text
    return r.json()["id"]
