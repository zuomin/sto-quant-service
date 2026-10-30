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


# ---------------------------------------------------------------- QDQ 测试夹具
def _init(name, arr):
    import numpy as np
    from onnx import numpy_helper

    return numpy_helper.from_array(np.asarray(arr, dtype="float32"), name)


def build_small_cnn_bytes(
    *, seed: int = 0, dynamic: bool = False, extra_input: bool = False, sabotage: bool = False
) -> bytes:
    """Conv-Relu-Conv + 残差 Add + MaxPool + 末端 Conv head，输入 1x3x32x32，权重固定种子。

    节点名：conv1 relu1 conv2 add relu2 pool head；输出 y (1x4x16x16)。
    dynamic=True：输入/输出 N,H,W 为符号维度；extra_input=True：多一个输入 aux (1x4x1x1)，
    加到 head 输出上；sabotage=True：conv2 的一个输出通道权重放大 1e4 倍（配合 per_channel=false）。
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    def w(*shape, s=0.2):
        return (rng.normal(size=shape) * s).astype("float32")

    w2 = w(8, 8, 3, 3)
    if sabotage:
        w2[0] *= 1e4
    inits = [
        _init("w1", w(8, 3, 3, 3)),
        _init("b1", w(8, s=0.05)),
        _init("w2", w2),
        _init("b2", w(8, s=0.05)),
        _init("wh", w(4, 8, 1, 1)),
        _init("bh", w(4, s=0.05)),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], name="conv2", pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["c2", "r1"], ["a"], name="add"),
        helper.make_node("Relu", ["a"], ["r2"], name="relu2"),
        helper.make_node(
            "MaxPool", ["r2"], ["p"], name="pool", kernel_shape=[2, 2], strides=[2, 2]
        ),
    ]
    head_out = "h" if extra_input else "y"
    nodes.append(helper.make_node("Conv", ["p", "wh", "bh"], [head_out], name="head"))
    inputs = [
        helper.make_tensor_value_info(
            "x", TensorProto.FLOAT, ["N", 3, "H", "W"] if dynamic else [1, 3, 32, 32]
        )
    ]
    if extra_input:
        inputs.append(helper.make_tensor_value_info("aux", TensorProto.FLOAT, [1, 4, 1, 1]))
        nodes.append(helper.make_node("Add", ["h", "aux"], ["y"], name="aux_add"))
    out_shape = ["N", 4, "H2", "W2"] if dynamic else [1, 4, 16, 16]
    g = helper.make_graph(
        nodes,
        "cnn",
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="qs-test")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m.SerializeToString()


def build_calibration_zip(n: int = 12, size=(48, 40), seed: int = 0, bright_last: bool = False):
    """合成校准集：带结构（渐变 + 方块）的种子随机图片，通过 API 上传的 zip 字节。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    entries = {}
    for i in range(n):
        h, w_ = size[1], size[0]
        yy, xx = np.mgrid[0:h, 0:w_]
        base = (xx / w_ * 120 + yy / h * 80)[..., None] * rng.uniform(0.5, 1.5, 3)
        img = base + rng.normal(0, 10, (h, w_, 3))
        y0, x0 = rng.integers(0, h // 2), rng.integers(0, w_ // 2)
        img[y0 : y0 + h // 3, x0 : x0 + w_ // 3] = rng.uniform(0, 255, 3)
        if bright_last and i == n - 1:
            img[:] = 255
        buf = io.BytesIO()
        Image.fromarray(np.clip(img, 0, 255).astype("uint8")).save(buf, "PNG")
        entries[f"img_{i:03d}.png"] = buf.getvalue()
    return make_zip(entries)


@pytest.fixture
def qdq_client(make_settings):
    """带真实 ort_qdq 后端（和 fake）的客户端。"""
    from app.backends.ort_qdq import OrtQdqBackend

    clients = []

    def _mk(**kw):
        reset_counters()
        reg = BackendRegistry()
        register_fakes(reg)
        reg.register(OrtQdqBackend())
        tc = TestClient(
            create_app(make_settings(**kw), reg), headers=AUTH, raise_server_exceptions=False
        )
        tc.__enter__()
        clients.append(tc)
        return tc

    yield _mk
    for c in clients:
        c.__exit__(None, None, None)


def upload_model(client, data: bytes) -> str:
    r = client.post("/api/v1/models", files={"file": ("m.onnx", data)})
    assert r.status_code == 201, r.text
    return r.json()["model_id"]


def upload_calibration(client, data: bytes | None = None) -> str:
    r = client.post(
        "/api/v1/calibration-sets", files={"file": ("c.zip", data or build_calibration_zip())}
    )
    assert r.status_code == 201, r.text
    return r.json()["calibration_id"]


def submit_qdq(client, model_id, calibration_id=None, **options):
    body = {"type": "onnx_qdq_ptq", "model_id": model_id, "options": options}
    if calibration_id:
        body["calibration_id"] = calibration_id
    return client.post("/api/v1/jobs", json=body)


@pytest.fixture
def fake_oss(monkeypatch):
    from tests import fake_oss2

    return fake_oss2.install(monkeypatch)
