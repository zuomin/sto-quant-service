"""openvino_convert / openvino_ptq 端到端测试：真实 OpenVINO（+NNCF），经 API 提交。"""

import json
import sys
import time

import pytest
from starlette.testclient import TestClient

pytest.importorskip("openvino")

import openvino as ov  # noqa: E402

from app.backends.base import JobCancelled  # noqa: E402
from app.backends.fake import register_fakes, reset_counters  # noqa: E402
from app.backends.registry import BackendRegistry  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.conftest import (  # noqa: E402
    AUTH,
    build_small_cnn_bytes,
    upload_calibration,
    upload_model,
    wait_status,
)

DONE = {"succeeded", "failed", "cancelled"}
HAS_NNCF = True
try:
    import nncf  # noqa: F401
except Exception:  # noqa: BLE001
    HAS_NNCF = False
needs_nncf = pytest.mark.skipif(not HAS_NNCF, reason="nncf 未安装")


@pytest.fixture
def oc(make_settings):
    from app.backends.openvino_backend import OpenVinoBackend

    clients = []

    def _mk(**kw):
        reset_counters()
        reg = BackendRegistry()
        register_fakes(reg)
        reg.register(OpenVinoBackend())
        tc = TestClient(
            create_app(make_settings(**kw), reg), headers=AUTH, raise_server_exceptions=False
        )
        tc.__enter__()
        clients.append(tc)
        return tc

    yield _mk
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def c(oc):
    return oc()


@pytest.fixture
def mid(c):
    return upload_model(c, build_small_cnn_bytes())


@pytest.fixture
def cid(c):
    return upload_calibration(c)


class Run:
    def __init__(self, client, job):
        self.client, self.job, self.id = client, job, job["id"]

    def art(self, name):
        r = self.client.get(f"/api/v1/jobs/{self.id}/artifacts/{name}")
        assert r.status_code == 200, r.text
        return r.content

    @property
    def report(self):
        return json.loads(self.art("report.json"))


def submit(client, type_, model_id, calibration_id=None, **options):
    body = {"type": type_, "model_id": model_id, "options": options}
    if calibration_id:
        body["calibration_id"] = calibration_id
    return client.post("/api/v1/jobs", json=body)


def run_job(client, type_, model_id, calibration_id=None, status="succeeded", **options):
    r = submit(client, type_, model_id, calibration_id, **options)
    assert r.status_code == 202, r.text
    j = wait_status(client, r.json()["id"], DONE, timeout=120)
    assert j["status"] == status, (j["status"], j.get("error"))
    return Run(client, j)


def load_ir(run, tmp_path):
    d = tmp_path / f"ir_{run.id}"
    d.mkdir()
    (d / "model.xml").write_bytes(run.art("model.xml"))
    (d / "model.bin").write_bytes(run.art("model.bin"))
    return ov.Core().read_model(str(d / "model.xml")), d / "model.xml"


# ------------------------------------------------------------------ convert
@pytest.mark.parametrize("precision,min_cos", [("fp32", 0.99), ("fp16", 0.98)])
def test_convert_precisions(c, mid, cid, tmp_path, precision, min_cos):
    run = run_job(c, "openvino_convert", mid, cid, precision=precision)
    model, xml = load_ir(run, tmp_path)
    assert [o.get_any_name() for o in model.outputs] == ["y"]
    assert [i.get_any_name() for i in model.inputs] == ["x"]
    assert list(model.output(0).shape) == [1, 4, 16, 16]
    rep = run.report
    assert rep["parity"]["overall"]["min_cosine"] > min_cos
    assert rep["parity"]["source"] == "calibration_images" and rep["parity"]["images"] == 8
    assert rep["device_check"]["ok"] and rep["device_check"]["device"] == "CPU"
    assert rep["output_names"] == ["y"]
    for k in ("openvino", "options", "input", "model_size", "ops", "parity", "warnings", "schema"):
        assert k in rep
    assert rep["openvino"]["api"] in ("modern", "legacy")
    assert rep["options"]["precision"] == precision
    assert rep["model_size"]["bin_bytes"] > 0
    arts = {a["name"] for a in c.get(f"/api/v1/jobs/{run.id}/artifacts").json()["artifacts"]}
    assert {"model.xml", "model.bin", "report.json"} <= arts


def test_convert_fp16_smaller_than_fp32(c, mid, cid):
    # 小模型权重很少，用更大的 bin 比较：fp16 的 bin 不应大于 fp32
    a = run_job(c, "openvino_convert", mid, precision="fp32").report["model_size"]["bin_bytes"]
    b = run_job(c, "openvino_convert", mid, precision="fp16").report["model_size"]["bin_bytes"]
    assert b <= a


def test_convert_random_parity_without_calibration(c, mid):
    rep = run_job(c, "openvino_convert", mid, precision="fp32").report
    assert rep["parity"]["source"] == "seeded_random"
    assert rep["parity"]["overall"]["min_cosine"] > 0.999


def test_convert_device_check_toggle_and_real_compile(c, mid, monkeypatch):
    rep = run_job(c, "openvino_convert", mid, device_check=False).report
    assert rep["device_check"] is None
    rep = run_job(c, "openvino_convert", mid, device_check=True).report
    assert rep["device_check"]["compile_ms"] > 0 and rep["device_check"]["outputs"] == {
        "y": [1, 4, 16, 16]
    }


def test_convert_dynamic_needs_input_shape(c, tmp_path):
    mid = upload_model(c, build_small_cnn_bytes(dynamic=True))
    r = run_job(c, "openvino_convert", mid, status="failed")
    assert "input_shape" in (r.job["error"] or "")
    run = run_job(c, "openvino_convert", mid, precision="fp32", input_shape=[1, 3, 32, 32])
    model, _ = load_ir(run, tmp_path)
    assert list(model.input(0).shape) == [1, 3, 32, 32]
    run = run_job(c, "openvino_convert", mid, precision="fp32", input_shape={"x": [1, 3, 32, 32]})
    assert run.report["input"]["reshape_applied"] == {"x": [1, 3, 32, 32]}


def test_convert_reshape_batch(c, tmp_path):
    mid = upload_model(c, build_small_cnn_bytes(dynamic=True))
    run = run_job(
        c, "openvino_convert", mid, precision="fp32", input_shape=[1, 3, 32, 32], reshape_batch=2
    )
    model, _ = load_ir(run, tmp_path)
    assert list(model.input(0).shape)[0] == 2
    assert run.report["parity"]["overall"]["min_cosine"] > 0.99


def test_convert_mean_scale_baked(c, mid, cid, tmp_path):
    info = __import__("app.ov_compat", fromlist=["x"]).detect()
    if not info.supports_mean_scale:
        pytest.skip("该 OpenVINO 不支持 mean/scale")
    run = run_job(
        c,
        "openvino_convert",
        mid,
        cid,
        precision="fp32",
        mean_values=[10, 20, 30],
        scale_values=[2, 2, 2],
    )
    model, _ = load_ir(run, tmp_path)
    types = {op.get_type_name() for op in model.get_ops()}
    assert "Subtract" in types or "Add" in types
    assert run.report["parity"]["overall"]["min_cosine"] > 0.99


def test_convert_extra_input_model(c):
    mid = upload_model(c, build_small_cnn_bytes(extra_input=True))
    rep = run_job(c, "openvino_convert", mid, precision="fp32").report
    assert rep["input"]["image_input"] == "x"
    assert rep["parity"]["overall"]["min_cosine"] > 0.99


@pytest.mark.parametrize(
    "bad,key",
    [
        ({"precision": "int4"}, "precision"),
        ({"reshape_batch": 0}, "reshape_batch"),
        ({"layout": "zz!"}, "layout"),
        ({"mean_values": [1, 2]}, "mean_values"),
        ({"scale_values": [0, 1, 1]}, "scale_values"),
        ({"device_check": "yes"}, "device_check"),
        ({"input_shape": [1, 0, 3]}, "input_shape"),
        ({"bogus": 1}, "bogus"),
        ({"parity_images": -1}, "parity_images"),
        ({"preset": "mixed"}, "preset"),  # ptq 选项不能用于 convert
    ],
)
def test_convert_bad_options(c, mid, bad, key):
    r = submit(c, "openvino_convert", mid, **bad)
    assert r.status_code == 400 and key in r.json()["error"], r.text


def test_ptq_requires_calibration_and_bad_options(c, mid):
    if not HAS_NNCF:
        pytest.skip("nncf 未安装")
    run = run_job(c, "openvino_ptq", mid, status="failed")
    assert "calibration" in (run.job["error"] or "")
    for bad, key in [
        ({"preset": "fast"}, "preset"),
        ({"subset_size": 0}, "subset_size"),
        ({"model_type": "bert"}, "model_type"),
        ({"target_device": "tpu"}, "target_device"),
        ({"ignored_scope": {"names": "conv1"}}, "ignored_scope"),
        ({"ignored_scope": {"patterns": ["("]}}, "patterns"),
        ({"fast_bias_correction": 1}, "fast_bias_correction"),
        ({"precision": "fp16"}, "precision"),
    ]:
        r = submit(c, "openvino_ptq", mid, **bad)
        assert r.status_code == 400 and key in r.json()["error"], (bad, r.text)


def test_ptq_missing_nncf_gives_install_hint(c, mid, cid, monkeypatch):
    import app.backends.openvino_backend as mod

    def boom():
        raise ImportError("No module named 'nncf'")

    monkeypatch.setattr(mod, "_import_nncf", boom)
    r = submit(c, "openvino_ptq", mid, cid)
    assert r.status_code == 400
    assert "pip install nncf" in r.json()["error"]


# ---------------------------------------------------------------------- ptq
@needs_nncf
def test_ptq_int8_ir(c, mid, cid, tmp_path):
    run = run_job(c, "openvino_ptq", mid, cid, subset_size=12, benchmark_runs=10)
    model, _ = load_ir(run, tmp_path)
    types = [op.get_type_name() for op in model.get_ops()]
    assert types.count("FakeQuantize") > 0, sorted(set(types))
    rep = run.report
    assert rep["ops"]["fake_quantize"] == types.count("FakeQuantize")
    assert rep["nncf_version"] == nncf.__version__
    assert rep["parity"]["overall"]["min_cosine"] > 0.95
    assert rep["parity"]["overall"]["min_sqnr_db"] > 10
    b = rep["benchmark"]
    assert b["indicative_only"] is True and b["runs"] == 10
    assert b["int8_ir"]["median_ms"] > 0 and b["float_fp32_onnx"]["p90_ms"] > 0
    assert rep["calibration"]["subset_size_used"] == 12
    assert [o.get_any_name() for o in model.outputs] == ["y"]


@needs_nncf
def test_ptq_options_applied_and_ignored_scope(c, mid, cid):
    base = run_job(c, "openvino_ptq", mid, cid, subset_size=8, benchmark_runs=0).report
    ign = run_job(
        c,
        "openvino_ptq",
        mid,
        cid,
        subset_size=8,
        benchmark_runs=0,
        preset="mixed",
        fast_bias_correction=False,
        ignored_scope={"types": ["Add"]},
        compress_weights_fp16=False,
    ).report
    assert ign["benchmark"] is None
    assert ign["worker"]["ignored_scope_applied"] is True
    assert ign["ops"]["fake_quantize"] < base["ops"]["fake_quantize"]
    assert base["calibration"]["subset_size_used"] == 8  # 12 张图里取 8


@needs_nncf
def test_ptq_subset_bounded_by_images(c, mid, cid):
    rep = run_job(c, "openvino_ptq", mid, cid, benchmark_runs=0).report  # 默认 300
    assert rep["calibration"]["subset_size_used"] == 12


@needs_nncf
def test_ptq_deterministic_report(c, mid, cid):
    def stable(r):
        r = json.loads(json.dumps(r))
        for k in ("benchmark", "device_check", "work_seconds"):
            r.pop(k, None)
        return r

    a = run_job(c, "openvino_ptq", mid, cid, subset_size=10, benchmark_runs=0).report
    b = run_job(c, "openvino_ptq", mid, cid, subset_size=10, benchmark_runs=0).report
    assert stable(a) == stable(b)


def test_convert_deterministic_report(c, mid, cid):
    def stable(r):
        r = dict(r)
        for k in ("device_check", "work_seconds"):
            r.pop(k, None)
        return r

    a = run_job(c, "openvino_convert", mid, cid, precision="fp16").report
    b = run_job(c, "openvino_convert", mid, cid, precision="fp16").report
    assert stable(a) == stable(b)


# ------------------------------------------------------------------- cancel
def test_cancel_kills_worker(c, mid, monkeypatch):
    import app.backends.openvino_backend as mod

    monkeypatch.setattr(
        mod, "_worker_cmd", lambda spec: [sys.executable, "-c", "import time; time.sleep(120)"]
    )
    jid = submit(c, "openvino_convert", mid).json()["id"]
    wait_status(c, jid, {"running"})
    time.sleep(0.5)
    t0 = time.time()
    assert c.post(f"/api/v1/jobs/{jid}/cancel").status_code == 200
    wait_status(c, jid, {"cancelled"}, timeout=10)
    assert time.time() - t0 < 6


def test_cancel_between_stages(c, mid, monkeypatch):
    import app.backends.openvino_backend as mod

    orig = mod.OpenVinoBackend._device_check

    def slow(self, xml, feed):
        time.sleep(3)
        return orig(self, xml, feed)

    monkeypatch.setattr(mod.OpenVinoBackend, "_device_check", slow)
    jid = submit(c, "openvino_convert", mid).json()["id"]
    wait_status(c, jid, {"running"})
    time.sleep(1.0)
    c.post(f"/api/v1/jobs/{jid}/cancel")
    wait_status(c, jid, {"cancelled"}, timeout=15)
    assert JobCancelled  # 仅占位引用


# ------------------------------------------------------------- capabilities
def test_capabilities_openvino(c):
    j = c.get("/api/v1/capabilities").json()
    ovi = j["environment"]["openvino"]
    assert ovi["version"] == ov.get_version()
    assert ovi["api"] in ("modern", "legacy")
    assert "CPU" in ovi["devices"]
    assert ovi["nncf"] is HAS_NNCF
    assert set(j["backends"]["openvino"]["job_types"]) == {"openvino_convert", "openvino_ptq"}
    assert j["backends"]["openvino"]["requires_gpu"] is False
