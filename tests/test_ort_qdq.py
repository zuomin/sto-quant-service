"""onnx_qdq_ptq 端到端测试：真实 onnxruntime + 合成小 CNN + 通过 API 上传的校准集。"""

import json
import time

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import numpy_helper

from tests.conftest import (
    build_calibration_zip,
    build_small_cnn_bytes,
    submit_qdq,
    upload_calibration,
    upload_model,
    wait_status,
)

DONE = {"succeeded", "failed", "cancelled"}


@pytest.fixture
def qc(qdq_client):
    return qdq_client()


@pytest.fixture
def mid(qc):
    return upload_model(qc, build_small_cnn_bytes())


@pytest.fixture
def cid(qc):
    return upload_calibration(qc)


class Run:
    def __init__(self, client, job):
        self.client, self.job = client, job
        self.id = job["id"]

    def art(self, name):
        r = self.client.get(f"/api/v1/jobs/{self.id}/artifacts/{name}")
        assert r.status_code == 200, r.text
        return r.content

    @property
    def report(self):
        return json.loads(self.art("report.json"))

    @property
    def model(self):
        return onnx.load_from_string(self.art("model_qdq.onnx"))


def run_job(client, model_id, calibration_id, status="succeeded", **options):
    r = submit_qdq(client, model_id, calibration_id, **options)
    assert r.status_code == 202, r.text
    j = wait_status(client, r.json()["id"], DONE, timeout=60)
    assert j["status"] == status, (j["status"], j["error"])
    return Run(client, j)


def zero_points(model):
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    out = []
    for n in model.graph.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear") and len(n.input) > 2:
            out.append((n, inits[n.input[2]]))
    return out


def op_types(model):
    return [n.op_type for n in model.graph.node]


def float_nodes(model):
    """保持浮点的节点名：带权重算子看权重是否来自 DQ；其余看输出是否被 Q 消费。"""
    dq = {n.output[0] for n in model.graph.node if n.op_type == "DequantizeLinear"}
    q_in = {n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    out = set()
    for n in model.graph.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if n.op_type in ("Conv", "MatMul", "Gemm"):
            if n.input[1] not in dq:
                out.add(n.name)
        elif not any(o in q_in for o in n.output):
            out.add(n.name)
    return out


def test_registered_in_default_registry(make_settings):
    from app.backends.registry import build_default_registry

    b = build_default_registry(make_settings(enable_fake_backend=False)).for_type("onnx_qdq_ptq")
    assert b is not None and b.requires_gpu is False


@pytest.mark.parametrize("target", ["tensorrt", "openvino", "generic"])
def test_presets_end_to_end(qc, mid, cid, target):
    r = run_job(qc, mid, cid, target=target)
    m = r.model
    ops = op_types(m)
    assert "QuantizeLinear" in ops and "DequantizeLinear" in ops
    ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    rep = r.report
    assert rep["parity"]["overall"]["min_cosine"] > 0.95
    assert rep["options"]["target"] == target
    for k in (
        "options", "onnxruntime_version", "model_size", "nodes", "dtypes", "nonzero_zero_points",
        "warnings", "parity", "layer_report", "input", "schema",
    ):  # fmt: skip
        assert k in rep
    names = {a["name"] for a in qc.get(f"/api/v1/jobs/{r.id}/artifacts").json()["artifacts"]}
    assert names == {"model_qdq.onnx", "report.json", "calibration_summary.json"}
    assert r.job["result"]["target"] == target and r.job["result"]["parity"]["pass"] is True
    assert rep["model_size"]["qdq_bytes"] == len(r.art("model_qdq.onnx"))
    q = rep["nodes"]["quantize_linear"]
    assert q == ops.count("QuantizeLinear") and rep["nodes"]["dequantize_linear"] > 0
    acts = rep["dtypes"]["activation"]
    if target == "tensorrt":
        assert set(acts) == {"int8"} and rep["nonzero_zero_points"] == []
        assert all(not z.any() for _, z in zero_points(m))
        assert not [w for w in rep["warnings"] if w["code"].startswith("trt_asym")]
        assert rep["dtypes"]["weight_per_channel"] == 3
    else:
        assert "uint8" in acts and set(rep["dtypes"]["weight"]) == {"int8"}
        if target == "openvino":
            assert rep["dtypes"]["weight_per_channel"] == 3
        else:
            assert (
                rep["dtypes"]["weight_per_channel"] == 0 and rep["dtypes"]["weight_per_tensor"] == 3
            )


def test_tensorrt_weights_per_channel_scale_vector(qc, mid, cid):
    m = run_job(qc, mid, cid, target="tensorrt").model
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    w1 = [n for n in m.graph.node if n.op_type == "DequantizeLinear" and "w1" in n.input[0]]
    assert w1 and inits[w1[0].input[1]].shape == (8,)
    assert next(a.i for a in w1[0].attribute if a.name == "axis") == 0
    r2 = run_job(qc, mid, cid, target="tensorrt", per_channel=False).model
    inits = {i.name: numpy_helper.to_array(i) for i in r2.graph.initializer}
    w1 = [n for n in r2.graph.node if n.op_type == "DequantizeLinear" and "w1" in n.input[0]]
    assert inits[w1[0].input[1]].size == 1


def test_tensorrt_with_asymmetric_override_warns(qc, mid, cid):
    r = run_job(
        qc, mid, cid, target="tensorrt", activation_type="uint8", symmetric_activation=False
    )
    codes = {w["code"] for w in r.report["warnings"]}
    assert "trt_asymmetric_activation" in codes
    assert r.report["nonzero_zero_points"] or "uint8" in r.report["dtypes"]["activation"]


def test_nodes_to_exclude(qc, mid, cid):
    r = run_job(qc, mid, cid, nodes_to_exclude=["conv2"])
    assert "conv2" in float_nodes(r.model)
    ex = {e["name"]: e["reason"] for e in r.report["nodes"]["excluded"]}
    assert ex == {"conv2": "nodes_to_exclude"}
    assert "conv1" not in float_nodes(r.model)


def test_exclude_regex_name_and_optype(qc, mid, cid):
    r = run_job(qc, mid, cid, exclude_regex=["^conv1$"])
    assert "conv1" in float_nodes(r.model)
    r = run_job(qc, mid, cid, exclude_regex=["^op:Conv$"])
    fl = float_nodes(r.model)
    assert {"conv1", "conv2", "head"} <= fl
    assert all(e["op_type"] == "Conv" for e in r.report["nodes"]["excluded"])
    assert r.report["nodes"]["excluded"][0]["reason"] == "exclude_regex:^op:Conv$"


def test_exclude_output_producers(qc, mid, cid):
    r = run_job(qc, mid, cid, exclude_output_producers=True)
    names = {e["name"] for e in r.report["nodes"]["excluded"]}
    assert names == {"head"}  # 输出由 head 产生；head 的输入来自 MaxPool，不是 Conv/MatMul/Gemm
    assert "head" in float_nodes(r.model)
    assert "conv1" not in float_nodes(r.model)


def test_exclude_output_producers_includes_feeding_conv(qc, cid):
    # 输出由 Add(aux) 产生，head Conv 为其 feeder
    mid = upload_model(qc, build_small_cnn_bytes(extra_input=True))
    r = run_job(qc, mid, cid, input_name="x", exclude_output_producers=True)
    ex = {e["name"]: e["reason"] for e in r.report["nodes"]["excluded"]}
    assert ex == {
        "aux_add": "exclude_output_producers:producer",
        "head": "exclude_output_producers:feeder",
    }
    assert {"head", "aux_add"} <= float_nodes(r.model)


@pytest.mark.parametrize("method", ["minmax", "entropy", "percentile"])
def test_calibrate_methods(qc, mid, cid, method):
    extra = {"percentile": 99.9} if method == "percentile" else {}
    r = run_job(qc, mid, cid, calibrate_method=method, **extra)
    assert r.report["parity"]["overall"]["min_cosine"] > 0.95
    assert r.report["options"]["calibrate_method"] == method


def test_dynamic_model_requires_input_shape(qc, cid):
    mid = upload_model(qc, build_small_cnn_bytes(dynamic=True))
    r = run_job(qc, mid, cid, status="failed")
    assert "input_shape" in r.job["error"]
    ok = run_job(qc, mid, cid, input_shape=[1, 3, 32, 32])
    assert ok.report["input"]["shape"] == [1, 3, 32, 32]
    bad = run_job(qc, upload_model(qc, build_small_cnn_bytes()), cid, status="failed",
                  input_shape=[1, 3, 64, 64])  # fmt: skip
    assert "不一致" in bad.job["error"]


def test_multi_input_requires_input_name(qc, cid):
    mid = upload_model(qc, build_small_cnn_bytes(extra_input=True))
    r = run_job(qc, mid, cid, status="failed")
    assert "input_name" in r.job["error"]
    ok = run_job(qc, mid, cid, input_name="x")
    assert ok.report["input"]["extra_inputs_zero_filled"] == {"aux": [1, 4, 1, 1]}
    assert ok.report["parity"]["overall"]["min_cosine"] > 0.95
    bad = run_job(qc, mid, cid, status="failed", input_name="nope")
    assert "nope" in bad.job["error"]


@pytest.mark.parametrize(
    "opts,key",
    [
        ({"bogus": 1}, "bogus"),
        ({"target": "tflite"}, "target"),
        ({"calibrate_method": "kl"}, "calibrate_method"),
        ({"percentile": 99.9}, "percentile"),
        ({"calibrate_method": "percentile", "percentile": 10}, "percentile"),
        ({"per_channel": "yes"}, "per_channel"),
        ({"activation_type": "int4"}, "activation_type"),
        ({"weight_type": 8}, "weight_type"),
        ({"op_types_to_quantize": ["NoSuchOp"]}, "op_types_to_quantize"),
        ({"exclude_regex": ["("]}, "exclude_regex"),
        ({"nodes_to_exclude": "conv1"}, "nodes_to_exclude"),
        ({"max_images": 0}, "max_images"),
        ({"max_images": 5001}, "max_images"),
        ({"shuffle_seed": 1.5}, "shuffle_seed"),
        ({"input_shape": [1, 3, 32]}, "input_shape"),
        ({"preprocess": {"resize": "crop"}}, "resize"),
        ({"preprocess": {"nope": 1}}, "nope"),
        ({"parity_images": -1}, "parity_images"),
        ({"layer_report_top_n": 0}, "layer_report_top_n"),
    ],
)
def test_bad_options_rejected_with_key(qc, mid, cid, opts, key):
    r = submit_qdq(qc, mid, cid, **opts)
    assert r.status_code == 400
    assert key in r.json()["error"]


def test_missing_calibration_set(qc, mid):
    r = run_job(qc, mid, None, status="failed")
    assert "calibration_id" in r.job["error"]
    r = submit_qdq(qc, mid, "0" * 32)
    assert r.status_code == 404


def test_unknown_node_in_exclude_fails_clearly(qc, mid, cid):
    r = run_job(qc, mid, cid, status="failed", nodes_to_exclude=["nope"])
    assert "nope" in r.job["error"]


def test_max_images_and_calibration_summary(qc, mid, cid):
    r = run_job(qc, mid, cid, max_images=5, shuffle_seed=3, parity_images=2)
    s = json.loads(r.art("calibration_summary.json"))
    assert s["used_images"] == 5 and s["available_images"] == 12 and len(s["files"]) == 5
    assert s["shuffle_seed"] == 3 and s["input_name"] == "x"
    assert r.report["parity"]["images"] == 2
    r2 = run_job(qc, mid, cid, max_images=5, shuffle_seed=3)
    assert json.loads(r2.art("calibration_summary.json"))["files"] == s["files"]
    r3 = run_job(qc, mid, cid, max_images=5, shuffle_seed=4)
    assert json.loads(r3.art("calibration_summary.json"))["files"] != s["files"]


def test_determinism_report_and_model(qc, mid, cid):
    a = run_job(qc, mid, cid, target="openvino", calibrate_method="entropy")
    b = run_job(qc, mid, cid, target="openvino", calibrate_method="entropy")
    assert a.art("report.json") == b.art("report.json")
    assert a.art("model_qdq.onnx") == b.art("model_qdq.onnx")
    assert a.art("calibration_summary.json") == b.art("calibration_summary.json")


def test_layer_report_well_formed(qc, mid, cid):
    lay = run_job(qc, mid, cid, layer_report_top_n=3).report["layer_report"]
    assert lay["available"] and lay["tensors_compared"] >= 5
    w = lay["worst"]
    assert len(w) == 3 and [x["sqnr_db"] for x in w] == sorted(x["sqnr_db"] for x in w)
    real = {"conv1": "Conv", "relu1": "Relu", "conv2": "Conv", "add": "Add", "relu2": "Relu",
            "pool": "MaxPool", "head": "Conv"}  # fmt: skip
    for x in w:
        assert real[x["producer"]["name"]] == x["producer"]["op_type"]
        assert x["compare_at"] in ("dq_output", "same_name")
    fd = lay["first_divergence"]
    assert fd is None or fd["sqnr_db"] < lay["sqnr_warn_db"]


def test_layer_report_disabled(qc, mid, cid):
    lay = run_job(qc, mid, cid, layer_report=False).report["layer_report"]
    assert lay == {"available": False, "reason": "layer_report=false"}


def test_layer_report_localises_sabotaged_layer(qc, cid, monkeypatch):
    """conv2 一个通道权重放大 1e4 倍 + 逐张量权重量化：其余通道被量化为 0。"""
    import app.layer_report as lr

    # 小模型每层 SQNR 都 >20dB（能量被大通道主导），把阈值抬到 30dB 以演示首个发散点
    monkeypatch.setattr(lr, "LAYER_SQNR_WARN_DB", 30.0)
    mid = upload_model(qc, build_small_cnn_bytes(sabotage=True))
    r = run_job(qc, mid, cid, per_channel=False, parity_images=4, layer_report_top_n=20)
    lay = r.report["layer_report"]
    assert lay["available"]
    by_tensor = {x["tensor"]: x for x in lay["worst"]}
    # conv1/relu1 不受影响（先于 conv2），conv2 输出以及之后更差
    assert by_tensor["c1"]["sqnr_db"] > by_tensor["c2"]["sqnr_db"]
    assert by_tensor["r1"]["sqnr_db"] > by_tensor["c2"]["sqnr_db"]
    fd = lay["first_divergence"]
    assert fd["tensor"] == "c2" and fd["producer"] == {"name": "conv2", "op_type": "Conv"}


def test_layer_report_failure_is_non_fatal():
    from app.layer_report import build_layer_report

    m = onnx.load_from_string(build_small_cnn_bytes())
    out = build_layer_report(
        m, m, [{"wrong_input": np.zeros((1, 3, 32, 32), "float32")}], 3, lambda: None
    )
    assert out["available"] is False and out["reason"]


def test_cancel_mid_run(qc, mid, cid, monkeypatch):
    import app.backends.ort_qdq as mod

    real = mod.preprocess_image

    def slow(*a, **k):
        time.sleep(0.3)
        return real(*a, **k)

    monkeypatch.setattr(mod, "preprocess_image", slow)
    jid = submit_qdq(qc, mid, cid).json()["id"]
    wait_status(qc, jid, {"running"})
    time.sleep(0.5)
    assert qc.post(f"/api/v1/jobs/{jid}/cancel").status_code == 200
    j = wait_status(qc, jid, {"cancelled"}, timeout=10)
    assert j["error_reason"] == "cancelled"
    assert "model_qdq.onnx" not in {
        a["name"] for a in qc.get(f"/api/v1/jobs/{jid}/artifacts").json()["artifacts"]
    }


def test_preprocess_failure_falls_back(qc, mid, cid, monkeypatch):
    import onnxruntime.quantization as q

    def boom(*a, **k):
        raise RuntimeError("shape inference exploded")

    monkeypatch.setattr(q, "quant_pre_process", boom)
    r = run_job(qc, mid, cid)
    assert r.report["pre_process"]["ok"] is False
    assert "shape inference exploded" in qc.get(f"/api/v1/jobs/{r.id}/logs").text


def test_scale_mismatch_warning_detected():
    from onnx import TensorProto, helper

    from app.onnx_tools import analyze_qdq

    def init(n, v, dt=TensorProto.FLOAT):
        return helper.make_tensor(n, dt, [], [v])

    g = helper.make_graph(
        [
            helper.make_node("DequantizeLinear", ["a", "s1", "z"], ["da"], name="dqa"),
            helper.make_node("DequantizeLinear", ["b", "s2", "z"], ["db"], name="dqb"),
            helper.make_node("Add", ["da", "db"], ["y"], name="add"),
        ],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.INT8, [1]),
            helper.make_tensor_value_info("b", TensorProto.INT8, [1]),
        ],  # fmt: skip
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        initializer=[init("s1", 0.1), init("s2", 0.2), init("z", 0, TensorProto.INT8)],
    )
    an = analyze_qdq(helper.make_model(g), candidate_ops={"Add"}, excluded={})
    w = [x for x in an["warnings"] if x["code"] == "qdq_scale_mismatch"]
    assert (
        w and w[0]["node"] == "add" and w[0]["scales"] == [pytest.approx(0.1), pytest.approx(0.2)]
    )


def test_builder_zip_is_deterministic():
    assert build_calibration_zip(n=3) == build_calibration_zip(n=3)
