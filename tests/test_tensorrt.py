"""tensorrt_build / tensorrt_ptq 端到端测试：假 trtexec（tests/trt_fakes.py），全程无需 GPU。

这些测试证明的是“服务的参数构造/解析/报告/取消逻辑”，不证明真实 TensorRT 的行为。
"""

import json
import sys
import time

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from starlette.testclient import TestClient

from app.backends.fake import register_fakes, reset_counters
from app.backends.registry import BackendRegistry
from app.backends.tensorrt_backend import TensorRtBackend
from app.main import create_app
from tests.conftest import (
    AUTH,
    build_small_cnn_bytes,
    upload_calibration,
    upload_model,
    wait_status,
)
from tests.trt_fakes import argv_log, make_fake_root, make_fake_smi

DONE = {"succeeded", "failed", "cancelled"}


@pytest.fixture
def trt(make_settings, tmp_path, monkeypatch):
    """返回 (mk, env)：mk(**settings_kw) -> TestClient；假 trtexec 与 argv 记录文件已就绪。"""
    root = make_fake_root(tmp_path)
    log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_TRT_ARGV_LOG", str(log))
    clients = []

    class Env:
        pass

    env = Env()
    env.root, env.log, env.tmp = root, log, tmp_path
    env.settings = None

    def mk(**kw):
        reset_counters()
        kw.setdefault("tensorrt_root", str(root))
        kw.setdefault("skip_gpu_check", True)
        settings = make_settings(**kw)
        env.settings = settings
        reg = BackendRegistry()
        register_fakes(reg)
        reg.register(TensorRtBackend(settings))
        tc = TestClient(create_app(settings, reg), headers=AUTH, raise_server_exceptions=False)
        tc.__enter__()
        clients.append(tc)
        return tc

    yield mk, env
    for c in clients:
        c.__exit__(None, None, None)


def qdq_model_bytes() -> bytes:
    """x -> Q -> DQ -> Conv -> y，显式量化最小样例（ORT 可运行）。"""
    scale = numpy_helper.from_array(np.asarray(0.02, np.float32), "s")
    zp = numpy_helper.from_array(np.asarray(0, np.int8), "zp")
    w = numpy_helper.from_array(np.full((4, 3, 3, 3), 0.1, np.float32), "W")
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["xq"], name="q1"),
        helper.make_node("DequantizeLinear", ["xq", "s", "zp"], ["xd"], name="dq1"),
        helper.make_node("Conv", ["xd", "W"], ["y"], name="conv", pads=[1, 1, 1, 1]),
    ]
    g = helper.make_graph(
        nodes,
        "q",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 32, 32])],
        initializer=[scale, zp, w],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m.SerializeToString()


def run_job(c, mid, type_="tensorrt_build", cid=None, expect="succeeded", **options):
    body = {"type": type_, "model_id": mid, "options": options}
    if cid:
        body["calibration_id"] = cid
    r = c.post("/api/v1/jobs", json=body)
    assert r.status_code == 202, r.text
    j = wait_status(c, r.json()["id"], DONE, timeout=40)
    assert j["status"] == expect, j
    return j


def artifact(c, j, name):
    r = c.get(f"/api/v1/jobs/{j['id']}/artifacts/{name}")
    assert r.status_code == 200, (name, r.text)
    return r.content


def report(c, j):
    return json.loads(artifact(c, j, "report.json"))


FAST = dict(benchmark=False, parity_images=0)


# ------------------------------------------------------------- options
@pytest.mark.parametrize(
    "opts,needle",
    [
        ({"bogus": 1}, "bogus"),
        ({"precision": "fp8"}, "precision"),
        ({"workspace_mib": 1}, "workspace_mib"),
        ({"builder_optimization_level": 6}, "builder_optimization_level"),
        ({"min_shape": {"x": [1, 3, 8, 8]}}, "同时提供"),
        (
            {
                "min_shape": {"x": [1, 3, 9, 8]},
                "opt_shape": {"x": [1, 3, 8, 8]},
                "max_shape": {"x": [1, 3, 16, 8]},
            },
            "min <= opt <= max",
        ),
        (
            {
                "min_shape": {"x": [1, 3]},
                "opt_shape": {"x": [1, 3, 8]},
                "max_shape": {"x": [1, 3, 8]},
            },
            "维数",
        ),
        (
            {"min_shape": {"x": [1]}, "opt_shape": {"y": [1]}, "max_shape": {"x": [1]}},
            "输入名集合",
        ),
        ({"extra_trtexec_args": ["--saveEngine=/tmp/x"]}, "不允许"),
        ({"extra_trtexec_args": ["--calib=/etc/passwd"]}, "不允许"),
        ({"extra_trtexec_args": ["--tacticSources=/etc/passwd"]}, "值只含"),
        ({"extra_trtexec_args": ["--noTF32=1"]}, "不接受值"),
        ({"layer_precisions": {"conv1": "fp16"}}, "precision_constraints"),
        (
            {"layer_precisions": {"a,b": "fp16"}, "precision_constraints": "obey"},
            "层名",
        ),
        ({"precision": "fp16", "int8_mode": "explicit_qdq"}, "int8"),
        ({"precision": "int8", "int8_mode": "calib_cache"}, "calibration_cache_job_id"),
        ({"calibration_cache_job_id": "../etc"}, "任务 id"),
        ({"sparsity": "yes"}, "sparsity"),
        ({"benchmark_duration_s": 9999}, "benchmark_duration_s"),
    ],
)
def test_validate_rejects(trt, opts, needle):
    mk, _ = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    r = c.post("/api/v1/jobs", json={"type": "tensorrt_build", "model_id": mid, "options": opts})
    assert r.status_code == 400, r.text
    assert needle in r.text


def test_ptq_validate(trt):
    mk, _ = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    for opts, needle in [
        ({"calibration_algorithm": "x"}, "calibration_algorithm"),
        ({"precision": "int8"}, "precision"),  # ptq 不接受 build 专属选项
        ({"batch_size": 0}, "batch_size"),
        ({"max_images": 0}, "max_images"),
    ]:
        r = c.post("/api/v1/jobs", json={"type": "tensorrt_ptq", "model_id": mid, "options": opts})
        assert r.status_code == 400 and needle in r.text, r.text


# ------------------------------------------------------------- build 参数
def test_fp16_build_exact_args_and_artifacts(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("PATH", f"{make_fake_smi(env.tmp)}:/usr/bin:/bin")
    c = mk(skip_gpu_check=False)
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, parity_images=2)
    build = argv_log(env.log)[0]
    art = f"{env.settings.data_dir}/jobs/{j['id']}/artifacts"
    model_path = env.settings.data_dir / "models"
    onnx_arg = next(a for a in build if a.startswith("--onnx="))
    assert str(model_path) in onnx_arg
    cache = env.settings.data_dir / "timing_cache" / "nvidia-geforce-rtx-3090-trt8.6.1.6.cache"
    assert build == [
        onnx_arg,
        f"--saveEngine={art}/model.engine",
        "--fp16",
        "--memPoolSize=workspace:4096MiB",
        f"--timingCacheFile={cache}",
        "--profilingVerbosity=detailed",
        f"--exportLayerInfo={art}/layers.json",
        "--skipInference",
    ]
    assert cache.exists()
    names = {a["name"] for a in c.get(f"/api/v1/jobs/{j['id']}/artifacts").json()["artifacts"]}
    assert {"model.engine", "build.log", "layers.json", "benchmark.json", "report.json"} <= names
    rep = report(c, j)
    assert rep["verification"].startswith("未在真实 GPU")
    assert rep["tensorrt"]["version_from_root"] == "8.6.1.6"
    assert rep["tensorrt"]["trtexec_version"] == "8.6.1"
    assert rep["environment"]["gpu"]["name"] == "NVIDIA GeForce RTX 3090"
    assert rep["environment"]["gpu"]["compute_cap"] == "8.6"
    assert rep["environment"]["cuda_driver_api_version"] == "12.4"
    eng = rep["engine"]
    assert eng["bytes"] > 0 and len(eng["sha256"]) == 64
    assert "GPU 架构" in " ".join(eng["portability"]["must_match"])
    assert eng["portability"]["built_for"]["compute_cap"] == "8.6"
    # layer info 汇总
    assert rep["layers"]["layers"] == 4
    assert rep["layers"]["by_precision"] == {"fp16": 1, "fp32": 1, "int8": 2}
    # benchmark.json
    b = json.loads(artifact(c, j, "benchmark.json"))
    assert b["ok"] and b["throughput_qps"] == 760.5
    assert b["gpu_compute"]["median_ms"] == 1.2 and b["latency"]["p99_ms"] == 1.7
    assert b["indicative_only"] is True
    bench_cmd = argv_log(env.log)[1]
    assert bench_cmd == [
        f"--loadEngine={art}/model.engine",
        "--iterations=200",
        "--warmUp=500",
        "--duration=3",
        "--noDataTransfers",
        "--useSpinWait",
    ]
    # parity：假 trtexec 用 ORT 算同样的输出 -> cosine≈1
    p = rep["parity"]
    assert p["available"] and p["images"] == 2 and p["source"] == "seeded_random"
    assert p["overall"]["min_cosine"] > 0.9999 and p["overall"]["pass"]
    parity_cmd = argv_log(env.log)[2]
    assert parity_cmd[:4] == [
        f"--loadEngine={art}/model.engine",
        "--iterations=1",
        "--warmUp=0",
        "--duration=0",
    ]
    assert parity_cmd[4].startswith("--loadInputs=x:") and parity_cmd[5].startswith(
        "--exportOutput="
    )
    assert j["result"]["engine_sha256"] == eng["sha256"]


def test_parity_uses_calibration_images(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    cid = upload_calibration(c)
    j = run_job(c, mid, cid=cid, parity_images=2, benchmark=False)
    p = report(c, j)["parity"]
    assert p["available"] and p["source"] == "calibration_images" and p["images"] == 2


def test_parity_weird_export_format_is_not_fatal(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_EXPORT_FORMAT", "weird")
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, parity_images=1, benchmark=False)
    p = report(c, j)["parity"]
    assert p["available"] is False and "--exportOutput" in p["reason"]


def test_parity_noise_flags_warning(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_NOISE", "5.0")
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, parity_images=1, benchmark=False)
    rep = report(c, j)
    assert rep["parity"]["overall"]["pass"] is False
    assert "parity_low" in j["result"]["warnings"]


@pytest.mark.parametrize(
    "precision,expect",
    [("fp32", []), ("fp16", ["--fp16"]), ("best", ["--best"])],
)
def test_precision_flags(trt, precision, expect):
    mk, env = trt
    c = mk()
    # best 在无 QDQ 时会失败（需要 QDQ/校准缓存），这里给 QDQ 模型
    data = qdq_model_bytes() if precision == "best" else build_small_cnn_bytes()
    mid = upload_model(c, data)
    run_job(c, mid, precision=precision, export_layer_info=False, timing_cache=False, **FAST)
    build = argv_log(env.log)[0]
    assert build[2:-1] == [*expect, "--memPoolSize=workspace:4096MiB"]
    assert build[-1] == "--skipInference"


def test_all_tuning_flags(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    run_job(
        c,
        mid,
        precision="fp16",
        fp16_fallback=False,
        workspace_mib=1024,
        timing_cache=False,
        builder_optimization_level=5,
        precision_constraints="obey",
        layer_precisions={"conv1": "fp16", "head": "fp32"},
        layer_output_types={"head": "fp32"},
        sparsity="enable",
        export_layer_info=False,
        verbose=True,
        extra_trtexec_args=["--noTF32", "--tacticSources=-CUDNN,+CUBLAS"],
        **FAST,
    )
    build = argv_log(env.log)[0]
    assert build[2:] == [
        "--fp16",
        "--memPoolSize=workspace:1024MiB",
        "--builderOptimizationLevel=5",
        "--precisionConstraints=obey",
        "--layerPrecisions=conv1:fp16,head:fp32",
        "--layerOutputTypes=head:fp32",
        "--sparsity=enable",
        "--verbose",
        "--noTF32",
        "--tacticSources=-CUDNN,+CUBLAS",
        "--skipInference",
    ]


def test_int8_without_qdq_is_explained(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, expect="failed", precision="int8", **FAST)
    assert "onnx_qdq_ptq" in j["error"] and "tensorrt_ptq" in j["error"]
    assert argv_log(env.log) == []  # 没有调用 trtexec


def test_explicit_qdq_int8(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, qdq_model_bytes())
    j = run_job(c, mid, precision="int8", timing_cache=False, export_layer_info=False, **FAST)
    build = argv_log(env.log)[0]
    assert (
        "--int8" in build and "--fp16" in build and not any(a.startswith("--calib") for a in build)
    )
    assert build.index("--int8") + 1 == build.index("--fp16")
    rep = report(c, j)
    assert rep["input"]["has_qdq"] is True and rep["build"]["int8_mode"] == "explicit_qdq"
    # fp16_fallback=false
    run_job(
        c,
        mid,
        precision="int8",
        fp16_fallback=False,
        timing_cache=False,
        export_layer_info=False,
        **FAST,
    )
    assert "--fp16" not in argv_log(env.log)[1]
    # 显式声明但模型无 QDQ
    mid2 = upload_model(c, build_small_cnn_bytes())
    j2 = run_job(c, mid2, expect="failed", precision="int8", int8_mode="explicit_qdq", **FAST)
    assert "Q/DQ" in j2["error"]


def test_calibration_cache_reuse(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    prev = env.settings.data_dir / "jobs" / "prevjob" / "artifacts"
    prev.mkdir(parents=True)
    (prev / "calibration.cache").write_bytes(b"TRT-8601-EntropyCalibration2\n")
    j = run_job(
        c, mid, precision="int8", calibration_cache_job_id="prevjob", timing_cache=False,
        export_layer_info=False, **FAST,
    )  # fmt: skip
    build = argv_log(env.log)[0]
    assert f"--calib={prev / 'calibration.cache'}" in build
    assert (
        build.index("--int8")
        < build.index("--fp16")
        < build.index(f"--calib={prev / 'calibration.cache'}")
    )
    assert report(c, j)["build"]["int8_mode"] == "calib_cache"
    j2 = run_job(c, mid, expect="failed", precision="int8", calibration_cache_job_id="nope", **FAST)
    assert "calibration.cache" in j2["error"]


def test_dynamic_shapes(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes(dynamic=True))
    j = run_job(c, mid, expect="failed", **FAST)
    assert "动态维度" in j["error"] and "min_shape" in j["error"]
    shapes = dict(
        min_shape={"x": [1, 3, 32, 32]},
        opt_shape={"x": [1, 3, 64, 64]},
        max_shape={"x": [4, 3, 128, 128]},
    )
    run_job(c, mid, timing_cache=False, export_layer_info=False, **shapes, **FAST)
    build = argv_log(env.log)[0]
    assert "--minShapes=x:1x3x32x32" in build
    assert "--optShapes=x:1x3x64x64" in build
    assert "--maxShapes=x:4x3x128x128" in build
    # 基准/parity 对动态引擎必须带 --shapes
    run_job(
        c,
        mid,
        timing_cache=False,
        export_layer_info=False,
        benchmark=True,
        parity_images=0,
        **shapes,
    )
    bench = argv_log(env.log)[2]
    assert "--shapes=x:1x3x64x64" in bench
    # 列表简写 + 静态维度不一致
    j = run_job(
        c, mid, expect="failed", min_shape=[1, 3, 32, 32], opt_shape=[1, 4, 32, 32],
        max_shape=[1, 4, 32, 32], **FAST,
    )  # fmt: skip
    assert "静态维度" in j["error"]
    run_job(
        c, mid, min_shape=[1, 3, 32, 32], opt_shape=[1, 3, 32, 32], max_shape=[2, 3, 32, 32],
        timing_cache=False, export_layer_info=False, **FAST,
    )  # fmt: skip
    assert "--optShapes=x:1x3x32x32" in argv_log(env.log)[-1]


def test_static_model_rejects_unknown_input_in_profile(trt):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(
        c, mid, expect="failed", min_shape={"zzz": [1]}, opt_shape={"zzz": [1]},
        max_shape={"zzz": [1]}, **FAST,
    )  # fmt: skip
    assert "zzz" in j["error"]


# ------------------------------------------------------------- 失败/取消/预检
def test_trtexec_failure_translated(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_MODE", "fail")
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, expect="failed", **FAST)
    assert "trtexec 构建失败" in j["error"] and "Failed to parse onnx file" in j["error"]
    assert "不支持的 ONNX 算子" in j["error"]


def test_oom_hint(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_MODE", "oom")
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, expect="failed", **FAST)
    assert "显存" in j["error"]


def test_warnings_are_reported(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_WARN", "1")
    c = mk()
    mid = upload_model(c, qdq_model_bytes())
    j = run_job(c, mid, precision="int8", **FAST)
    assert {"qdq_missing_scale", "calibrator_ignored"} <= set(j["result"]["warnings"])
    assert "Missing scale" in artifact(c, j, "build.log").decode()


def test_cancel_kills_trtexec(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_MODE", "slow")
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    r = c.post("/api/v1/jobs", json={"type": "tensorrt_build", "model_id": mid, "options": FAST})
    jid = r.json()["id"]
    wait_status(c, jid, {"running"})
    time.sleep(0.8)
    t0 = time.time()
    assert c.post(f"/api/v1/jobs/{jid}/cancel").status_code == 200
    wait_status(c, jid, {"cancelled"}, timeout=10)
    assert time.time() - t0 < 6


def test_timeout_kills_trtexec(trt, monkeypatch):
    mk, env = trt
    monkeypatch.setenv("FAKE_TRT_MODE", "slow")
    c = mk(job_timeout_seconds=2)
    mid = upload_model(c, build_small_cnn_bytes())
    r = c.post("/api/v1/jobs", json={"type": "tensorrt_build", "model_id": mid, "options": FAST})
    j = wait_status(c, r.json()["id"], DONE, timeout=15)
    assert j["status"] == "failed" and "超时" in j["error"]


def test_preflight_missing_trtexec(trt, tmp_path):
    mk, env = trt
    c = mk(tensorrt_root=str(tmp_path / "nope"))
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, expect="failed", **FAST)
    assert "trtexec" in j["error"] and "QS_TENSORRT_ROOT" in j["error"]
    assert str(tmp_path / "nope" / "bin" / "trtexec") in j["error"]


def test_preflight_no_gpu(trt, monkeypatch, tmp_path):
    mk, env = trt
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    c = mk(skip_gpu_check=False)
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, expect="failed", **FAST)
    assert "没有可用的 GPU" in j["error"]
    assert argv_log(env.log) == []


# ------------------------------------------------------------- tensorrt_ptq（替身 worker）
STAND_IN = r"""
import json, sys
spec = json.load(open(sys.argv[1]))
open(spec["engine"], "wb").write(("FAKEENGINE:" + spec["onnx"]).encode())
if not spec["calibration_cache_in"]:
    open(spec["calibration_cache_out"], "wb").write(b"TRT-8601-EntropyCalibration2\n")
if spec["layers_out"]:
    json.dump({"Layers": [{"Name": "c", "LayerType": "Convolution",
        "Outputs": [{"Format/Datatype": "Int8: NCHW"}]}]}, open(spec["layers_out"], "w"))
json.dump({"ok": True, "tensorrt_version": "8.6.1", "spec_seen": spec,
           "cuda_binding": "stand-in"}, open(spec["result"], "w"))
"""


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    import app.backends.tensorrt_backend as mod

    p = tmp_path / "stand_in.py"
    p.write_text(STAND_IN)
    monkeypatch.setattr(mod, "worker_cmd", lambda spec: [sys.executable, str(p), str(spec)])


def test_ptq_end_to_end_with_stand_in_worker(trt, stand_in):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    cid = upload_calibration(c)
    j = run_job(
        c, mid, "tensorrt_ptq", cid=cid, calibration_algorithm="minmax", max_images=5,
        workspace_mib=512, parity_images=1,
    )  # fmt: skip
    names = {a["name"] for a in c.get(f"/api/v1/jobs/{j['id']}/artifacts").json()["artifacts"]}
    assert {
        "model.engine",
        "calibration.cache",
        "layers.json",
        "benchmark.json",
        "report.json",
    } <= names
    rep = report(c, j)
    spec = rep["build"]["worker"]["spec_seen"]
    assert spec["algorithm"] == "minmax" and spec["workspace_mib"] == 512
    assert len(spec["images"]) == 5 and spec["batch"] == 1 and spec["hw"] == [32, 32]
    assert rep["build"]["int8_mode"] == "implicit_calibration"
    assert rep["layers"]["int8_layers"] == 1
    assert rep["calibration"]["algorithm"] == "minmax"
    assert rep["parity"]["available"] is True
    # PTQ 之后的 benchmark 用 trtexec --loadEngine
    assert any(a[0].startswith("--loadEngine") for a in argv_log(env.log))


def test_ptq_requires_images_or_cache(trt, stand_in):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    j = run_job(c, mid, "tensorrt_ptq", expect="failed", **FAST)
    assert "calibration_id" in j["error"]


def test_ptq_cache_reuse_skips_images(trt, stand_in):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    prev = env.settings.data_dir / "jobs" / "prev1" / "artifacts"
    prev.mkdir(parents=True)
    (prev / "calibration.cache").write_bytes(b"x")
    j = run_job(c, mid, "tensorrt_ptq", calibration_cache_job_id="prev1", **FAST)
    spec = report(c, j)["build"]["worker"]["spec_seen"]
    assert spec["images"] == [] and spec["calibration_cache_in"].endswith("calibration.cache")


def test_ptq_batch_size_must_match_static_shape(trt, stand_in):
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    cid = upload_calibration(c)
    j = run_job(c, mid, "tensorrt_ptq", cid=cid, expect="failed", batch_size=4, **FAST)
    assert "batch_size" in j["error"]


def test_ptq_worker_failure_surface(trt, monkeypatch):
    import app.backends.tensorrt_backend as mod

    monkeypatch.setattr(
        mod, "worker_cmd", lambda spec: [sys.executable, "-c", "import sys; sys.exit(3)"]
    )
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    cid = upload_calibration(c)
    j = run_job(c, mid, "tensorrt_ptq", cid=cid, expect="failed", **FAST)
    assert "校准构建失败" in j["error"]


def test_ptq_cancel_kills_worker(trt, monkeypatch):
    import app.backends.tensorrt_backend as mod

    monkeypatch.setattr(
        mod, "worker_cmd", lambda spec: [sys.executable, "-c", "import time; time.sleep(120)"]
    )
    mk, env = trt
    c = mk()
    mid = upload_model(c, build_small_cnn_bytes())
    cid = upload_calibration(c)
    r = c.post(
        "/api/v1/jobs",
        json={"type": "tensorrt_ptq", "model_id": mid, "calibration_id": cid, "options": FAST},
    )
    jid = r.json()["id"]
    wait_status(c, jid, {"running"})
    time.sleep(0.8)
    t0 = time.time()
    c.post(f"/api/v1/jobs/{jid}/cancel")
    wait_status(c, jid, {"cancelled"}, timeout=10)
    assert time.time() - t0 < 6


def test_registered_with_gpu_semaphore(make_settings):
    from app.backends.registry import build_default_registry

    reg = build_default_registry(make_settings())
    b = reg.for_type("tensorrt_build")
    assert b is not None and b.requires_gpu is True
    assert reg.for_type("tensorrt_ptq") is b
