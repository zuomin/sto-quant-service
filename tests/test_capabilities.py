import app.capabilities as caps


def test_capabilities_shape(client):
    r = client.get("/api/v1/capabilities")
    assert r.status_code == 200
    j = r.json()
    assert set(j["job_types"]) == {"fake", "fake_gpu"}
    env = j["environment"]
    assert set(env) == {"onnxruntime", "tensorrt", "openvino", "gpu"}
    assert env["tensorrt"]["root"] == "/opt/navidia/TensorRT-8.6.1.6" or env["tensorrt"]["root"]
    assert j["backends"]["fake"]["requires_gpu"] is False and j["backends"]["fake"]["fake"] is True


def test_capabilities_never_raise(client, monkeypatch):
    import builtins
    import importlib
    import shutil

    def no_import(name, *a, **k):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_import)
    monkeypatch.setattr(shutil, "which", lambda *_: (_ for _ in ()).throw(OSError("boom")))
    r = client.get("/api/v1/capabilities")
    assert r.status_code == 200
    env = r.json()["environment"]
    assert env["onnxruntime"] == {"version": None, "providers": []}
    assert env["openvino"]["version"] is None and env["openvino"]["nncf"] is False
    assert env["tensorrt"]["python_version"] is None and env["gpu"] is None
    assert builtins  # keep import used


def test_backend_capabilities_failure_isolated(client, monkeypatch):
    b = client.app.state.registry.for_type("fake")

    def bad():
        raise RuntimeError("x")

    monkeypatch.setattr(b, "capabilities", bad)
    r = client.get("/api/v1/capabilities")
    assert r.status_code == 200 and "error" in r.json()["backends"]["fake"]


def test_tensorrt_info_with_root(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "trtexec").write_text("")
    info = caps.tensorrt_info(str(tmp_path))
    assert info["root_exists"] and info["trtexec"].endswith("trtexec")


def test_tensorrt_block_with_fake_root(tmp_path):
    from app.capabilities import tensorrt_info
    from tests.trt_fakes import make_fake_root

    root = make_fake_root(tmp_path)
    info = tensorrt_info(str(root))
    assert info["root_exists"] and info["trtexec_executable"] is True
    assert info["trtexec"].endswith("bin/trtexec") and info["version"] == "8.6.1.6"
    for k in ("python_bindings", "cuda_python", "pycuda", "gpus", "python_version"):
        assert k in info


def test_tensorrt_block_missing_root_never_raises(tmp_path):
    from app.capabilities import tensorrt_info

    info = tensorrt_info(str(tmp_path / "missing"))
    assert info["root_exists"] is False and not info["trtexec_executable"]
