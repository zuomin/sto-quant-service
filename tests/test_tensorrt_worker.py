"""tensorrt_worker：用注入 sys.modules 的假 `tensorrt` / 假 CUDA 模块跑完整个构建流程。

只验证“流程与 API 调用顺序/参数”，不证明真实 TensorRT 的行为。
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.backends import tensorrt_worker as w

CALLS: list = []


def make_fake_trt():
    trt = types.ModuleType("tensorrt")
    trt.__version__ = "8.6.1"
    CALLS.clear()

    class Logger:
        INFO, VERBOSE = 1, 2

        def __init__(self, level):
            CALLS.append(("logger", level))

    class Calib:
        def __init__(self):
            pass

    for n in (
        "IInt8EntropyCalibrator2", "IInt8MinMaxCalibrator",
        "IInt8EntropyCalibrator", "IInt8LegacyCalibrator",
    ):  # fmt: skip
        setattr(trt, n, type(n, (Calib,), {}))

    class NDCF:
        EXPLICIT_BATCH = 0

    class Tensor:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    class Profile:
        def __init__(self):
            self.shapes = {}

        def set_shape(self, n, lo, op, hi):
            self.shapes[n] = (lo, op, hi)
            CALLS.append(("set_shape", n, lo, op, hi))

    class TimingCache:
        def serialize(self):
            return b"TIMING"

    class Config:
        def __init__(self):
            self.flags, self.profiles, self.cache = [], [], None
            self.int8_calibrator = None
            self.builder_optimization_level = None
            self.profiling_verbosity = None

        def set_memory_pool_limit(self, kind, size):
            CALLS.append(("pool", kind, size))

        def set_flag(self, f):
            self.flags.append(f)

        def add_optimization_profile(self, p):
            self.profiles.append(p)

        def set_calibration_profile(self, p):
            CALLS.append(("calib_profile",))

        def create_timing_cache(self, data):
            CALLS.append(("tc_create", data))
            return TimingCache()

        def set_timing_cache(self, c, ignore):
            self.cache = c

        def get_timing_cache(self):
            return self.cache

    class Network:
        num_inputs = 1

        def get_input(self, i):
            return Tensor("x", (-1, 3, -1, -1) if STATE["dynamic"] else (1, 3, 8, 8))

    class Parser:
        num_errors = 1

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            CALLS.append(("parse", path))
            return STATE["parse_ok"]

        def get_error(self, i):
            return "boom"

    class Builder:
        def __init__(self, logger):
            self.net = Network()

        def create_network(self, flags):
            CALLS.append(("network", flags))
            return self.net

        def create_builder_config(self):
            self.cfg = Config()
            return self.cfg

        def create_optimization_profile(self):
            return Profile()

        def build_serialized_network(self, network, config):
            cal = config.int8_calibrator
            names = ["x"]
            CALLS.append(("build", sorted(map(str, config.flags))))
            if cal.get_batch_size and STATE["drive"]:
                CALLS.append(("batch_size", cal.get_batch_size()))
                cache = cal.read_calibration_cache()
                if cache is None:
                    while True:
                        ptrs = cal.get_batch(names)
                        if ptrs is None:
                            break
                    cal.write_calibration_cache(b"CACHE-BYTES")
            STATE["calib"] = cal
            return b"ENGINE-BYTES"

    class Inspector:
        def get_engine_information(self, fmt):
            return json.dumps({"Layers": [{"Name": "c", "LayerType": "Convolution"}]})

    class Engine:
        def create_engine_inspector(self):
            return Inspector()

    class Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, blob):
            return Engine()

    class Enum:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name

        def __int__(self):
            return 0

    trt.Logger, trt.Builder, trt.OnnxParser, trt.Runtime = Logger, Builder, Parser, Runtime
    trt.NetworkDefinitionCreationFlag = NDCF
    trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE="WORKSPACE")
    trt.BuilderFlag = types.SimpleNamespace(INT8="INT8", FP16="FP16")
    trt.ProfilingVerbosity = types.SimpleNamespace(DETAILED="DETAILED")
    trt.LayerInformationFormat = types.SimpleNamespace(JSON="JSON")
    return trt


STATE: dict = {}


class FakeCuda:
    name = "fake-cuda"

    def __init__(self):
        self.allocs, self.copies, self.freed = [], [], []

    def alloc(self, n):
        self.allocs.append(n)
        return 1000 + len(self.allocs)

    def htod(self, ptr, arr):
        self.copies.append((ptr, arr.shape, arr.dtype.name))

    def free(self, ptr):
        self.freed.append(ptr)


@pytest.fixture(autouse=True)
def _state():
    STATE.clear()
    STATE.update(dynamic=False, parse_ok=True, drive=True)


def make_spec(tmp_path, n_images=5, **kw):
    imgs = []
    for i in range(n_images):
        p = tmp_path / f"i{i}.png"
        Image.new("RGB", (16, 12), (i * 20, 50, 90)).save(p)
        imgs.append(str(p))
    spec = {
        "onnx": str(tmp_path / "m.onnx"),
        "engine": str(tmp_path / "model.engine"),
        "result": str(tmp_path / "res.json"),
        "calibration_cache_out": str(tmp_path / "calibration.cache"),
        "calibration_cache_in": None,
        "algorithm": "entropy2",
        "workspace_mib": 256,
        "fp16_fallback": True,
        "profile": {},
        "dynamic": [],
        "images": imgs,
        "image_input": "x",
        "hw": [8, 8],
        "batch": 2,
        "extras": {},
        "preprocess": {
            "resize": "letterbox",
            "color": "rgb",
            "scale": 1 / 255,
            "mean": [0, 0, 0],
            "std": [1, 1, 1],
            "pad_value": 114,
            "dtype": "float32",
        },  # fmt: skip
        "builder_optimization_level": 3,
        "timing_cache": str(tmp_path / "tc.cache"),
        "layers_out": str(tmp_path / "layers.json"),
        "verbose": False,
    }
    spec.update(kw)
    return spec


def test_static_flow_batches_cache_and_engine(tmp_path):
    trt, cuda = make_fake_trt(), FakeCuda()
    out = w.build_engine(make_spec(tmp_path), trt, cuda)
    assert out["batches_fed"] == 2  # 5 张 / batch 2，丢弃不足一批的尾巴
    assert out["batch_shapes"] == [[2, 3, 8, 8], [2, 3, 8, 8]]
    assert out["calibrator"] == "IInt8EntropyCalibrator2" and out["cache_written"] is True
    assert (tmp_path / "calibration.cache").read_bytes() == b"CACHE-BYTES"
    assert (tmp_path / "model.engine").read_bytes() == b"ENGINE-BYTES"
    assert ("pool", "WORKSPACE", 256 << 20) in CALLS
    assert ("build", ["FP16", "INT8"]) in CALLS and ("batch_size", 2) in CALLS
    assert cuda.copies and cuda.copies[0] == (1001, (2, 3, 8, 8), "float32")
    assert cuda.freed == [1001]  # release() 释放显存
    assert out["timing_cache"] == {"used": True, "loaded": False, "saved": True}
    assert (tmp_path / "tc.cache").read_bytes() == b"TIMING"
    assert json.loads((tmp_path / "layers.json").read_text())["Layers"][0]["Name"] == "c"
    assert out["layers_json"] is True
    cfg_level = [c for c in CALLS if c[0] == "parse"]
    assert cfg_level and not any(c[0] == "set_shape" for c in CALLS)


@pytest.mark.parametrize(
    "algo,cls",
    [
        ("entropy2", "IInt8EntropyCalibrator2"),
        ("minmax", "IInt8MinMaxCalibrator"),
        ("entropy", "IInt8EntropyCalibrator"),
        ("legacy", "IInt8LegacyCalibrator"),
    ],
)
def test_algorithm_selection(tmp_path, algo, cls):
    trt = make_fake_trt()
    out = w.build_engine(make_spec(tmp_path, algorithm=algo), trt, FakeCuda())
    assert out["calibrator"] == cls
    cal = STATE["calib"]
    assert isinstance(cal, getattr(trt, cls))
    if algo == "legacy":
        assert cal.get_quantile() == 0.9999 and cal.get_regression_cutoff() == 1.0
        assert cal.read_histogram_cache(0) is None


def test_dynamic_profile(tmp_path):
    STATE["dynamic"] = True
    trt = make_fake_trt()
    prof = {
        "x": {"min_shape": [1, 3, 8, 8], "opt_shape": [2, 3, 8, 8], "max_shape": [4, 3, 16, 16]}
    }
    out = w.build_engine(make_spec(tmp_path, profile=prof, dynamic=["x"]), trt, FakeCuda())
    assert ("set_shape", "x", (1, 3, 8, 8), (2, 3, 8, 8), (4, 3, 16, 16)) in CALLS
    assert ("calib_profile",) in CALLS and out["batches_fed"] == 2


def test_cache_reuse_reads_no_images(tmp_path):
    (tmp_path / "old.cache").write_bytes(b"OLD")
    spec = make_spec(tmp_path, calibration_cache_in=str(tmp_path / "old.cache"), images=[])
    out = w.build_engine(spec, make_fake_trt(), FakeCuda())
    assert out["cache_read"] is True and out["batches_fed"] == 0
    assert out["cache_written"] is False  # 命中缓存后不会再写
    assert not (tmp_path / "calibration.cache").exists()


def test_existing_timing_cache_loaded(tmp_path):
    (tmp_path / "tc.cache").write_bytes(b"PREV")
    out = w.build_engine(make_spec(tmp_path), make_fake_trt(), FakeCuda())
    assert out["timing_cache"]["loaded"] is True
    assert ("tc_create", b"PREV") in CALLS


def test_parse_failure_message(tmp_path):
    STATE["parse_ok"] = False
    with pytest.raises(RuntimeError, match="ONNX 解析失败.*boom"):
        w.build_engine(make_spec(tmp_path), make_fake_trt(), FakeCuda())


def test_main_writes_result_and_missing_trt(tmp_path, monkeypatch):
    spec = make_spec(tmp_path)
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # import 失败
    assert w.main([str(sp)]) == 2
    res = json.loads(Path(spec["result"]).read_text())
    assert res["ok"] is False and "tensorrt" in res["error"]


def test_main_success_with_fake_modules(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorrt", make_fake_trt())
    rt = types.SimpleNamespace(
        cudaError_t=types.SimpleNamespace(cudaSuccess=0),
        cudaMemcpyKind=types.SimpleNamespace(cudaMemcpyHostToDevice=1),
        cudaMalloc=lambda n: (0, 4096),
        cudaMemcpy=lambda *a: (0,),
        cudaFree=lambda p: (0,),
    )
    monkeypatch.setitem(sys.modules, "cuda.cudart", rt)
    spec = make_spec(tmp_path)
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    assert w.main([str(sp)]) == 0
    res = json.loads(Path(spec["result"]).read_text())
    assert res["ok"] and res["cuda_binding"] == "cuda-python" and res["tensorrt_version"] == "8.6.1"


def _block_cuda(monkeypatch):
    for m in ("cuda.cudart", "cuda.bindings.runtime", "cuda", "cuda.bindings", "pycuda",
              "pycuda.autoinit", "pycuda.driver"):  # fmt: skip
        monkeypatch.setitem(sys.modules, m, None)


def test_missing_cuda_binding_message(tmp_path, monkeypatch):
    _block_cuda(monkeypatch)
    with pytest.raises(w.CudaBindingMissing) as ei:
        w.load_cuda()
    msg = str(ei.value)
    assert "cuda-python" in msg and "pycuda" in msg
    monkeypatch.setitem(sys.modules, "tensorrt", make_fake_trt())
    with pytest.raises(w.CudaBindingMissing):
        w.run_spec(make_spec(tmp_path))
    # 仅复用缓存时不强制要求 CUDA 绑定
    (tmp_path / "old.cache").write_bytes(b"OLD")
    out = w.run_spec(
        make_spec(tmp_path, calibration_cache_in=str(tmp_path / "old.cache"), images=[])
    )
    assert out["cuda_binding"].startswith("none")


def test_new_cuda_python_path_and_pycuda(monkeypatch):
    _block_cuda(monkeypatch)
    rt = types.SimpleNamespace(
        cudaError_t=types.SimpleNamespace(cudaSuccess=0),
        cudaMemcpyKind=types.SimpleNamespace(cudaMemcpyHostToDevice=1),
        cudaMalloc=lambda n: (0, 77),
        cudaMemcpy=lambda *a: (0,),
        cudaFree=lambda p: (0,),
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", rt)
    mem = w.load_cuda()
    assert mem.name == "cuda-python" and mem.alloc(8) == 77
    mem.htod(77, np.zeros(2, np.float32))
    bad = types.SimpleNamespace(
        cudaError_t=types.SimpleNamespace(cudaSuccess=0), cudaMalloc=lambda n: (2, 0)
    )
    with pytest.raises(RuntimeError, match="cudaMalloc"):
        w.CudaPythonMem(bad).alloc(8)
    # pycuda
    _block_cuda(monkeypatch)
    allocs = {}

    class Dev:
        def __init__(self, n):
            self.n, self.freed = n, False

        def __int__(self):
            return 555

        def free(self):
            self.freed = True

    drv = types.SimpleNamespace(
        mem_alloc=lambda n: allocs.setdefault("a", Dev(n)),
        memcpy_htod=lambda d, a: allocs.setdefault("copied", a.shape),
    )
    monkeypatch.setitem(sys.modules, "pycuda.autoinit", types.ModuleType("pycuda.autoinit"))
    monkeypatch.setitem(sys.modules, "pycuda.driver", drv)
    pm = w.load_cuda()
    assert pm.name == "pycuda" and pm.alloc(16) == 555
    pm.htod(555, np.zeros((2, 2), np.float32))
    pm.free(555)
    assert allocs["copied"] == (2, 2) and allocs["a"].freed
