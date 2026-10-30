# ruff: noqa: E501
"""测试用假 trtexec / 假 nvidia-smi。输出格式是按对 TensorRT 8.6 的记忆写的，未经真机验证。"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

FAKE_TRTEXEC = r"""#!__PY__
import json, os, sys, time

argv = sys.argv[1:]
log = os.environ.get("FAKE_TRT_ARGV_LOG")
if log:
    with open(log, "a") as f:
        f.write(json.dumps(argv) + "\n")
mode = os.environ.get("FAKE_TRT_MODE", "ok")
opts = {}
for a in argv:
    k, _, v = a.partition("=")
    opts[k] = v
VER = "[I] TensorRT version: 8.6.1"
print("&&&& RUNNING TensorRT.trtexec [TensorRT v8601] # trtexec " + " ".join(argv), flush=True)
print(VER, flush=True)
if os.environ.get("FAKE_TRT_WARN"):
    print("[W] [TRT] Missing scale and zero-point for tensor conv1_out, expect fall back", flush=True)
    print("[W] [TRT] Calibrator won't be used in explicit precision mode. Use quantization aware training.", flush=True)
if mode == "fail":
    print("[E] [TRT] ModelImporter.cpp:773: No importer registered for op: Foo", flush=True)
    print("[E] Failed to parse onnx file", flush=True)
    print("&&&& FAILED TensorRT.trtexec [TensorRT v8601]", flush=True)
    sys.exit(1)
if mode == "oom":
    print("[E] [TRT] 2: [virtualMemoryBuffer.cpp::resizePhysical] Cuda Runtime (out of memory)", flush=True)
    print("&&&& FAILED TensorRT.trtexec [TensorRT v8601]", flush=True)
    sys.exit(1)
if mode == "slow":
    time.sleep(120)

LAYERS = {"Layers": [
    {"Name": "conv1", "LayerType": "Convolution", "Inputs": [], "Outputs": [{"Name": "c", "Format/Datatype": "Int8: NCHW"}]},
    {"Name": "relu1", "LayerType": "Activation", "Outputs": [{"Name": "r", "Format/Datatype": "Int8: NCHW"}]},
    {"Name": "head", "LayerType": "Convolution", "Outputs": [{"Name": "y", "Format/Datatype": "Half: NCHW"}]},
    {"Name": "post", "LayerType": "Reformat", "Outputs": [{"Name": "z", "Format/Datatype": "Float: NCHW"}]},
], "Bindings": ["x", "y"]}

if "--onnx" in opts:
    onnx_path = opts["--onnx"]
    eng = opts["--saveEngine"]
    time.sleep(float(os.environ.get("FAKE_TRT_BUILD_SLEEP", "0")))
    with open(eng, "wb") as f:
        f.write(("FAKEENGINE:" + onnx_path).encode())
    if "--exportLayerInfo" in opts:
        with open(opts["--exportLayerInfo"], "w") as f:
            json.dump(LAYERS, f)
    if "--timingCacheFile" in opts:
        with open(opts["--timingCacheFile"], "wb") as f:
            f.write(b"TC")
    print("[I] Engine built in 2.5 sec.", flush=True)
    print("&&&& PASSED TensorRT.trtexec [TensorRT v8601]", flush=True)
    sys.exit(0)

if "--loadEngine" in opts:
    eng = open(opts["--loadEngine"], "rb").read().decode()
    onnx_path = eng.split("FAKEENGINE:", 1)[1]
    if "--exportOutput" in opts:
        import numpy as np, onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        shapes = {}
        for item in opts.get("--shapes", "").split(","):
            if item:
                n, _, d = item.partition(":")
                shapes[n] = [int(x) for x in d.split("x")]
        feed = {}
        for item in opts["--loadInputs"].split(","):
            n, _, p = item.partition(":")
            inp = [i for i in sess.get_inputs() if i.name == n][0]
            dt = {"tensor(float)": np.float32, "tensor(int64)": np.int32}.get(inp.type, np.float32)
            shp = shapes.get(n) or inp.shape
            feed[n] = np.fromfile(p, dtype=dt).reshape(shp)
        for i in sess.get_inputs():
            if i.name not in feed:
                feed[i.name] = np.zeros(i.shape, np.float32)
        outs = sess.run(None, feed)
        noise = float(os.environ.get("FAKE_TRT_NOISE", "0"))
        fmt = os.environ.get("FAKE_TRT_EXPORT_FORMAT", "list")
        res = []
        for o, meta in zip(outs, sess.get_outputs()):
            if noise:
                o = o + noise * np.random.default_rng(1).standard_normal(o.shape).astype(o.dtype)
            res.append({"name": meta.name, "dimensions": list(o.shape), "values": o.ravel().tolist()})
        with open(opts["--exportOutput"], "w") as f:
            json.dump(res if fmt == "list" else {"weird": "format"}, f)
        print("[I] Inference done", flush=True)
    else:
        print("[I] Engine deserialized in 0.05 sec.", flush=True)
        print("[I] Total Host Walltime: 3.0 s", flush=True)
        print("[I] Throughput: 760.5 qps", flush=True)
        print("[I] Latency: min = 1.2 ms, max = 1.9 ms, mean = 1.3 ms, median = 1.3 ms, percentile(90%) = 1.4 ms, percentile(95%) = 1.5 ms, percentile(99%) = 1.7 ms", flush=True)
        print("[I] GPU Compute Time: min = 1.1 ms, max = 1.8 ms, mean = 1.2 ms, median = 1.2 ms, percentile(90%) = 1.3 ms, percentile(95%) = 1.4 ms, percentile(99%) = 1.6 ms", flush=True)
    print("&&&& PASSED TensorRT.trtexec [TensorRT v8601]", flush=True)
    sys.exit(0)
print("[E] nothing to do", flush=True)
sys.exit(2)
"""


def make_fake_root(tmp: Path, version: str = "8.6.1.6") -> Path:
    root = tmp / f"TensorRT-{version}"
    (root / "bin").mkdir(parents=True)
    (root / "lib").mkdir()
    (root / "lib" / f"libnvinfer.so.{version.rsplit('.', 1)[0]}").write_bytes(b"")
    exe = root / "bin" / "trtexec"
    exe.write_text(FAKE_TRTEXEC.replace("__PY__", sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return root


def make_fake_smi(tmp: Path, name: str = "NVIDIA GeForce RTX 3090") -> Path:
    d = tmp / "smi_bin"
    d.mkdir(exist_ok=True)
    exe = d / "nvidia-smi"
    exe.write_text(
        f"""#!/bin/sh
if [ "$1" = "" ]; then echo "| NVIDIA-SMI 550.54 Driver Version: 550.54 CUDA Version: 12.4 |"; exit 0; fi
echo "{name}, 8.6, 550.54.14, 24576 MiB"
"""
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return d


def argv_log(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x]
