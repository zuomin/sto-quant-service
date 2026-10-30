# ruff: noqa: E501
"""trtexec 输出解析测试。

!!! 样例文本由记忆写成，不是真实 TensorRT 8.6.1.6 的捕获输出 !!!
首次真机运行后请把真实输出放进 tests/fixtures/ 并补充断言。
"""

import json

from app import trt_parse as tp

BUILD_OK = """\
&&&& RUNNING TensorRT.trtexec [TensorRT v8601] # trtexec --onnx=m.onnx --int8 --fp16
[10/31/2026-12:00:00] [I] === Model Options ===
[10/31/2026-12:00:00] [I] TensorRT version: 8.6.1
[10/31/2026-12:00:01] [I] Selected Device: NVIDIA GeForce RTX 3090
[10/31/2026-12:00:02] [W] [TRT] Calibrator won't be used in explicit precision mode. Use quantization aware training to generate network with Quantize/Dequantize nodes.
[10/31/2026-12:00:02] [W] [TRT] Missing scale and zero-point for tensor /conv1/Conv_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[10/31/2026-12:00:30] [I] Engine built in 28.5 sec.
&&&& PASSED TensorRT.trtexec [TensorRT v8601] # trtexec --onnx=m.onnx
"""

BENCH = """\
[10/31/2026-12:01:00] [I] Engine deserialized in 0.123 sec.
[10/31/2026-12:01:03] [I] Total Host Walltime: 3.00253 s
[10/31/2026-12:01:03] [I] Total GPU Compute Time: 2.98 s
[10/31/2026-12:01:03] [I] Throughput: 760.5 qps
[10/31/2026-12:01:03] [I] Latency: min = 1.2 ms, max = 1.9 ms, mean = 1.3 ms, median = 1.3 ms, percentile(90%) = 1.4 ms, percentile(95%) = 1.5 ms, percentile(99%) = 1.7 ms
[10/31/2026-12:01:03] [I] Enqueue Time: min = 0.5 ms, max = 0.9 ms, mean = 0.6 ms, median = 0.6 ms, percentile(90%) = 0.7 ms, percentile(95%) = 0.7 ms, percentile(99%) = 0.8 ms
[10/31/2026-12:01:03] [I] H2D Latency: min = 0.1 ms, max = 0.2 ms, mean = 0.1 ms, median = 0.1 ms, percentile(90%) = 0.1 ms, percentile(95%) = 0.2 ms, percentile(99%) = 0.2 ms
[10/31/2026-12:01:03] [I] GPU Compute Time: min = 1.0 ms, max = 1.7 ms, mean = 1.1 ms, median = 1.1 ms, percentile(90%) = 1.2 ms, percentile(95%) = 1.3 ms, percentile(99%) = 1.5 ms
[10/31/2026-12:01:03] [I] D2H Latency: min = 0.05 ms, max = 0.1 ms, mean = 0.06 ms, median = 0.06 ms, percentile(90%) = 0.07 ms, percentile(95%) = 0.08 ms, percentile(99%) = 0.09 ms
&&&& PASSED TensorRT.trtexec [TensorRT v8601] # trtexec --loadEngine=m.engine
"""

FAILED = """\
&&&& RUNNING TensorRT.trtexec [TensorRT v8601] # trtexec --onnx=bad.onnx
[10/31/2026-12:00:00] [E] [TRT] ModelImporter.cpp:773: No importer registered for op: GridSample
[10/31/2026-12:00:00] [E] Failed to parse onnx file
[10/31/2026-12:00:00] [E] Parsing model failed
[10/31/2026-12:00:00] [E] Failed to create engine from model or file.
[10/31/2026-12:00:00] [E] Engine set up failed
&&&& FAILED TensorRT.trtexec [TensorRT v8601] # trtexec --onnx=bad.onnx
"""


def test_version_variants():
    assert tp.parse_version(BUILD_OK) == "8.6.1"
    assert tp.parse_version("&&&& RUNNING TensorRT.trtexec [TensorRT v8601] # x") == "8.6.1"
    assert tp.parse_version("[TensorRT v100500]") == "10.5.0"
    assert tp.parse_version("nothing") is None


def test_build_output():
    p = tp.parse_trtexec_output(BUILD_OK)
    assert p["passed"] is True and p["version"] == "8.6.1"
    assert p["engine_build_seconds"] == 28.5
    assert p["device"] == "NVIDIA GeForce RTX 3090"
    assert len(p["warnings"]) == 2 and p["errors"] == []


def test_benchmark_output():
    p = tp.parse_trtexec_output(BENCH)
    assert p["throughput_qps"] == 760.5
    assert p["latency"] == {
        "min_ms": 1.2, "max_ms": 1.9, "mean_ms": 1.3, "median_ms": 1.3,
        "p90_ms": 1.4, "p95_ms": 1.5, "p99_ms": 1.7,
    }  # fmt: skip
    assert p["gpu_compute"]["median_ms"] == 1.1
    assert p["enqueue"]["mean_ms"] == 0.6
    assert p["h2d"]["max_ms"] == 0.2 and p["d2h"]["p99_ms"] == 0.09
    assert p["host_walltime_s"] == 3.00253 and p["total_gpu_compute_s"] == 2.98
    assert p["engine_deserialize_seconds"] == 0.123 and p["passed"] is True


def test_failure():
    p = tp.parse_trtexec_output(FAILED)
    assert p["passed"] is False and len(p["errors"]) == 5
    msg = tp.failure_message(FAILED, p)
    assert "Engine set up failed" in msg
    hints = tp.translate_hints(FAILED)
    assert [h["code"] for h in hints] == ["unsupported_op"]
    assert "GridSample" in hints[0]["match"] and "不支持" in hints[0]["message"]


def test_hints_translation():
    hs = {h["code"]: h for h in tp.translate_hints(BUILD_OK)}
    assert (
        hs["qdq_missing_scale"]["severity"] == "warn"
        and "Q/DQ" in hs["qdq_missing_scale"]["message"]
    )
    assert hs["calibrator_ignored"]["severity"] == "info"
    dyn = tp.translate_hints(
        "[W] [TRT] Detected 2 dynamic shapes in the network. Use --minShapes, --optShapes, --maxShapes"
    )
    assert dyn[0]["code"] == "dynamic_shape_no_profile" and "min_shape" in dyn[0]["message"]
    oom = tp.translate_hints(
        "[E] [TRT] 2: [virtualMemoryBuffer.cpp::resizePhysical] Cuda Runtime (out of memory)"
    )
    assert oom[0]["code"] == "out_of_memory" and "显存" in oom[0]["message"]
    # 同 code 去重
    assert len(tp.translate_hints(FAILED + FAILED)) == 1


def test_parser_never_raises_on_garbage():
    for text in ["", "\x00\xff garbage", "Latency: min = x ms", "[E]", None, "&&&& PASSED"]:
        p = tp.parse_trtexec_output(text)  # type: ignore[arg-type]
        assert isinstance(p, dict)
        assert isinstance(tp.translate_hints(text), list)  # type: ignore[arg-type]
        assert isinstance(tp.failure_message(text), str)  # type: ignore[arg-type]
    assert tp.parse_trtexec_output("&&&& PASSED")["passed"] is True
    assert tp.failure_message("") == "trtexec 无输出"


LAYERS = {
    "Layers": [
        {
            "Name": "a",
            "LayerType": "Convolution",
            "Outputs": [
                {"Format/Datatype": "Int8: Four wide channel vectorized row major Int8 format"}
            ],
        },
        {
            "Name": "b",
            "LayerType": "Convolution",
            "Outputs": [{"Format/Datatype": "Half: Row major linear FP16 format"}],
        },
        {
            "Name": "c",
            "LayerType": "Reformat",
            "Outputs": [{"Format/Datatype": "Row major linear FP32"}],
        },
        {"Name": "d", "LayerType": "Reformat", "Outputs": []},
    ],
    "Bindings": ["x", "y"],
}


def test_layer_summary():
    s = tp.summarize_layer_info(LAYERS)
    assert s["layers"] == 4 and s["int8_layers"] == 1
    assert s["by_precision"] == {"fp16": 1, "fp32": 1, "int8": 1, "unknown": 1}
    assert s["by_type"] == {"Convolution": 2, "Reformat": 2} and s["detailed"] is True
    # 默认 verbosity：层只是名字
    s2 = tp.summarize_layer_info({"Layers": ["a", "b"]})
    assert s2["layers"] == 2 and s2["detailed"] is False
    assert tp.summarize_layer_info("???")["layers"] == 0
    assert tp.summarize_layer_info(None)["layers"] == 0


def test_export_output_formats():
    good = json.dumps([{"name": "y", "dimensions": [1, 2, 2], "values": [1, 2, 3, 4]}])
    out = tp.parse_export_output(good)
    assert out["y"].shape == (1, 2, 2) and out["y"].dtype.name == "float32"
    assert tp.parse_export_output(json.dumps({"outputs": json.loads(good)}))["y"].size == 4
    assert tp.parse_export_output(json.dumps({"y": {"dimensions": [4], "values": [1, 2, 3, 4]}}))[
        "y"
    ].shape == (4,)
    assert tp.parse_export_output(json.dumps({"y": [1, 2]}))["y"].shape == (2,)
    import pytest

    for bad in ["not json", "{}", "[1,2]", json.dumps([{"name": "y", "values": ["a"]}])]:
        with pytest.raises(tp.OutputFormatError):
            tp.parse_export_output(bad)
