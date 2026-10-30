# ruff: noqa: E501
"""trtexec 输出解析（纯函数、永不抛异常）。

!!! 重要 !!!  本模块的样例文本（tests/test_trt_parse.py 与 tests/fixtures）全部是按对 TensorRT 8.6
trtexec 输出格式的**记忆**写出来的，**没有**在真实的 8.6.1.6 上跑过。真实输出的措辞、字段、顺序都可能
不同。首次在真 GPU 上运行后，请把真实的 `build.log` / 基准输出贴进 tests/fixtures/ 替换或补充样例，
并跑 `pytest tests/test_trt_parse.py` 确认解析仍然成立。

设计原则：每个函数遇到不认识的格式都返回“已找到的部分”，调用方据此降级（如 parity.available=false），
而不是让整个任务失败。
"""

from __future__ import annotations

import json
import re
from typing import Any

_NUM = r"([0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?)"

_VERSION_RES = (
    re.compile(r"TensorRT version:\s*([0-9]+\.[0-9]+(?:\.[0-9]+)*)", re.I),
    re.compile(r"TensorRT\.trtexec\s*\[TensorRT v(\d{4,6})\]", re.I),
    re.compile(r"\[TensorRT v(\d{4,6})\]"),
)
_STAT_KEYS = {
    "min": "min_ms",
    "max": "max_ms",
    "mean": "mean_ms",
    "median": "median_ms",
}
_STAT_LINES = {
    "Latency": "latency",
    "GPU Compute Time": "gpu_compute",
    "Enqueue Time": "enqueue",
    "H2D Latency": "h2d",
    "D2H Latency": "d2h",
}

# (正则, code, 严重度, 中文提示)。按出现先后返回，同 code 去重。
_HINTS: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (
        re.compile(r"Missing scale and zero-point for tensor", re.I),
        "qdq_missing_scale",
        "warn",
        "部分张量缺少 scale/zero-point：说明 Q/DQ 节点不完整，这些张量会回退到更高精度或被"
        "TensorRT 自行推断。请检查量化模型是否在所有需要 INT8 的张量边上都有 Q/DQ 对",
    ),
    (
        re.compile(r"Calibrator won't be used in explicit precision mode", re.I),
        "calibrator_ignored",
        "info",
        "模型含 Q/DQ（显式量化），校准器/校准缓存被忽略：INT8 尺度来自 ONNX 里的 Q/DQ，"
        "这是预期行为",
    ),
    (
        re.compile(
            r"(Detected \d+ dynamic shapes?|dynamic shapes?.*(?:--minShapes|optimization profile))",
            re.I,
        ),
        "dynamic_shape_no_profile",
        "error",
        "模型有动态输入但没有给出 min/opt/max 形状：请设置 options.min_shape / opt_shape / "
        "max_shape（{输入名: [维度]}）",
    ),
    (
        re.compile(r"Network has dynamic or shape inputs, but no optimization profile", re.I),
        "dynamic_shape_no_profile",
        "error",
        "模型有动态输入但没有给出 min/opt/max 形状：请设置 options.min_shape / opt_shape / "
        "max_shape（{输入名: [维度]}）",
    ),
    (
        re.compile(
            r"(No importer registered for op|Plugin not found|getPluginCreator could not find plugin|"
            r"Assertion failed:.*(?:plugin|importer)|UNSUPPORTED_NODE)",
            re.I,
        ),
        "unsupported_op",
        "error",
        "模型含 TensorRT 不支持的 ONNX 算子或缺少自定义插件：请改写/替换该算子、升级 TensorRT，"
        "或提供插件库（本服务暂不支持加载自定义插件）",
    ),
    (
        re.compile(
            r"(out of memory|Cuda Runtime \(out of memory\)|cudaErrorMemoryAllocation|"
            r"Requested amount of GPU memory .* could not be allocated|"
            r"insufficient workspace|Skipping tactic .* due to insufficient memory)",
            re.I,
        ),
        "out_of_memory",
        "error",
        "GPU 显存/工作区不足：降低 workspace_mib 之外的占用（减小 batch/最大形状、关掉其它占用 GPU 的"
        "进程），或在显存允许时适当加大 workspace_mib",
    ),
    (
        re.compile(
            r"(Your ONNX model has been generated with INT64 weights|casting down to INT32)", re.I
        ),
        "int64_cast",
        "info",
        "ONNX 中的 INT64 权重被降为 INT32（TensorRT 8.6 的常规行为），一般无需处理；"
        "若值超出 INT32 范围才会有问题",
    ),
    (
        re.compile(
            r"(Subnormal FP16 values detected|values were clipped|Weights .* (?:is|are) outside of FP16 range)",
            re.I,
        ),
        "fp16_range",
        "warn",
        "FP16 转换时发现超范围/次正规数权重：精度可能受损，建议对比 parity，必要时对敏感层用 "
        "layer_precisions 指定 fp32",
    ),
    (
        re.compile(
            r"(Some tactics do not have sufficient workspace memory|Try increasing the workspace size)",
            re.I,
        ),
        "workspace_small",
        "warn",
        "部分 tactic 因 workspace 不足被跳过，可能影响性能：可尝试增大 workspace_mib",
    ),
    (
        re.compile(
            r"(compute capability.*(?:not supported|mismatch)|Engine was built for|Version tag does not match)",
            re.I,
        ),
        "engine_incompatible",
        "error",
        "引擎与当前 GPU/TensorRT 版本不匹配：引擎绑定构建时的 GPU 架构与 TensorRT 版本，需在目标环境重建",
    ),
)


def _clean(line: str) -> str:
    """去掉 `[MM/DD/YYYY-HH:MM:SS] ` 时间戳前缀，保留 `[I]`/`[W]`/`[E]` 级别标记。"""
    return re.sub(r"^\[\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}\]\s*", "", line.strip())


def parse_version(text: str) -> str | None:
    """从 trtexec 输出里取 TensorRT 版本。`v8601` 形式转成 8.6.1。"""
    for rx in _VERSION_RES:
        m = rx.search(text or "")
        if not m:
            continue
        v = m.group(1)
        if "." in v:
            return v
        if v.isdigit() and len(v) >= 4:  # 8601 -> 8.6.1 ; 100500 -> 10.5.0 (尽力)
            if len(v) == 4:
                return f"{int(v[0])}.{int(v[1])}.{int(v[2:])}"
            return f"{int(v[:-4])}.{int(v[-4:-2])}.{int(v[-2:])}"
    return None


def parse_stats_line(line: str) -> dict[str, float] | None:
    """`min = 1.2 ms, max = 1.9 ms, mean = ..., median = ..., percentile(99%) = 1.7 ms` -> dict。"""
    out: dict[str, float] = {}
    for key, val in re.findall(
        r"([A-Za-z]+(?:\(\d+(?:\.\d+)?%\))?)\s*=\s*" + _NUM + r"\s*ms", line
    ):
        k = key.lower()
        pm = re.match(r"percentile\((\d+(?:\.\d+)?)%\)", k)
        if pm:
            out[f"p{pm.group(1).replace('.', '_')}_ms"] = float(val)
        elif k in _STAT_KEYS:
            out[_STAT_KEYS[k]] = float(val)
    return out or None


def parse_trtexec_output(text: str) -> dict[str, Any]:
    """解析一次 trtexec 运行的完整输出。永不抛异常；缺失字段不出现在结果里。"""
    res: dict[str, Any] = {"errors": [], "warnings": []}
    try:
        res["version"] = parse_version(text)
        if res["version"] is None:
            del res["version"]
        for raw in (text or "").splitlines():
            line = _clean(raw)
            if "&&&& PASSED" in line:
                res["passed"] = True
            elif "&&&& FAILED" in line:
                res["passed"] = False
            if re.match(r"\[E\]", line):
                res["errors"].append(line[3:].strip())
            elif re.match(r"\[W\]", line):
                res["warnings"].append(line[3:].strip())
            body = re.sub(r"^\[[A-Z]\]\s*", "", line)
            for title, key in _STAT_LINES.items():
                if body.startswith(title + ":"):
                    st = parse_stats_line(body)
                    if st:
                        res[key] = st
            m = re.match(r"Throughput:\s*" + _NUM + r"\s*qps", body)
            if m:
                res["throughput_qps"] = float(m.group(1))
            m = re.match(r"Total Host Walltime:\s*" + _NUM + r"\s*s", body)
            if m:
                res["host_walltime_s"] = float(m.group(1))
            m = re.match(r"Total GPU Compute Time:\s*" + _NUM + r"\s*s", body)
            if m:
                res["total_gpu_compute_s"] = float(m.group(1))
            m = re.match(r"Engine built in\s*" + _NUM + r"\s*sec", body)
            if m:
                res["engine_build_seconds"] = float(m.group(1))
            m = re.match(r"Engine deserialized in\s*" + _NUM + r"\s*sec", body)
            if m:
                res["engine_deserialize_seconds"] = float(m.group(1))
            m = re.match(r"Selected Device:\s*(.+)$", body)
            if m:
                res["device"] = m.group(1).strip()
    except Exception as e:  # noqa: BLE001 - 解析器绝不抛
        res["parse_error"] = f"{type(e).__name__}: {e}"
    return res


def failure_message(text: str, parsed: dict[str, Any] | None = None) -> str:
    """给失败任务一条简短的错误：优先最后几条 [E] 行，其次最后一行非空输出。"""
    try:
        p = parsed if parsed is not None else parse_trtexec_output(text)
        errs = [e for e in p.get("errors", []) if e]
        if errs:
            tail = errs[-3:]
            return " | ".join(t[:200] for t in tail)
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        return lines[-1][:300] if lines else "trtexec 无输出"
    except Exception:  # noqa: BLE001
        return "trtexec 失败（无法解析输出）"


def translate_hints(text: str) -> list[dict[str, str]]:
    """识别已知告警/错误，返回 [{code, severity, message(中文), match}]（同 code 去重）。"""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    try:
        for raw in (text or "").splitlines():
            line = _clean(raw)
            if not line:
                continue
            for rx, code, sev, msg in _HINTS:
                if code in seen:
                    continue
                if rx.search(line):
                    seen.add(code)
                    out.append({"code": code, "severity": sev, "message": msg, "match": line[:300]})
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------ layers.json
def _dtype_of(fmt: str) -> str | None:
    s = fmt.lower()
    if "int8" in s:
        return "int8"
    if "half" in s or "fp16" in s:
        return "fp16"
    if "float" in s or "fp32" in s:
        return "fp32"
    if "int32" in s:
        return "int32"
    if "bool" in s:
        return "bool"
    return None


def summarize_layer_info(data: Any) -> dict[str, Any]:
    """统计 `--exportLayerInfo` 的 JSON：层数、按输出精度分布、按层类型分布。

    期望形状（来自记忆，未经真机验证）：{"Layers": [{"Name", "LayerType", "Outputs":
    [{"Format/Datatype": "Half: ..."}], ...}], "Bindings": [...]}。层也可能只是字符串（默认
    verbosity）；任何不认识的结构都只会让对应字段缺失。
    """
    info: dict[str, Any] = {"layers": 0, "by_precision": {}, "by_type": {}, "detailed": False}
    try:
        layers = data.get("Layers") if isinstance(data, dict) else data
        if not isinstance(layers, list):
            return info
        info["layers"] = len(layers)
        prec: dict[str, int] = {}
        types: dict[str, int] = {}
        for ly in layers:
            if not isinstance(ly, dict):
                prec["unknown"] = prec.get("unknown", 0) + 1
                continue
            info["detailed"] = True
            t = ly.get("LayerType") or ly.get("ParameterType") or "unknown"
            types[str(t)] = types.get(str(t), 0) + 1
            dt = None
            outs = ly.get("Outputs")
            if isinstance(outs, list) and outs and isinstance(outs[0], dict):
                fmt = outs[0].get("Format/Datatype") or outs[0].get("Format") or ""
                dt = _dtype_of(str(fmt))
            prec[dt or "unknown"] = prec.get(dt or "unknown", 0) + 1
        info["by_precision"] = dict(sorted(prec.items()))
        info["by_type"] = dict(sorted(types.items()))
        info["int8_layers"] = prec.get("int8", 0)
    except Exception as e:  # noqa: BLE001
        info["parse_error"] = f"{type(e).__name__}: {e}"
    return info


# ------------------------------------------------------------------ --exportOutput
class OutputFormatError(ValueError):
    pass


def parse_export_output(text: str) -> dict[str, Any]:
    """解析 `--exportOutput` 的 JSON，返回 {输出名: ndarray(float32)}。

    期望（记忆）：[{"name": "y", "dimensions": [1,4,16,16], "values": [...]}]。也容忍
    {"outputs":[...]}、{name: {"dimensions", "values"}}、{name: [values]}。认不出来抛
    OutputFormatError，由调用方转成 parity.available=false。
    """
    import numpy as np

    try:
        data = json.loads(text)
    except Exception as e:  # noqa: BLE001
        raise OutputFormatError(f"不是合法 JSON: {e}") from e
    items: list[tuple[str, Any, Any]] = []

    def take(name: Any, dims: Any, values: Any) -> None:
        items.append((str(name), dims, values))

    if isinstance(data, dict) and isinstance(data.get("outputs"), list):
        data = data["outputs"]
    if isinstance(data, list):
        for i, it in enumerate(data):
            if isinstance(it, dict) and "values" in it:
                take(
                    it.get("name", f"output_{i}"),
                    it.get("dimensions") or it.get("shape"),
                    it["values"],
                )
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict) and "values" in v:
                take(k, v.get("dimensions") or v.get("shape"), v["values"])
            elif isinstance(v, list):
                take(k, None, v)
    if not items:
        raise OutputFormatError("未找到 name/dimensions/values 结构")
    out: dict[str, Any] = {}
    for name, dims, values in items:
        try:
            arr = np.asarray(values, dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            raise OutputFormatError(f"输出 {name} 的 values 不是数字数组: {e}") from e
        if isinstance(dims, list) and dims and all(isinstance(d, int) and d > 0 for d in dims):
            if int(np.prod(dims)) == arr.size:
                arr = arr.reshape(dims)
        out[name] = arr
    return out
