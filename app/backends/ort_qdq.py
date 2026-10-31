"""ONNX Runtime 静态量化（QDQ）后端，任务类型 onnx_qdq_ptq。详见 docs/DESIGN.md。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .. import layer_report as lr
from .. import onnx_tools as ot
from ..metrics import TensorStats
from ..preprocess import (
    PreprocessError,
    list_images,
    normalize_preprocess,
    preprocess_image,
    select_images,
)
from . import option_schema as S
from .base import JobCancelled, JobContext, JobResult, JobTimeout, OptionsError

JOB_TYPE = "onnx_qdq_ptq"

# target 预设（显式 options 覆盖预设）
PRESETS: dict[str, dict[str, Any]] = {
    # TensorRT 显式量化偏好：激活/权重都用对称 int8，权重逐通道，bias 保持浮点
    "tensorrt": {
        "activation_type": "int8",
        "weight_type": "int8",
        "symmetric_activation": True,
        "symmetric_weight": True,
        "per_channel": True,
        "quantize_bias": False,
    },
    # OpenVINO/NNCF 习惯：非对称 uint8 激活 + 对称 int8 权重（逐通道）
    "openvino": {
        "activation_type": "uint8",
        "weight_type": "int8",
        "symmetric_activation": False,
        "symmetric_weight": True,
        "per_channel": True,
        "quantize_bias": True,
    },
    # 通用：QUInt8 激活 / QInt8 权重，逐张量（ORT 常用默认）
    "generic": {
        "activation_type": "uint8",
        "weight_type": "int8",
        "symmetric_activation": False,
        "symmetric_weight": True,
        "per_channel": False,
        "quantize_bias": True,
    },
}
# ORT 默认 op_types_to_quantize 是 QLinear 与 QDQ 注册表的并集；这里选其中的常用子集，
# 运行时再与当前 ORT 实际支持集求交。
DEFAULT_OPS = ["Conv", "MatMul", "Gemm", "Add", "Mul", "Concat", "Resize", "MaxPool", "AveragePool"]
CALIB_METHODS = ("minmax", "entropy", "percentile")
# 各 extra_options 键最早支持的 ORT 版本（低于则不传并记日志）
EXTRA_MIN_VERSION = {"CalibPercentile": (1, 13), "QuantizeBias": (1, 16)}

COSINE_WARN = 0.98  # 输出 cosine 低于该值 -> parity warn
SQNR_WARN_DB = 10.0  # 输出 SQNR 低于该值 -> parity warn
PARITY_LAYER_IMAGES = 4

KNOWN_KEYS = {
    "target", "calibrate_method", "percentile", "per_channel", "activation_type", "weight_type",
    "symmetric_activation", "symmetric_weight", "quantize_bias", "op_types_to_quantize",
    "nodes_to_exclude", "exclude_regex", "exclude_output_producers", "max_images", "shuffle_seed",
    "input_name", "input_shape", "preprocess", "skip_preprocess_optimization", "parity_images",
    "layer_report", "layer_report_top_n", "layer_report_images",
}  # fmt: skip

_BY_TARGET = "缺省随 target 预设"
OPTIONS_SCHEMA = S.obj(
    {
        "target": S.enum("量化预设（决定类型/对称性/逐通道等默认值）", sorted(PRESETS), "tensorrt"),
        "calibrate_method": S.enum("校准方法", CALIB_METHODS, "minmax"),
        "percentile": S.number(
            "百分位（仅 calibrate_method=percentile 时有效，缺省 99.999），范围 (50, 100]",
            exclusiveMinimum=50,
            maximum=100,
        ),
        "per_channel": {"type": "boolean", "description": f"权重逐通道量化（{_BY_TARGET}）"},
        "activation_type": {
            "type": "string",
            "enum": ["int8", "uint8"],
            "description": f"激活量化类型（{_BY_TARGET}）",
        },
        "weight_type": {
            "type": "string",
            "enum": ["int8", "uint8"],
            "description": f"权重量化类型（{_BY_TARGET}）",
        },
        "symmetric_activation": {"type": "boolean", "description": f"激活对称（{_BY_TARGET}）"},
        "symmetric_weight": {"type": "boolean", "description": f"权重对称（{_BY_TARGET}）"},
        "quantize_bias": {"type": "boolean", "description": f"量化 bias（{_BY_TARGET}）"},
        "op_types_to_quantize": S.str_list(
            "要量化的算子类型（需为当前 ORT 支持的算子）", list(DEFAULT_OPS)
        ),
        "nodes_to_exclude": S.str_list("按节点名排除量化", []),
        "exclude_regex": S.str_list("按节点名正则排除量化", []),
        "exclude_output_producers": S.boolean("排除直接产生图输出的节点", False),
        "max_images": S.integer("最多使用的校准图片数", 200, 1, 5000),
        "shuffle_seed": S.integer("图片打乱种子（确定性）", 0, -(2**31), 2**31),
        "input_name": S.string("多输入模型时指定图片输入名"),
        "input_shape": S.shape("覆盖输入形状 [N,C,H,W]（4 个正整数）", allow_map=False)
        | {"minItems": 4, "maxItems": 4},
        "preprocess": S.PREPROCESS,
        "skip_preprocess_optimization": S.boolean("跳过 ORT quant_pre_process 优化", False),
        "parity_images": S.integer("FP32 vs 量化输出对比使用的图片数（0=跳过）", 16, 0, 5000),
        "layer_report": S.boolean("生成逐层误差报告", True),
        "layer_report_top_n": S.integer("报告中列出误差最大的层数", 10, 1, 1000),
        "layer_report_images": S.integer("逐层报告使用的图片数", PARITY_LAYER_IMAGES, 1, 64),
    },
    "onnx_qdq_ptq 的 options（均可省略）",
)
JOB_TYPE_DOCS = {
    JOB_TYPE: {
        "description": "ONNX Runtime 静态量化，输出 QDQ 格式 ONNX（CPU 运行）。"
        "需要 calibration_id。",
        "verification": "已在 Mac 上用 ONNX Runtime 1.23.2 与 1.19.2 验证",
        "requires_calibration": True,
    }
}


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _int(options, key, default, lo, hi) -> int:
    v = options.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise OptionsError(f"{key} 必须是 {lo}..{hi} 的整数")
    return v


def _bool(options, key, default) -> bool:
    v = options.get(key, default)
    if not isinstance(v, bool):
        raise OptionsError(f"{key} 必须是布尔值")
    return v


def _str_list(options, key) -> list[str]:
    v = options.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
        raise OptionsError(f"{key} 必须是非空字符串列表")
    return list(v)


def supported_op_types() -> set[str]:
    from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry

    return set(QDQRegistry) | set(QLinearOpsRegistry)


class OrtQdqBackend:
    name = "ort_qdq"
    job_types = (JOB_TYPE,)
    requires_gpu = False

    def capabilities(self) -> dict[str, Any]:
        try:
            import onnxruntime as ort

            return {"onnxruntime": ort.__version__, "targets": sorted(PRESETS)}
        except Exception as e:  # noqa: BLE001
            return {"available": False, "reason": str(e)[:200]}

    def options_schema(self, job_type: str) -> dict[str, Any]:
        return OPTIONS_SCHEMA

    def job_type_doc(self, job_type: str) -> dict[str, Any]:
        return JOB_TYPE_DOCS[job_type]

    # ------------------------------------------------------------ validate
    def validate(self, job_type: str, options: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(options) - KNOWN_KEYS)
        if unknown:
            raise OptionsError(f"未知选项 {unknown}，支持: {sorted(KNOWN_KEYS)}")
        target = options.get("target", "tensorrt")
        if target not in PRESETS:
            raise OptionsError(f"target 必须是 {sorted(PRESETS)} 之一")
        r: dict[str, Any] = {"target": target}
        method = options.get("calibrate_method", "minmax")
        if method not in CALIB_METHODS:
            raise OptionsError(f"calibrate_method 必须是 {list(CALIB_METHODS)} 之一")
        r["calibrate_method"] = method
        pct = options.get("percentile")
        if pct is not None and method != "percentile":
            raise OptionsError("percentile 仅在 calibrate_method=percentile 时有效")
        if method == "percentile":
            pct = 99.999 if pct is None else pct
            if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 50 < pct <= 100:
                raise OptionsError("percentile 必须在 (50, 100] 内")
            pct = float(pct)
        r["percentile"] = pct
        preset = PRESETS[target]
        for k in ("per_channel", "symmetric_activation", "symmetric_weight", "quantize_bias"):
            r[k] = _bool({**preset, **options}, k, preset[k])
        for k in ("activation_type", "weight_type"):
            v = options.get(k, preset[k])
            if v not in ("int8", "uint8"):
                raise OptionsError(f"{k} 必须是 int8 或 uint8")
            r[k] = v
        ops = options.get("op_types_to_quantize")
        if ops is None:
            ops = list(DEFAULT_OPS)
        else:
            ops = _str_list(options, "op_types_to_quantize")
            if not ops:
                raise OptionsError("op_types_to_quantize 不能为空列表")
            try:
                bad = sorted(set(ops) - supported_op_types())
            except ImportError:
                bad = []
            if bad:
                raise OptionsError(f"op_types_to_quantize 含 ORT 量化不支持的算子: {bad}")
        r["op_types_to_quantize"] = ops
        r["nodes_to_exclude"] = _str_list(options, "nodes_to_exclude")
        rx = _str_list(options, "exclude_regex")
        for p in rx:
            try:
                re.compile(p)
            except re.error as e:
                raise OptionsError(f"exclude_regex 不是合法正则 {p!r}: {e}") from e
        r["exclude_regex"] = rx
        r["exclude_output_producers"] = _bool(options, "exclude_output_producers", False)
        r["max_images"] = _int(options, "max_images", 200, 1, 5000)
        r["shuffle_seed"] = _int(options, "shuffle_seed", 0, -(2**31), 2**31)
        name = options.get("input_name")
        if name is not None and (not isinstance(name, str) or not name):
            raise OptionsError("input_name 必须是非空字符串")
        r["input_name"] = name
        shape = options.get("input_shape")
        if shape is not None:
            if (
                not isinstance(shape, list)
                or len(shape) != 4
                or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape)
            ):
                raise OptionsError("input_shape 必须是 4 个正整数 [N,C,H,W]")
        r["input_shape"] = shape
        try:
            r["preprocess"] = normalize_preprocess(options.get("preprocess"))
        except PreprocessError as e:
            raise OptionsError(f"preprocess: {e}") from e
        r["skip_preprocess_optimization"] = _bool(options, "skip_preprocess_optimization", False)
        r["parity_images"] = _int(options, "parity_images", 16, 0, 5000)
        r["layer_report"] = _bool(options, "layer_report", True)
        r["layer_report_top_n"] = _int(options, "layer_report_top_n", 10, 1, 1000)
        r["layer_report_images"] = _int(options, "layer_report_images", PARITY_LAYER_IMAGES, 1, 64)
        return r

    # ----------------------------------------------------------------- run
    def run(self, ctx: JobContext) -> JobResult:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quant_pre_process,
            quantize_static,
        )

        o = ctx.options
        ort_version = ort.__version__

        def check() -> None:
            if ctx.is_cancelled():
                raise JobTimeout() if ctx.timed_out else JobCancelled()

        # ---- 阶段 1：输入检查
        ctx.log(f"[1/6] 检查输入 (onnxruntime {ort_version}, target={o['target']})")
        if ctx.calibration_dir is None or not ctx.calibration_dir.is_dir():
            raise RuntimeError("onnx_qdq_ptq 需要 calibration_id（请先 POST /calibration-sets）")
        all_images = list_images(ctx.calibration_dir)
        if not all_images:
            raise RuntimeError("校准集中没有可用图片")
        selected = select_images(all_images, o["max_images"], o["shuffle_seed"])
        model = onnx.load(str(ctx.model_path))
        try:
            in_name, in_shape, extras = ot.resolve_input(model, o["input_name"], o["input_shape"])
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        h, w = in_shape[2], in_shape[3]
        ctx.log(f"校准输入 {in_name} {in_shape}，选用 {len(selected)}/{len(all_images)} 张图片")
        pre = o["preprocess"]

        def load_feed(path: Path) -> dict[str, np.ndarray]:
            feed = {in_name: preprocess_image(path, h, w, pre)}
            for k, shp in extras.items():
                feed[k] = np.zeros(shp, dtype=np.float32)
            return feed

        check()
        # ---- 阶段 2：预处理（形状推断 + 优化）
        ctx.log("[2/6] quant_pre_process（形状推断/优化）")
        pre_path = ctx.workdir / "model_pre.onnx"
        try:
            quant_pre_process(
                str(ctx.model_path),
                str(pre_path),
                skip_optimization=o["skip_preprocess_optimization"],
            )
            pre_model = onnx.load(str(pre_path))
            pre_ok = True
        except Exception as e:  # noqa: BLE001
            ctx.log(f"警告: quant_pre_process 失败，使用原始模型继续: {type(e).__name__}: {e}")
            pre_model = onnx.load(str(ctx.model_path))
            pre_ok = False
        renamed = ot.ensure_node_names(pre_model)
        if renamed:
            ctx.log(f"给 {renamed} 个无名/重名节点补了名字")
        onnx.save(pre_model, str(pre_path))
        check()

        # ---- 阶段 3：排除计划
        supported = supported_op_types()
        candidate_ops = {t for t in o["op_types_to_quantize"] if t in supported}
        dropped = sorted(set(o["op_types_to_quantize"]) - candidate_ops)
        if dropped:
            ctx.log(f"警告: 当前 ORT 不支持量化 {dropped}，已忽略")
        try:
            excluded = ot.exclusion_plan(
                pre_model,
                candidate_ops,
                o["nodes_to_exclude"],
                o["exclude_regex"],
                o["exclude_output_producers"],
            )
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        ctx.log(f"[3/6] 排除 {len(excluded)} 个节点: {sorted(excluded)[:20]}")

        # ---- 阶段 4：校准 + 量化
        ctx.log(f"[4/6] quantize_static QDQ (calibrate={o['calibrate_method']})")
        reader_state = {"n": 0}

        class Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self._it = iter(selected)
                # entropy/percentile 会把图输入当作输出收集；onnxruntime 1.19.x 的输出缓冲
                # 直接引用输入数组内存（不拷贝），数组被回收后会读到垃圾（随机 NaN）。
                # 因此在校准期间持有所有喂入的数组（相比 ORT 自己保存的全部中间张量可忽略）。
                self._keep: list[dict[str, np.ndarray]] = []

            def get_next(self):
                check()
                p = next(self._it, None)
                if p is None:
                    return None
                reader_state["n"] += 1
                if reader_state["n"] % 20 == 0:
                    ctx.log(f"校准 {reader_state['n']}/{len(selected)}")
                feed = load_feed(p)
                self._keep.append(feed)
                return feed

        qt = {"int8": QuantType.QInt8, "uint8": QuantType.QUInt8}
        extra: dict[str, Any] = {
            "ActivationSymmetric": o["symmetric_activation"],
            "WeightSymmetric": o["symmetric_weight"],
        }
        want: dict[str, Any] = {"QuantizeBias": o["quantize_bias"]}
        if o["calibrate_method"] == "percentile":
            want["CalibPercentile"] = o["percentile"]
        for k, v in want.items():
            if _version_tuple(ort_version) >= EXTRA_MIN_VERSION[k]:
                extra[k] = v
            else:
                ctx.log(f"警告: onnxruntime {ort_version} 不支持 extra_option {k}，已忽略")
        out_path = ctx.artifacts_dir / "model_qdq.onnx"
        quantize_static(
            str(pre_path),
            str(out_path),
            Reader(),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=sorted(candidate_ops),
            per_channel=o["per_channel"],
            activation_type=qt[o["activation_type"]],
            weight_type=qt[o["weight_type"]],
            nodes_to_exclude=sorted(excluded) or None,
            calibrate_method={
                "minmax": CalibrationMethod.MinMax,
                "entropy": CalibrationMethod.Entropy,
                "percentile": CalibrationMethod.Percentile,
            }[o["calibrate_method"]],
            extra_options=extra,
        )
        check()

        # ---- 阶段 5：静态后检查
        ctx.log("[5/6] 分析 QDQ 模型")
        qdq_model = onnx.load(str(out_path))
        an = ot.analyze_qdq(qdq_model, candidate_ops=candidate_ops, excluded=excluded)
        warnings = list(an["warnings"])
        warnings += self._zp_warnings(o, an)
        if an["excluded_but_quantized"]:
            warnings.append(
                {
                    "code": "excluded_node_quantized",
                    "severity": "warn",
                    "message": "被排除的节点仍被量化",
                    "nodes": an["excluded_but_quantized"],
                }
            )
        if an["quantize_linear_nodes"] == 0:
            warnings.append(
                {"code": "no_qdq_nodes", "severity": "warn", "message": "输出模型没有 Q/DQ 节点"}
            )

        # ---- 阶段 6：精度对比 + 逐层定位
        ctx.log("[6/6] 浮点 vs QDQ 对比")
        parity = self._parity(ctx, check, o, selected, load_feed, str(ctx.model_path), out_path)
        warnings += parity.pop("warnings")
        layer: dict[str, Any]
        if o["layer_report"]:
            n_l = min(o["layer_report_images"], len(selected))
            feeds = [load_feed(p) for p in selected[:n_l]]
            layer = lr.build_layer_report(
                pre_model, qdq_model, feeds, o["layer_report_top_n"], check
            )
            if layer.get("available"):
                fd = layer["first_divergence"]
                ctx.log(
                    "layer_report: first_divergence="
                    + (f"{fd['tensor']} ({fd['producer']['op_type']})" if fd else "无")
                )
            else:
                ctx.log(f"layer_report 不可用: {layer.get('reason')}")
        else:
            layer = {"available": False, "reason": "layer_report=false"}
        check()

        f_size, q_size = ctx.model_path.stat().st_size, out_path.stat().st_size
        report = {
            "schema": 1,
            "job_type": JOB_TYPE,
            "onnxruntime_version": ort_version,
            "options": o,
            "input": {"name": in_name, "shape": in_shape, "extra_inputs_zero_filled": extras},
            "pre_process": {"ok": pre_ok, "renamed_nodes": renamed},
            "model_size": {
                "float_bytes": f_size,
                "qdq_bytes": q_size,
                "ratio": round(q_size / f_size, 4) if f_size else None,
            },
            "nodes": {
                "quantize_linear": an["quantize_linear_nodes"],
                "dequantize_linear": an["dequantize_linear_nodes"],
                "quantized": an["quantized_nodes"],
                "excluded": an["excluded_nodes"],
                "not_quantized_candidates": an["not_quantized_candidates"],
            },
            "dtypes": {
                "activation": an["activation_dtypes"],
                "weight": an["weight_dtypes"],
                "bias_quantized": an["bias_quantized"],
                "weight_per_channel": an["weight_per_channel"],
                "weight_per_tensor": an["weight_per_tensor"],
            },
            "nonzero_zero_points": an["nonzero_zero_points"],
            "warnings": warnings,
            "parity": parity,
            "layer_report": layer,
        }
        (ctx.artifacts_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False), "utf-8"
        )
        self._write_calibration_summary(ctx, o, selected, all_images, in_name, in_shape, load_feed)
        nq, ndq = report["nodes"]["quantize_linear"], report["nodes"]["dequantize_linear"]
        ctx.log(f"完成: Q={nq} DQ={ndq}")
        return JobResult(
            summary={
                "onnxruntime_version": ort_version,
                "target": o["target"],
                "model_size": report["model_size"],
                "quantize_linear": report["nodes"]["quantize_linear"],
                "dequantize_linear": report["nodes"]["dequantize_linear"],
                "quantized_nodes": len(an["quantized_nodes"]),
                "excluded_nodes": len(an["excluded_nodes"]),
                "dtypes": report["dtypes"],
                "parity": parity.get("overall"),
                "warnings": [f"{w['code']}" for w in warnings],
                "first_divergence": (
                    (layer.get("first_divergence") or {}).get("tensor")
                    if layer.get("available")
                    else None
                ),
                "artifacts": ["model_qdq.onnx", "report.json", "calibration_summary.json"],
            }
        )

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _zp_warnings(o: dict[str, Any], an: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        bad_act = [z for z in an["nonzero_zero_points"] if z["role"] == "activation"]
        bad_w = [z for z in an["nonzero_zero_points"] if z["role"] == "weight"]
        if o["symmetric_activation"] and bad_act:
            out.append(
                {
                    "code": "symmetric_activation_nonzero_zp",
                    "severity": "warn",
                    "message": "要求对称激活但存在非 0 zero_point",
                    "tensors": bad_act[:20],
                }
            )
        if o["symmetric_weight"] and bad_w:
            out.append(
                {
                    "code": "symmetric_weight_nonzero_zp",
                    "severity": "warn",
                    "message": "要求对称权重但存在非 0 zero_point",
                    "tensors": bad_w[:20],
                }
            )
        if o["target"] == "tensorrt":
            if bad_act or "uint8" in an["activation_dtypes"]:
                out.append(
                    {
                        "code": "trt_asymmetric_activation",
                        "severity": "warn",
                        "message": "TensorRT 显式量化要求激活为对称 int8（zero_point=0），"
                        "当前存在 uint8 或非 0 zero_point 的激活 Q/DQ",
                    }
                )
            if bad_w or "uint8" in an["weight_dtypes"]:
                out.append(
                    {
                        "code": "trt_asymmetric_weight",
                        "severity": "warn",
                        "message": "TensorRT 要求权重为对称 int8（zero_point=0）",
                    }
                )
            if an["weight_per_tensor"] and not o["per_channel"]:
                out.append(
                    {
                        "code": "trt_per_tensor_weight",
                        "severity": "info",
                        "message": "权重为逐张量量化；TensorRT 推荐逐通道",
                    }
                )
        return out

    @staticmethod
    def _parity(ctx, check, o, selected, load_feed, float_path, qdq_path) -> dict[str, Any]:
        n = min(o["parity_images"], len(selected))
        if n == 0:
            return {"images": 0, "outputs": {}, "overall": None, "warnings": []}
        fs, qs = lr.new_session(float_path), lr.new_session(str(qdq_path))
        names = [x.name for x in fs.get_outputs()]
        stats = {k: TensorStats() for k in names}
        for p in selected[:n]:
            check()
            feed = load_feed(p)
            fv, qv = fs.run(names, feed), qs.run(names, feed)
            for k, a, b in zip(names, fv, qv, strict=True):
                if np.issubdtype(a.dtype, np.floating):
                    stats[k].update(a, b)
        outputs, warns = {}, []
        for k, st in stats.items():
            if st.n == 0:
                continue
            r = st.result()
            outputs[k] = r
            if r["cosine"] < COSINE_WARN or (
                r["sqnr_db"] is not None and r["sqnr_db"] < SQNR_WARN_DB
            ):
                warns.append(
                    {
                        "code": "parity_low",
                        "severity": "warn",
                        "message": f"输出 {k} 与浮点差异较大 (cosine={r['cosine']:.4f}, "
                        f"sqnr={r['sqnr_db']})",
                    }
                )
        cos = min((r["cosine"] for r in outputs.values()), default=None)
        sq = [r["sqnr_db"] for r in outputs.values() if r["sqnr_db"] is not None]
        overall = {
            "pass": not warns,
            "min_cosine": cos,
            "min_sqnr_db": min(sq) if sq else None,
            "thresholds": {"cosine_warn_below": COSINE_WARN, "sqnr_db_warn_below": SQNR_WARN_DB},
        }
        return {"images": n, "outputs": outputs, "overall": overall, "warnings": warns}

    @staticmethod
    def _write_calibration_summary(ctx, o, selected, all_images, in_name, in_shape, load_feed):
        root = ctx.calibration_dir
        files = []
        for p in selected:
            files.append(
                {
                    "file": p.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
            )
        lo, hi, total = float("inf"), float("-inf"), 0.0
        for p in selected[: min(len(selected), 32)]:
            a = load_feed(p)[in_name]
            lo, hi, total = (
                min(lo, float(a.min())),
                max(hi, float(a.max())),
                total + float(a.mean()),
            )
        k = min(len(selected), 32)
        summary = {
            "available_images": len(all_images),
            "used_images": len(selected),
            "max_images": o["max_images"],
            "shuffle_seed": o["shuffle_seed"],
            "input_name": in_name,
            "input_shape": in_shape,
            "preprocess": o["preprocess"],
            "calibrate_method": o["calibrate_method"],
            "input_value_stats": {
                "sampled_images": k,
                "min": lo,
                "max": hi,
                "mean": total / k if k else None,
            },
            "files": files,
        }
        (ctx.artifacts_dir / "calibration_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False), "utf-8"
        )
