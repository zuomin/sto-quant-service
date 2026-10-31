"""OpenVINO 后端：openvino_convert（ONNX -> IR）与 openvino_ptq（NNCF INT8）。见 docs/DESIGN.md。"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import ov_compat as oc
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

CONVERT = "openvino_convert"
PTQ = "openvino_ptq"

COSINE_WARN = 0.98
SQNR_WARN_DB = 10.0
BENCH_NOTE = "仅供参考：单机 CPU、单输入、未绑核/未锁频，不同机器与负载下差异很大，不是性能承诺"

COMMON_KEYS = {
    "input_shape", "input_name", "preprocess", "shuffle_seed", "parity_images",
}  # fmt: skip
CONVERT_KEYS = COMMON_KEYS | {
    "precision", "reshape_batch", "layout", "mean_values", "scale_values", "device_check",
}  # fmt: skip
PTQ_KEYS = COMMON_KEYS | {
    "preset", "subset_size", "model_type", "fast_bias_correction", "ignored_scope",
    "target_device", "compress_weights_fp16", "benchmark_runs",
}  # fmt: skip
LAYOUT_RE = re.compile(r"^[NCHWDT?.]{2,8}$|^\[[A-Za-z0-9,.?]+\]$")

_COMMON_PROPS = {
    "input_shape": S.shape("固定输入形状：正整数列表，或 {输入名: 正整数列表}"),
    "input_name": S.string("多输入模型时指定图片输入名"),
    "preprocess": S.PREPROCESS,
    "shuffle_seed": S.integer("图片打乱种子（确定性）", 0, -(2**31), 2**31),
    "parity_images": S.integer("ONNX vs IR 输出对比使用的图片数（0=跳过）", 8, 0, 5000),
}
OPTIONS_SCHEMAS = {
    CONVERT: S.obj(
        {
            **_COMMON_PROPS,
            "precision": S.enum("IR 权重精度（fp16 = 压缩权重为 FP16）", ("fp32", "fp16"), "fp16"),
            "reshape_batch": S.integer("把 batch 维固定为该值", None, 1, 4096),
            "layout": S.string("输入布局，如 NCHW / NHWC", pattern=LAYOUT_RE.pattern),
            "mean_values": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "number"},
                "description": "烘入 IR 的均值（长度 1 或 3）",
            },
            "scale_values": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "number", "exclusiveMinimum": 0},
                "description": "烘入 IR 的缩放（长度 1 或 3，> 0）",
            },
            "device_check": S.boolean("转换后在 CPU 上编译并跑一次推理自检", True),
        },
        "openvino_convert 的 options（均可省略）",
    ),
    PTQ: S.obj(
        {
            **_COMMON_PROPS,
            "preset": S.enum("NNCF 量化预设", ("performance", "mixed"), "performance"),
            "subset_size": S.integer("NNCF 校准样本数上限", 300, 1, 100000),
            "model_type": S.enum("模型类型提示", ("none", "transformer"), "none"),
            "fast_bias_correction": S.boolean("使用快速 bias 校正", True),
            "ignored_scope": {
                "type": "object",
                "additionalProperties": False,
                "minProperties": 1,
                "description": "不量化的节点：names（节点名）/ patterns（正则）/ types（算子类型）",
                "properties": {
                    k: {"type": "array", "items": {"type": "string", "minLength": 1}}
                    for k in ("names", "patterns", "types")
                },
            },
            "target_device": S.enum(
                "NNCF 目标设备（仅影响量化配置；只验证过 cpu）",
                ("cpu", "gpu", "npu", "any"),
                "cpu",
            ),
            "compress_weights_fp16": S.boolean("保存 IR 时把未量化权重压缩为 FP16", True),
            "benchmark_runs": S.integer("CPU 粗略测速次数（0=跳过，仅供参考）", 30, 0, 1000),
        },
        "openvino_ptq 的 options（均可省略）",
    ),
}
JOB_TYPE_DOCS = {
    CONVERT: {
        "description": "ONNX 转 OpenVINO IR（FP32 或 FP16 压缩权重，CPU）。calibration_id 可选"
        "（提供时用于 ONNX vs IR 输出对比）。",
        "verification": "已在 Mac 上用真实 OpenVINO 2026.4.1 与 2025.2.0 验证",
        "requires_calibration": False,
    },
    PTQ: {
        "description": "NNCF INT8 训练后量化，输出 IR（CPU）。"
        "必须提供 calibration_id，需要安装 NNCF。",
        "verification": "已在 Mac 上用 OpenVINO 2026.4.1 + NNCF 3.4.0、"
        "OpenVINO 2025.2.0 + NNCF 2.17.0 验证；GPU/NPU 未验证",
        "requires_calibration": True,
    },
}


def _import_nncf():
    return __import__("nncf")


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


def _enum(options, key, default, allowed) -> str:
    v = options.get(key, default)
    if v not in allowed:
        raise OptionsError(f"{key} 必须是 {list(allowed)} 之一")
    return v


def _num_list(options, key) -> list[float] | None:
    v = options.get(key)
    if v is None:
        return None
    ok = isinstance(v, list) and len(v) in (1, 3)
    if not ok or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        raise OptionsError(f"{key} 必须是长度 1 或 3 的数字列表")
    return [float(x) for x in v]


def _dims(v, key) -> list[int]:
    if (
        not isinstance(v, list)
        or not v
        or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in v)
    ):
        raise OptionsError(f"{key} 必须是正整数列表（或 {{输入名: 正整数列表}}）")
    return list(v)


def _str_list(v, key) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
        raise OptionsError(f"{key} 必须是非空字符串列表")
    return list(v)


def _env_for_worker() -> dict[str, str]:
    root = str(Path(__file__).resolve().parents[2])
    old = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": root + (os.pathsep + old if old else "")}


def _worker_cmd(spec_path: Path) -> list[str]:
    return [sys.executable, "-m", "app.backends.openvino_worker", str(spec_path)]


def _to_np_dtype(elem_type: int):
    from onnx import helper

    return helper.tensor_dtype_to_np_dtype(elem_type)


class OpenVinoBackend:
    name = "openvino"
    job_types = (CONVERT, PTQ)
    requires_gpu = False

    def capabilities(self) -> dict[str, Any]:
        from ..capabilities import openvino_info

        return openvino_info()

    def options_schema(self, job_type: str) -> dict[str, Any]:
        return OPTIONS_SCHEMAS[job_type]

    def job_type_doc(self, job_type: str) -> dict[str, Any]:
        return JOB_TYPE_DOCS[job_type]

    # ------------------------------------------------------------ validate
    def validate(self, job_type: str, options: dict[str, Any]) -> dict[str, Any]:
        keys = CONVERT_KEYS if job_type == CONVERT else PTQ_KEYS
        unknown = sorted(set(options) - keys)
        if unknown:
            raise OptionsError(f"未知选项 {unknown}，支持: {sorted(keys)}")
        info = oc.detect()
        if not info.installed:
            raise OptionsError(
                "OpenVINO 未安装：pip install openvino（或构建镜像时指定 OPENVINO_VERSION）"
            )
        if info.mode == "none":
            raise OptionsError(f"OpenVINO {info.version} 无可用转换 API: {info.reason}")
        r: dict[str, Any] = {}
        shape = options.get("input_shape")
        if shape is not None:
            if isinstance(shape, dict):
                if not shape:
                    raise OptionsError("input_shape 不能为空对象")
                shape = {str(k): _dims(v, f"input_shape[{k}]") for k, v in shape.items()}
            else:
                shape = _dims(shape, "input_shape")
        r["input_shape"] = shape
        name = options.get("input_name")
        if name is not None and (not isinstance(name, str) or not name):
            raise OptionsError("input_name 必须是非空字符串")
        r["input_name"] = name
        try:
            r["preprocess"] = normalize_preprocess(options.get("preprocess"))
        except PreprocessError as e:
            raise OptionsError(f"preprocess: {e}") from e
        r["shuffle_seed"] = _int(options, "shuffle_seed", 0, -(2**31), 2**31)
        r["parity_images"] = _int(options, "parity_images", 8, 0, 5000)
        if job_type == CONVERT:
            self._validate_convert(options, r, info)
        else:
            self._validate_ptq(options, r)
        return r

    @staticmethod
    def _validate_convert(options, r, info) -> None:
        r["precision"] = _enum(options, "precision", "fp16", ("fp32", "fp16"))
        rb = options.get("reshape_batch")
        r["reshape_batch"] = None if rb is None else _int(options, "reshape_batch", rb, 1, 4096)
        layout = options.get("layout")
        if layout is not None and (not isinstance(layout, str) or not LAYOUT_RE.match(layout)):
            raise OptionsError("layout 必须是形如 NCHW / NHWC 的字符串")
        r["layout"] = layout
        r["mean_values"] = _num_list(options, "mean_values")
        r["scale_values"] = _num_list(options, "scale_values")
        if r["scale_values"] is not None and any(s <= 0 for s in r["scale_values"]):
            raise OptionsError("scale_values 必须 > 0")
        if (r["mean_values"] or r["scale_values"]) and not info.supports_mean_scale:
            raise OptionsError(
                f"OpenVINO {info.version}（{info.mode} API）不支持烘入 mean_values/scale_values，"
                "请在调用方做归一化或升级 OpenVINO"
            )
        r["device_check"] = _bool(options, "device_check", True)

    @staticmethod
    def _validate_ptq(options, r) -> None:
        try:
            _import_nncf()
        except Exception as e:  # noqa: BLE001
            raise OptionsError(
                f"openvino_ptq 需要 NNCF（{type(e).__name__}）：pip install nncf，"
                "或构建镜像时指定 --build-arg OPENVINO_VERSION=..."
            ) from e
        r["preset"] = _enum(options, "preset", "performance", ("performance", "mixed"))
        r["subset_size"] = _int(options, "subset_size", 300, 1, 100000)
        r["model_type"] = _enum(options, "model_type", "none", ("none", "transformer"))
        r["fast_bias_correction"] = _bool(options, "fast_bias_correction", True)
        r["target_device"] = _enum(options, "target_device", "cpu", ("cpu", "gpu", "npu", "any"))
        r["compress_weights_fp16"] = _bool(options, "compress_weights_fp16", True)
        r["benchmark_runs"] = _int(options, "benchmark_runs", 30, 0, 1000)
        ign = options.get("ignored_scope")
        if ign is not None:
            if not isinstance(ign, dict) or set(ign) - {"names", "patterns", "types"} or not ign:
                raise OptionsError("ignored_scope 必须是含 names/patterns/types 的对象")
            ign = {k: _str_list(v, f"ignored_scope.{k}") for k, v in ign.items()}
            for p in ign.get("patterns", []):
                try:
                    re.compile(p)
                except re.error as e:
                    raise OptionsError(f"ignored_scope.patterns 不是合法正则 {p!r}: {e}") from e
        r["ignored_scope"] = ign

    # ----------------------------------------------------------------- run
    def run(self, ctx: JobContext) -> JobResult:
        import onnx

        o = ctx.options
        is_ptq = ctx.job_type == PTQ
        info = oc.require()

        def check() -> None:
            if ctx.is_cancelled():
                raise JobTimeout() if ctx.timed_out else JobCancelled()

        ctx.log(f"[1/5] 检查输入 (OpenVINO {info.version}, api={info.mode})")
        all_images: list[Path] = []
        if ctx.calibration_dir is not None and ctx.calibration_dir.is_dir():
            all_images = list_images(ctx.calibration_dir)
        if is_ptq and not all_images:
            raise RuntimeError("openvino_ptq 需要 calibration_id 且校准集中必须有图片")
        # 确定性选择：固定种子打乱后取前 N；PTQ 校准取前 subset_size，parity 取前 parity_images
        want = max(o["subset_size"] if is_ptq else 0, o["parity_images"])
        images = select_images(all_images, want, o["shuffle_seed"])
        model = onnx.load(str(ctx.model_path))
        plan = self._resolve_inputs(model, o)
        ctx.log(f"输入 {plan['shapes']}，图像输入 {plan['image_input']}")
        if is_ptq and plan["image_input"] is None:
            raise RuntimeError(
                "openvino_ptq 需要一个 4 维 3 通道的图像输入（可用 input_name 指定）"
            )
        check()

        # ---- 阶段 2：子进程转换/量化
        xml = ctx.artifacts_dir / "model.xml"
        spec: dict[str, Any] = {
            "mode": "ptq" if is_ptq else "convert",
            "onnx": str(ctx.model_path),
            "xml": str(xml),
            "result": str(ctx.workdir / "worker_result.json"),
            "input_shapes": plan["reshape"],
        }
        if is_ptq:
            spec.update(
                images=[str(p) for p in images[: o["subset_size"]]],
                image_input=plan["image_input"],
                hw=plan["hw"],
                batch=plan["shapes"][plan["image_input"]][0],
                extras={k: v for k, v in plan["shapes"].items() if k != plan["image_input"]},
                preprocess=o["preprocess"],
                preset=o["preset"],
                subset_size=o["subset_size"],
                model_type=o["model_type"],
                fast_bias_correction=o["fast_bias_correction"],
                ignored_scope=o["ignored_scope"],
                target_device=o["target_device"],
                compress_weights_fp16=o["compress_weights_fp16"],
            )
        else:
            spec.update(
                precision=o["precision"],
                layout=o["layout"],
                mean_values=o["mean_values"],
                scale_values=o["scale_values"],
            )
        spec_path = ctx.workdir / "worker_spec.json"
        spec_path.write_text(json.dumps(spec), "utf-8")
        ctx.log(f"[2/5] {'NNCF INT8 量化' if is_ptq else 'ONNX -> IR 转换'}（子进程，可取消）")
        t0 = time.monotonic()
        rc = ctx.run_subprocess(_worker_cmd(spec_path), env=_env_for_worker())
        res_path = Path(spec["result"])
        wres = json.loads(res_path.read_text("utf-8")) if res_path.exists() else {}
        if rc != 0 or not wres.get("ok"):
            raise RuntimeError(
                f"{'量化' if is_ptq else '转换'}失败 (rc={rc}): {wres.get('error', '见日志')}"
            )
        work_s = round(time.monotonic() - t0, 2)
        if not xml.exists() or not xml.with_suffix(".bin").exists():
            raise RuntimeError("worker 未产生 model.xml/model.bin")
        check()

        # ---- 阶段 3：加载检查
        ctx.log("[3/5] device_check: CPU 编译并推理一次")
        dc = None
        feeds_f, feeds_ir = self._build_feeds(plan, o, images, o["parity_images"], is_ptq)
        if is_ptq or o["device_check"]:
            dc = self._device_check(xml, feeds_ir[0] if feeds_ir else self._one_feed(plan, o))
        check()

        # ---- 阶段 4：parity
        ctx.log("[4/5] 浮点(ORT) vs IR 对比")
        parity = self._parity(ctx, check, str(ctx.model_path), xml, feeds_f, feeds_ir)

        # ---- 阶段 5：报告
        ctx.log("[5/5] 报告" + ("与基准" if is_ptq else ""))
        ir_model = oc.read_model(str(xml))
        ops = self._ir_stats(ir_model)
        bench = None
        if is_ptq and o["benchmark_runs"] > 0:
            bench = self._benchmark(ctx, check, o, plan, xml, feeds_f, feeds_ir)
        warnings = list(parity.pop("warnings"))
        if is_ptq and ops["fake_quantize"] == 0 and ops["int8_constants"] == 0:
            warnings.append(
                {"code": "no_quantized_ops", "severity": "warn", "message": "IR 中未发现量化算子"}
            )
        f_size = ctx.model_path.stat().st_size
        report: dict[str, Any] = {
            "schema": 1,
            "job_type": ctx.job_type,
            "openvino": {"version": info.version, "api": info.mode},
            "options": o,
            "input": {
                "shapes": plan["shapes"],
                "image_input": plan["image_input"],
                "reshape_applied": plan["reshape"],
            },
            "output_names": ops["output_names"],
            "model_size": {
                "onnx_bytes": f_size,
                "xml_bytes": xml.stat().st_size,
                "bin_bytes": xml.with_suffix(".bin").stat().st_size,
            },
            "ops": {k: v for k, v in ops.items() if k != "output_names"},
            "device_check": dc,
            "parity": parity,
            "warnings": warnings,
            "work_seconds": work_s,
        }
        report["worker"] = {k: v for k, v in wres.items() if k != "ok"}
        if is_ptq:
            report["nncf_version"] = wres.get("nncf_version")
            report["benchmark"] = bench
            report["calibration"] = {
                "available_images": len(all_images),
                "subset_size_requested": o["subset_size"],
                "subset_size_used": min(o["subset_size"], len(all_images)),
                "shuffle_seed": o["shuffle_seed"],
                "parity_in_sample": True,
            }
        (ctx.artifacts_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False), "utf-8"
        )
        ctx.log("完成")
        return JobResult(
            summary={
                "openvino_version": info.version,
                "api": info.mode,
                "model_size": report["model_size"],
                "ops": report["ops"],
                "parity": parity.get("overall"),
                "warnings": [w["code"] for w in warnings],
                "artifacts": ["model.xml", "model.bin", "report.json"],
            }
        )

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _resolve_inputs(model, o) -> dict[str, Any]:
        from .. import onnx_tools as ot

        ins = ot.graph_inputs(model)
        if not ins:
            raise RuntimeError("模型没有输入")
        names = [i.name for i in ins]
        orig = {i.name: ot.dim_list(i) for i in ins}
        spec = o["input_shape"]
        user: dict[str, list[int]] = {}
        if isinstance(spec, dict):
            bad = sorted(set(spec) - set(names))
            if bad:
                raise RuntimeError(f"input_shape 中的输入 {bad} 不在模型输入 {names} 中")
            user = spec
        elif spec is not None:
            tgt = o["input_name"] or (names[0] if len(names) == 1 else None)
            if tgt is None:
                raise RuntimeError(
                    f"模型有多个输入 {names}，input_shape 请用 {{输入名: 形状}} 形式"
                )
            if tgt not in names:
                raise RuntimeError(f"input_name {tgt!r} 不在模型输入 {names} 中")
            user = {tgt: spec}
        shapes: dict[str, list[int]] = {}
        reshape: dict[str, list[int]] = {}
        for n in names:
            dims = list(orig[n])
            if n in user:
                if len(user[n]) != len(dims):
                    raise RuntimeError(f"input_shape[{n}] 维数 {len(user[n])} 与模型 {dims} 不一致")
                for d, s in zip(dims, user[n], strict=True):
                    if isinstance(d, int) and d != s:
                        raise RuntimeError(
                            f"input_shape[{n}]={user[n]} 与模型静态维度 {dims} 不一致"
                        )
                dims = list(user[n])
            if o.get("reshape_batch") and dims:
                dims[0] = o["reshape_batch"]
            if any(not isinstance(d, int) for d in dims):
                raise RuntimeError(
                    f"输入 {n} 含动态维度 {orig[n]}，必须通过 options.input_shape 给出固定形状"
                )
            shapes[n] = [int(d) for d in dims]
            if shapes[n] != orig[n]:
                reshape[n] = shapes[n]
        want = o["input_name"]
        cands = [n for n in names if len(shapes[n]) == 4 and shapes[n][1] == 3]
        image = (
            want
            if want in shapes
            else (cands[0] if len(cands) == 1 or (cands and not want) else None)
        )
        if want and want not in shapes:
            raise RuntimeError(f"input_name {want!r} 不在模型输入 {names} 中")
        hw = [shapes[image][2], shapes[image][3]] if image else None
        dtypes = {i.name: _to_np_dtype(i.type.tensor_type.elem_type) for i in ins}
        return {
            "shapes": shapes, "reshape": reshape, "image_input": image, "hw": hw, "dtypes": dtypes,
        }  # fmt: skip

    @staticmethod
    def _baked(o) -> tuple[np.ndarray, np.ndarray] | None:
        if o.get("mean_values") is None and o.get("scale_values") is None:
            return None
        mean = np.asarray(o.get("mean_values") or [0.0], np.float32).reshape(1, -1, 1, 1)
        scale = np.asarray(o.get("scale_values") or [1.0], np.float32).reshape(1, -1, 1, 1)
        return mean, scale

    def _one_feed(self, plan, o):
        return self._build_feeds(plan, o, [], 1, False)[1][0]

    def _build_feeds(self, plan, o, images, n, is_ptq):
        """返回 (给 ORT 的 feeds, 给 IR 的 feeds)。烘入 mean/scale 时 IR 吃“原始”输入。"""
        shapes, dtypes, img = plan["shapes"], plan["dtypes"], plan["image_input"]
        baked = self._baked(o)
        feeds_f: list[dict[str, np.ndarray]] = []
        use_img = img is not None and images
        if n == 0:
            return [], []
        count = min(n, len(images)) if use_img else n
        rng = np.random.default_rng(o["shuffle_seed"] & 0xFFFFFFFF)
        for i in range(count):
            feed: dict[str, np.ndarray] = {}
            for name, shp in shapes.items():
                dt = dtypes[name]
                if name == img and use_img:
                    a = preprocess_image(images[i], plan["hw"][0], plan["hw"][1], o["preprocess"])
                    feed[name] = np.repeat(a, shp[0], axis=0) if shp[0] > 1 else a
                elif np.issubdtype(dt, np.floating):
                    feed[name] = (
                        rng.standard_normal(shp).astype(dt)
                        if name == img or img is None
                        else np.zeros(shp, dt)
                    )
                else:
                    feed[name] = np.zeros(shp, dt)
            feeds_f.append(feed)
        feeds_ir = []
        for f in feeds_f:
            g = dict(f)
            if baked is not None and img is not None:
                g[img] = (g[img] * baked[1] + baked[0]).astype(np.float32)
            feeds_ir.append(g)
        return feeds_f, feeds_ir

    @staticmethod
    def _compile(path: str, device: str = "CPU"):
        core = oc.core_cls()()
        return core, core.compile_model(core.read_model(path), device)

    @staticmethod
    def _infer(compiled, feed) -> dict[str, np.ndarray]:
        res = compiled(feed)
        out: dict[str, np.ndarray] = {}
        for i, port in enumerate(compiled.outputs):
            try:
                nm = port.get_any_name()
            except Exception:  # noqa: BLE001
                nm = f"output_{i}"
            out[nm] = np.asarray(res[port])
        return out

    def _device_check(self, xml: Path, feed) -> dict[str, Any]:
        t0 = time.perf_counter()
        core, compiled = self._compile(str(xml))
        t1 = time.perf_counter()
        out = self._infer(compiled, feed)
        t2 = time.perf_counter()
        finite = all(
            np.isfinite(v).all() for v in out.values() if np.issubdtype(v.dtype, np.floating)
        )
        if not finite:
            raise RuntimeError("device_check: IR 在 CPU 上的输出含 NaN/Inf")
        return {
            "device": "CPU",
            "device_name": self._cpu_name(core),
            "ok": True,
            "compile_ms": round((t1 - t0) * 1000, 2),
            "first_infer_ms": round((t2 - t1) * 1000, 2),
            "outputs": {k: list(v.shape) for k, v in out.items()},
        }

    @staticmethod
    def _cpu_name(core) -> str | None:
        try:
            return str(core.get_property("CPU", "FULL_DEVICE_NAME"))
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _ir_stats(model) -> dict[str, Any]:
        types: dict[str, int] = {}
        consts: dict[str, int] = {}
        for op in model.get_ops():
            t = op.get_type_name()
            types[t] = types.get(t, 0) + 1
            if t == "Constant":
                et = re.sub(r"^<Type: '(.*)'>$", r"\1", str(op.get_output_element_type(0)))
                consts[et] = consts.get(et, 0) + 1
        names = []
        for i, port in enumerate(model.outputs):
            try:
                names.append(port.get_any_name())
            except Exception:  # noqa: BLE001
                names.append(f"output_{i}")
        i8 = sum(v for k, v in consts.items() if any(s in k.lower() for s in ("i8", "u8", "int8")))
        return {
            "total_ops": sum(types.values()),
            "fake_quantize": types.get("FakeQuantize", 0),
            "int8_constants": i8,
            "op_types": dict(sorted(types.items())),
            "constant_dtypes": dict(sorted(consts.items())),
            "output_names": names,
        }

    def _parity(self, ctx, check, onnx_path, xml, feeds_f, feeds_ir) -> dict[str, Any]:
        if not feeds_f:
            return {"images": 0, "source": None, "outputs": {}, "overall": None, "warnings": []}
        from ..layer_report import new_session

        sess = new_session(onnx_path)
        onames = [x.name for x in sess.get_outputs()]
        _core, compiled = self._compile(str(xml))
        stats = {k: TensorStats() for k in onames}
        match_by = "name"
        for ff, fi in zip(feeds_f, feeds_ir, strict=True):
            check()
            ref = sess.run(onames, ff)
            got = self._infer(compiled, fi)
            if set(onames) <= set(got):
                vals = [got[k] for k in onames]
            else:
                match_by = "index"
                vals = list(got.values())
                if len(vals) != len(onames):
                    raise RuntimeError(f"输出个数不一致: ONNX {onames} vs IR {list(got)}")
            for k, a, b in zip(onames, ref, vals, strict=True):
                if np.issubdtype(a.dtype, np.floating):
                    stats[k].update(a, b.reshape(a.shape) if b.size == a.size else b)
        outputs, warns = {}, []
        for k, st in stats.items():
            if st.n == 0:
                continue
            r = st.result()
            outputs[k] = r
            if (
                r["has_nan"]
                or r["cosine"] < COSINE_WARN
                or (r["sqnr_db"] is not None and r["sqnr_db"] < SQNR_WARN_DB)
            ):
                warns.append(
                    {
                        "code": "parity_low",
                        "severity": "warn",
                        "message": f"输出 {k} 与浮点差异较大 (cosine={r['cosine']:.4f}, "
                        f"sqnr={r['sqnr_db']}, nan={r['has_nan']})",
                    }
                )
        sq = [r["sqnr_db"] for r in outputs.values() if r["sqnr_db"] is not None]
        overall = {
            "pass": not warns,
            "min_cosine": min((r["cosine"] for r in outputs.values()), default=None),
            "min_sqnr_db": min(sq) if sq else None,
            "thresholds": {"cosine_warn_below": COSINE_WARN, "sqnr_db_warn_below": SQNR_WARN_DB},
        }
        return {
            "images": len(feeds_f),
            "source": "calibration_images" if ctx.calibration_dir else "seeded_random",
            "output_match_by": match_by,
            "outputs": outputs,
            "overall": overall,
            "warnings": warns,
        }

    def _benchmark(self, ctx, check, o, plan, xml, feeds_f, feeds_ir) -> dict[str, Any]:
        feed = feeds_ir[0] if feeds_ir else self._one_feed(plan, o)
        n = o["benchmark_runs"]
        float_model = oc.read_model(str(ctx.model_path))
        if plan["reshape"]:
            oc.reshape(float_model, plan["reshape"])
        core = oc.core_cls()()

        def timeit(model) -> dict[str, Any]:
            c = core.compile_model(model, "CPU")
            for _ in range(5):
                c(feed)
            ts = []
            for _ in range(n):
                check()
                t = time.perf_counter()
                c(feed)
                ts.append((time.perf_counter() - t) * 1000)
            ts.sort()
            return {
                "median_ms": round(statistics.median(ts), 3),
                "p90_ms": round(ts[min(len(ts) - 1, int(len(ts) * 0.9))], 3),
            }

        fl = timeit(float_model)
        q = timeit(core.read_model(str(xml)))
        return {
            "indicative_only": True,
            "note": BENCH_NOTE,
            "device": "CPU",
            "device_name": self._cpu_name(core),
            "runs": n,
            "warmup": 5,
            "float_fp32_onnx": fl,
            "int8_ir": q,
            "speedup_median": round(fl["median_ms"] / q["median_ms"], 3)
            if q["median_ms"]
            else None,
        }
