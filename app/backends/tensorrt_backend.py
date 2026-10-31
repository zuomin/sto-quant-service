"""TensorRT 后端：tensorrt_build（trtexec）与 tensorrt_ptq（Python API 隐式 INT8 校准）。

!!! 状态：代码完整，只用假的 trtexec / 假的 tensorrt 模块测过，**从未在真实 TensorRT/GPU 上运行**。
所有 trtexec 参数名、输出格式、`--exportOutput`/`--exportLayerInfo` 的 JSON 形状
都来自对 8.6 的记忆。
真机验证步骤见 docs/TENSORRT_TESTING.md。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import trt_parse as tp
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

BUILD = "tensorrt_build"
PTQ = "tensorrt_ptq"

COSINE_WARN = 0.98
SQNR_WARN_DB = 10.0
BENCH_NOTE = (
    "仅供参考：单卡、单流、--noDataTransfers（不含 H2D/D2H）、未锁频，"
    "不同 GPU/驱动/负载下差异很大，不是性能承诺"
)
SMOKE_NOTE = "未在真实 GPU 上验证"

PRECISIONS = ("fp32", "fp16", "int8", "best")
INT8_MODES = ("auto", "explicit_qdq", "calib_cache")
CALIB_ALGOS = ("entropy2", "minmax", "entropy", "legacy")
LAYER_DTYPES = ("fp32", "fp16", "int8")

COMMON_KEYS = {
    "min_shape", "opt_shape", "max_shape", "input_name", "workspace_mib", "timing_cache",
    "builder_optimization_level", "export_layer_info", "verbose", "benchmark",
    "benchmark_iterations", "benchmark_warmup_ms", "benchmark_duration_s", "parity_images",
    "shuffle_seed", "preprocess", "fp16_fallback", "calibration_cache_job_id",
}  # fmt: skip
BUILD_KEYS = COMMON_KEYS | {
    "precision", "int8_mode", "precision_constraints", "layer_precisions", "layer_output_types",
    "sparsity", "extra_trtexec_args",
}  # fmt: skip
PTQ_KEYS = COMMON_KEYS | {"calibration_algorithm", "batch_size", "max_images"}

# extra_trtexec_args 白名单：只放“不涉及路径、不改变服务控制的产物/IO”的构建期参数。
# 值只允许 [A-Za-z0-9_.:,+*-]；--saveEngine/--onnx/--calib/--loadEngine 等不在表内的一律拒绝。
EXTRA_ALLOWED_FLAGS = {
    "--noTF32": False,
    "--refit": False,
    "--maxAuxStreams": True,
    "--avgTiming": True,
    "--tacticSources": True,
    "--hardwareCompatibilityLevel": True,
    "--versionCompatible": False,
    "--inputIOFormats": True,
    "--outputIOFormats": True,
    "--noBuilderCache": False,
}
_EXTRA_VALUE_RE = re.compile(r"^[A-Za-z0-9_.:,+*\-]{1,200}$")
_NAME_BAD = re.compile(r"[,\s]")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SHAPE_DESC = "优化 profile 形状：正整数列表（单输入，配合 input_name）或 {输入名: 正整数列表}；"
_LAYER_MAP = {
    "type": "object",
    "minProperties": 1,
    "additionalProperties": {"type": "string", "enum": list(LAYER_DTYPES)},
}
_COMMON_PROPS = {
    "min_shape": S.shape(_SHAPE_DESC + "min/opt/max 必须同时提供"),
    "opt_shape": S.shape(_SHAPE_DESC + "min/opt/max 必须同时提供"),
    "max_shape": S.shape(_SHAPE_DESC + "min/opt/max 必须同时提供"),
    "input_name": S.string("单输入简写形状时对应的输入名"),
    "workspace_mib": S.integer("构建工作区上限（MiB）", 4096, 16, 1048576),
    "timing_cache": S.boolean("使用/保存 timing cache", True),
    "builder_optimization_level": S.integer("构建优化级别（缺省用 TensorRT 默认）", None, 0, 5),
    "export_layer_info": S.boolean("导出逐层信息（层精度/融合）", True),
    "verbose": S.boolean("trtexec --verbose", False),
    "benchmark": S.boolean("构建后粗略测速（仅供参考）", True),
    "benchmark_iterations": S.integer("测速迭代次数", 200, 1, 100000),
    "benchmark_warmup_ms": S.integer("测速预热毫秒", 500, 0, 60000),
    "benchmark_duration_s": S.integer("测速最短时长（秒）", 3, 0, 600),
    "parity_images": S.integer("ONNX vs 引擎输出对比的图片数（0=跳过）", 4, 0, 64),
    "shuffle_seed": S.integer("图片打乱种子（确定性）", 0, -(2**31), 2**31),
    "fp16_fallback": S.boolean("INT8 构建时允许回退 FP16", True),
    "preprocess": S.PREPROCESS,
    "calibration_cache_job_id": S.string(
        "复用某个已成功 tensorrt_ptq 任务的校准缓存（任务 id）", pattern=_JOB_ID_RE.pattern
    ),
}
OPTIONS_SCHEMAS = {
    BUILD: S.obj(
        {
            **_COMMON_PROPS,
            "precision": S.enum("构建精度", PRECISIONS, "fp16"),
            "int8_mode": S.enum(
                "INT8 方式（仅 precision=int8/best）：auto 自动判断，explicit_qdq 显式 QDQ 模型，"
                "calib_cache 使用 calibration_cache_job_id 的校准缓存",
                INT8_MODES,
                "auto",
            ),
            "precision_constraints": S.enum(
                "逐层精度约束（layer_precisions/layer_output_types 需要 obey 或 prefer）",
                ("none", "obey", "prefer"),
                "none",
            ),
            "layer_precisions": _LAYER_MAP | {"description": "{层名: fp32|fp16|int8}"},
            "layer_output_types": _LAYER_MAP | {"description": "{层名: fp32|fp16|int8}"},
            "sparsity": S.enum("结构化稀疏", ("disable", "enable", "force"), "disable"),
            "extra_trtexec_args": S.str_list(
                "额外 trtexec 参数（白名单：" + ", ".join(sorted(EXTRA_ALLOWED_FLAGS)) + "）", []
            ),
        },
        "tensorrt_build 的 options（均可省略）",
    ),
    PTQ: S.obj(
        {
            **_COMMON_PROPS,
            "calibration_algorithm": S.enum("INT8 校准算法", CALIB_ALGOS, "entropy2"),
            "batch_size": S.integer("校准 batch（缺省按 profile/模型推断）", None, 1, 1024),
            "max_images": S.integer("最多使用的校准图片数", 500, 1, 100000),
        },
        "tensorrt_ptq 的 options（均可省略）",
    ),
}
_UNVERIFIED = (
    "未在真实 TensorRT/GPU 上验证（仅用假 trtexec / 假 tensorrt 模块测试），"
    "见 docs/TENSORRT_TESTING.md"
)
JOB_TYPE_DOCS = {
    BUILD: {
        "description": "trtexec 构建 TensorRT 引擎：FP32/FP16/显式 QDQ INT8/校准缓存 INT8，"
        "支持动态形状、粗略测速、输出对比与逐层信息。calibration_id 可选（用于输出对比）。",
        "verification": _UNVERIFIED,
        "requires_calibration": False,
    },
    PTQ: {
        "description": "TensorRT Python API 隐式 INT8 校准（子进程 worker），输出引擎与校准缓存。"
        "必须提供 calibration_id。",
        "verification": _UNVERIFIED,
        "requires_calibration": True,
    },
}


# ---------------------------------------------------------------- 小工具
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


def _dims(v, key) -> list[int]:
    if (
        not isinstance(v, list)
        or not v
        or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in v)
    ):
        raise OptionsError(f"{key} 必须是正整数列表")
    return list(v)


def _shape_option(options, key):
    v = options.get(key)
    if v is None:
        return None
    if isinstance(v, dict):
        if not v:
            raise OptionsError(f"{key} 不能为空对象")
        return {str(k): _dims(x, f"{key}[{k}]") for k, x in v.items()}
    return _dims(v, key)  # 单输入简写：[1,3,640,640]（配合 input_name）


def _layer_map(options, key) -> dict[str, str] | None:
    v = options.get(key)
    if v is None:
        return None
    if not isinstance(v, dict) or not v:
        raise OptionsError(f"{key} 必须是非空对象 {{层名: fp32|fp16|int8}}")
    out = {}
    for name, dt in v.items():
        if not isinstance(name, str) or not name or _NAME_BAD.search(name):
            raise OptionsError(f"{key} 的层名不能为空/含逗号或空白: {name!r}")
        if dt not in LAYER_DTYPES:
            raise OptionsError(f"{key}[{name}] 必须是 {list(LAYER_DTYPES)} 之一")
        out[name] = dt
    return out


def _extra_args(options) -> list[str]:
    v = options.get("extra_trtexec_args")
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise OptionsError('extra_trtexec_args 必须是字符串列表（如 ["--noTF32"]）')
    for a in v:
        flag, eq, val = a.partition("=")
        if flag not in EXTRA_ALLOWED_FLAGS:
            raise OptionsError(
                f"extra_trtexec_args 含不允许的参数 {a!r}；白名单: {sorted(EXTRA_ALLOWED_FLAGS)}"
                "（路径/产物类参数由服务控制，不可覆盖）"
            )
        if EXTRA_ALLOWED_FLAGS[flag]:
            if not eq or not _EXTRA_VALUE_RE.match(val):
                raise OptionsError(f"{flag} 需要形如 {flag}=<值> 且值只含字母数字和 _.:,+*-")
        elif eq:
            raise OptionsError(f"{flag} 不接受值")
    return list(v)


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "unknown"


# ---------------------------------------------------------------- 环境探测
def version_from_root(root: str | Path) -> str | None:
    """从目录名（TensorRT-8.6.1.6）或 lib/libnvinfer.so.<ver> 取 TensorRT 版本。"""
    r = Path(root)
    m = re.search(r"TensorRT-(\d+(?:\.\d+){1,3})", r.name) or re.search(
        r"TensorRT-(\d+(?:\.\d+){1,3})", str(r)
    )
    if m:
        return m.group(1)
    try:
        vers = [
            p.name.split("libnvinfer.so.", 1)[1]
            for p in (r / "lib").glob("libnvinfer.so.*")
            if re.fullmatch(r"\d+(?:\.\d+)+", p.name.split("libnvinfer.so.", 1)[1])
        ]
        return max(vers, key=len) if vers else None
    except OSError:
        return None


def probe_gpus() -> list[dict[str, str]]:
    """nvidia-smi 查询，尽力而为；没有则返回 []。旧驱动不认识 compute_cap 时退回不带它的查询。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []

    def query(fields: str) -> list[list[str]] | None:
        try:
            out = subprocess.run(
                [exe, f"--query-gpu={fields}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception:  # noqa: BLE001
            return None
        if out.returncode != 0:
            return None
        return [[x.strip() for x in ln.split(",")] for ln in out.stdout.strip().splitlines()]

    rows = query("name,compute_cap,driver_version,memory.total")
    if rows is not None:
        return [
            {"name": p[0], "compute_cap": p[1], "driver_version": p[2], "memory_total": p[3]}
            for p in rows
            if len(p) >= 4
        ]
    rows = query("name,driver_version,memory.total") or []
    return [
        {"name": p[0], "compute_cap": "", "driver_version": p[1], "memory_total": p[2]}
        for p in rows
        if len(p) >= 3
    ]


def cuda_driver_api_version() -> str | None:
    """nvidia-smi 头部的 `CUDA Version: 12.4`（驱动支持的最高 CUDA 版本，不是 toolkit 版本）。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=10, check=False)
        m = re.search(r"CUDA Version:\s*([0-9.]+)", out.stdout)
        return m.group(1) if m else None
    except Exception:  # noqa: BLE001
        return None


def cuda_runtime_version() -> str | None:
    """`nvcc --version` 的 release 号（devel 镜像里才有；没有则 None）。"""
    exe = shutil.which("nvcc")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
        m = re.search(r"release\s+([0-9.]+)", out.stdout)
        return m.group(1) if m else None
    except Exception:  # noqa: BLE001
        return None


def trt_env(root: str | Path) -> dict[str, str]:
    r = Path(root)
    path = os.environ.get("PATH", "")
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    return {
        "PATH": f"{r / 'bin'}{os.pathsep}{path}" if path else str(r / "bin"),
        "LD_LIBRARY_PATH": f"{r / 'lib'}{os.pathsep}{ld}" if ld else str(r / "lib"),
    }


def portability_note(gpu: dict[str, str] | None, trt_version: str | None) -> dict[str, Any]:
    return {
        "warning": (
            "TensorRT 引擎不可移植：只能在与构建时相同的 GPU 架构（compute capability）、相同的 "
            "TensorRT 版本上加载；换卡/换版本请重新构建。"
        ),
        "must_match": [
            "GPU 架构（compute capability，如 8.6）",
            "TensorRT 主/次/补丁版本（含构建号时最好完全一致）",
            "CUDA 主版本（以及 cuDNN/cuBLAS 的兼容版本）",
            "构建时的优化 profile（动态形状范围）决定运行时可用的输入形状",
        ],
        "built_for": {
            "gpu_name": gpu.get("name") if gpu else None,
            "compute_cap": gpu.get("compute_cap") if gpu else None,
            "tensorrt_version": trt_version,
        },
    }


def _trim_log(lines: list[str], head: int = 100, tail: int = 1400) -> str:
    if len(lines) > head + tail:
        omitted = len(lines) - head - tail
        lines = [*lines[:head], f"... （省略 {omitted} 行）...", *lines[-tail:]]
    return "\n".join(lines) + "\n"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_shapes(m: dict[str, list[int]]) -> str:
    return ",".join(f"{k}:{'x'.join(map(str, v))}" for k, v in m.items())


def worker_cmd(spec_path: Path) -> list[str]:
    return [sys.executable, "-m", "app.backends.tensorrt_worker", str(spec_path)]


def _env_for_worker() -> dict[str, str]:
    root = str(Path(__file__).resolve().parents[2])
    old = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": root + (os.pathsep + old if old else "")}


class TensorRtBackend:
    name = "tensorrt"
    job_types = (BUILD, PTQ)
    requires_gpu = True

    def __init__(self, settings) -> None:
        self.settings = settings

    # ------------------------------------------------------------ 能力
    def capabilities(self) -> dict[str, Any]:
        from ..capabilities import tensorrt_info

        return tensorrt_info(self.settings.tensorrt_root)

    def options_schema(self, job_type: str) -> dict[str, Any]:
        return OPTIONS_SCHEMAS[job_type]

    def job_type_doc(self, job_type: str) -> dict[str, Any]:
        return JOB_TYPE_DOCS[job_type]

    # ------------------------------------------------------------ validate
    def validate(self, job_type: str, options: dict[str, Any]) -> dict[str, Any]:
        keys = BUILD_KEYS if job_type == BUILD else PTQ_KEYS
        unknown = sorted(set(options) - keys)
        if unknown:
            raise OptionsError(f"未知选项 {unknown}，支持: {sorted(keys)}")
        r: dict[str, Any] = {}
        shapes = {k: _shape_option(options, k) for k in ("min_shape", "opt_shape", "max_shape")}
        given = [k for k, v in shapes.items() if v is not None]
        if given and len(given) != 3:
            raise OptionsError("min_shape / opt_shape / max_shape 必须同时提供")
        r.update(shapes)
        name = options.get("input_name")
        if name is not None and (not isinstance(name, str) or not name):
            raise OptionsError("input_name 必须是非空字符串")
        r["input_name"] = name
        if given:
            kinds = {isinstance(v, dict) for v in shapes.values()}
            if len(kinds) != 1:
                raise OptionsError("min/opt/max_shape 必须同为对象形式或同为列表形式")
            if isinstance(shapes["opt_shape"], dict):
                ks = [set(v) for v in shapes.values()]
                if not (ks[0] == ks[1] == ks[2]):
                    raise OptionsError("min/opt/max_shape 的输入名集合必须一致")
                for n in shapes["opt_shape"]:
                    lo, op, hi = (shapes[k][n] for k in ("min_shape", "opt_shape", "max_shape"))
                    self._check_profile(n, lo, op, hi)
            else:
                self._check_profile(
                    name or "(单输入)",
                    shapes["min_shape"],
                    shapes["opt_shape"],
                    shapes["max_shape"],
                )
        r["workspace_mib"] = _int(options, "workspace_mib", 4096, 16, 1048576)
        r["timing_cache"] = _bool(options, "timing_cache", True)
        lvl = options.get("builder_optimization_level")
        r["builder_optimization_level"] = (
            None if lvl is None else _int(options, "builder_optimization_level", lvl, 0, 5)
        )
        r["export_layer_info"] = _bool(options, "export_layer_info", True)
        r["verbose"] = _bool(options, "verbose", False)
        r["benchmark"] = _bool(options, "benchmark", True)
        r["benchmark_iterations"] = _int(options, "benchmark_iterations", 200, 1, 100000)
        r["benchmark_warmup_ms"] = _int(options, "benchmark_warmup_ms", 500, 0, 60000)
        r["benchmark_duration_s"] = _int(options, "benchmark_duration_s", 3, 0, 600)
        r["parity_images"] = _int(options, "parity_images", 4, 0, 64)
        r["shuffle_seed"] = _int(options, "shuffle_seed", 0, -(2**31), 2**31)
        r["fp16_fallback"] = _bool(options, "fp16_fallback", True)
        try:
            r["preprocess"] = normalize_preprocess(options.get("preprocess"))
        except PreprocessError as e:
            raise OptionsError(f"preprocess: {e}") from e
        cj = options.get("calibration_cache_job_id")
        if cj is not None and (not isinstance(cj, str) or not _JOB_ID_RE.match(cj)):
            raise OptionsError("calibration_cache_job_id 必须是任务 id（字母数字/-/_）")
        r["calibration_cache_job_id"] = cj
        if job_type == BUILD:
            self._validate_build(options, r)
        else:
            self._validate_ptq(options, r)
        return r

    @staticmethod
    def _check_profile(name, lo, op, hi) -> None:
        if not (len(lo) == len(op) == len(hi)):
            raise OptionsError(f"{name}: min/opt/max 维数必须一致")
        for i, (a, b, c) in enumerate(zip(lo, op, hi, strict=True)):
            if not a <= b <= c:
                raise OptionsError(f"{name}: 第 {i} 维必须满足 min <= opt <= max（{a},{b},{c}）")

    @staticmethod
    def _validate_build(options, r) -> None:
        r["precision"] = _enum(options, "precision", "fp16", PRECISIONS)
        r["int8_mode"] = _enum(options, "int8_mode", "auto", INT8_MODES)
        int8_family = r["precision"] in ("int8", "best")
        if not int8_family and (r["int8_mode"] != "auto" or r["calibration_cache_job_id"]):
            raise OptionsError(
                "int8_mode / calibration_cache_job_id 只在 precision 为 int8 或 best 时有意义"
            )
        if r["int8_mode"] == "calib_cache" and not r["calibration_cache_job_id"]:
            raise OptionsError("int8_mode=calib_cache 需要 calibration_cache_job_id")
        if r["int8_mode"] == "explicit_qdq" and r["calibration_cache_job_id"]:
            raise OptionsError(
                "explicit_qdq 与 calibration_cache_job_id 互斥（显式量化忽略校准缓存）"
            )
        r["precision_constraints"] = _enum(
            options, "precision_constraints", "none", ("none", "obey", "prefer")
        )
        r["layer_precisions"] = _layer_map(options, "layer_precisions")
        r["layer_output_types"] = _layer_map(options, "layer_output_types")
        if (r["layer_precisions"] or r["layer_output_types"]) and (
            r["precision_constraints"] == "none"
        ):
            raise OptionsError(
                "layer_precisions / layer_output_types 需要 precision_constraints 为 obey 或 prefer"
                "（否则 TensorRT 会忽略它们）"
            )
        r["sparsity"] = _enum(options, "sparsity", "disable", ("disable", "enable", "force"))
        r["extra_trtexec_args"] = _extra_args(options)

    @staticmethod
    def _validate_ptq(options, r) -> None:
        r["calibration_algorithm"] = _enum(
            options, "calibration_algorithm", "entropy2", CALIB_ALGOS
        )
        bs = options.get("batch_size")
        r["batch_size"] = None if bs is None else _int(options, "batch_size", bs, 1, 1024)
        r["max_images"] = _int(options, "max_images", 500, 1, 100000)

    # ----------------------------------------------------------------- run
    def run(self, ctx: JobContext) -> JobResult:
        import onnx

        o = ctx.options
        is_ptq = ctx.job_type == PTQ
        settings = self.settings

        def check() -> None:
            if ctx.is_cancelled():
                raise JobTimeout() if ctx.timed_out else JobCancelled()

        root = Path(settings.tensorrt_root)
        trtexec = root / "bin" / "trtexec"
        ctx.log("[1/6] 预检")
        if not (trtexec.is_file() and os.access(trtexec, os.X_OK)):
            raise RuntimeError(
                f"找不到可执行的 trtexec: {trtexec}"
                f"（请检查 QS_TENSORRT_ROOT={settings.tensorrt_root}）"
            )
        gpus = probe_gpus()
        if not gpus and not getattr(settings, "skip_gpu_check", False):
            raise RuntimeError("没有可用的 GPU（nvidia-smi 不存在或未列出任何 GPU）")
        gpu = gpus[0] if gpus else None
        ver = version_from_root(root)
        env = trt_env(root)
        check()

        model = onnx.load(str(ctx.model_path))
        plan = self._plan(model, o)
        ctx.log(f"输入形状 {plan['run_shapes']}，动态输入 {plan['dynamic']}")
        has_qdq = any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in model.graph.node)
        all_images: list[Path] = []
        if ctx.calibration_dir is not None and ctx.calibration_dir.is_dir():
            all_images = list_images(ctx.calibration_dir)
        cache_file = self._resolve_cache(o)
        if is_ptq and not all_images and cache_file is None:
            raise RuntimeError(
                "tensorrt_ptq 需要 calibration_id（校准集有图片），或 calibration_cache_job_id "
                "复用已有校准缓存"
            )
        if is_ptq and plan["image_input"] is None and cache_file is None:
            raise RuntimeError(
                "tensorrt_ptq 需要一个 4 维 3 通道的图像输入（可用 input_name 指定）"
            )

        # ---- 阶段 2：构建
        build_lines: list[str] = []
        t0 = time.monotonic()
        timing_path = self._timing_cache_path(o, gpu, ver)
        engine = ctx.artifacts_dir / "model.engine"
        extra_report: dict[str, Any] = {}
        if is_ptq:
            ctx.log("[2/6] TensorRT Python API 构建 INT8 引擎（子进程，可取消）")
            wres = self._run_ptq_worker(
                ctx, o, plan, all_images, cache_file, engine, timing_path, build_lines
            )
            extra_report["worker"] = {k: v for k, v in wres.items() if k != "ok"}
            int8_mode, cmd = "implicit_calibration", None
        else:
            int8_mode = self._resolve_int8_mode(o, has_qdq, cache_file)
            cmd = self._build_cmd(trtexec, ctx, o, plan, int8_mode, cache_file, engine, timing_path)
            ctx.log("[2/6] trtexec 构建引擎（可取消）")
            rc = ctx.run_subprocess(cmd, env=env, capture=build_lines)
            text = "\n".join(build_lines)
            parsed = tp.parse_trtexec_output(text)
            if rc != 0 or parsed.get("passed") is False or not engine.exists():
                hints = [h["message"] for h in tp.translate_hints(text) if h["severity"] == "error"]
                msg = f"trtexec 构建失败 (rc={rc}): {tp.failure_message(text, parsed)}"
                raise RuntimeError(msg + (" 提示: " + "；".join(hints) if hints else ""))
        build_s = round(time.monotonic() - t0, 2)
        if not engine.exists() or engine.stat().st_size == 0:
            raise RuntimeError("构建未产生 model.engine")
        (ctx.artifacts_dir / "build.log").write_text(_trim_log(build_lines), "utf-8")
        hints = tp.translate_hints("\n".join(build_lines))
        check()

        # ---- 阶段 3：layer info
        layers = None
        if o["export_layer_info"]:
            lp = ctx.artifacts_dir / "layers.json"
            if lp.exists():
                try:
                    layers = tp.summarize_layer_info(json.loads(lp.read_text("utf-8")))
                except Exception as e:  # noqa: BLE001
                    layers = {"available": False, "reason": f"layers.json 解析失败: {e}"}
            else:
                layers = {"available": False, "reason": "未产生 layers.json（best-effort）"}
        check()

        # ---- 阶段 4：benchmark
        ctx.log("[3/6] 层信息；[4/6] 基准")
        bench = None
        if o["benchmark"]:
            bench = self._benchmark(ctx, trtexec, env, o, plan, engine)
            (ctx.artifacts_dir / "benchmark.json").write_text(
                json.dumps(bench, indent=2, ensure_ascii=False), "utf-8"
            )
        check()

        # ---- 阶段 5：parity
        ctx.log("[5/6] parity：TensorRT 引擎 vs ORT 浮点")
        parity = self._parity(ctx, check, trtexec, env, o, plan, engine, all_images)
        check()

        # ---- 阶段 6：报告
        ctx.log("[6/6] 报告")
        warnings = [
            {"code": h["code"], "severity": h["severity"], "message": h["message"]} for h in hints
        ]
        if parity.get("available") and parity.get("warnings"):
            warnings.extend(parity["warnings"])
        report: dict[str, Any] = {
            "schema": 1,
            "job_type": ctx.job_type,
            "verification": SMOKE_NOTE,
            "options": o,
            "tensorrt": {
                "root": str(root),
                "version_from_root": ver,
                "trtexec": str(trtexec),
                "trtexec_version": tp.parse_version("\n".join(build_lines)),
                "python_version": extra_report.get("worker", {}).get("tensorrt_version"),
            },
            "environment": {
                "gpu": gpu,
                "gpus": gpus,
                "cuda_driver_api_version": cuda_driver_api_version(),
                "cuda_toolkit_version": cuda_runtime_version(),
            },
            "input": {
                "run_shapes": plan["run_shapes"],
                "dynamic_inputs": plan["dynamic"],
                "image_input": plan["image_input"],
                "has_qdq": has_qdq,
            },
            "build": {
                "int8_mode": int8_mode if o.get("precision", "int8") in ("int8", "best") else None,
                "command": [str(c) for c in cmd] if cmd else None,
                "seconds": build_s,
                "timing_cache": str(timing_path) if timing_path else None,
                "hints": hints,
                **extra_report,
            },
            "engine": {
                "file": "model.engine",
                "bytes": engine.stat().st_size,
                "sha256": _sha256(engine),
                "portability": portability_note(gpu, ver),
            },
            "layers": layers,
            "benchmark": bench,
            "parity": parity,
            "warnings": warnings,
        }
        if is_ptq:
            report["calibration"] = {
                "algorithm": o["calibration_algorithm"],
                "available_images": len(all_images),
                "max_images": o["max_images"],
                "cache_reused_from_job": o["calibration_cache_job_id"],
                "shuffle_seed": o["shuffle_seed"],
            }
        (ctx.artifacts_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False), "utf-8"
        )
        ctx.log("完成")
        arts = sorted(p.name for p in ctx.artifacts_dir.iterdir() if p.is_file())
        return JobResult(
            summary={
                "tensorrt_version": ver,
                "engine_bytes": report["engine"]["bytes"],
                "engine_sha256": report["engine"]["sha256"],
                "gpu": gpu.get("name") if gpu else None,
                "int8_mode": report["build"]["int8_mode"],
                "latency_median_ms": ((bench or {}).get("gpu_compute") or {}).get("median_ms"),
                "throughput_qps": (bench or {}).get("throughput_qps"),
                "parity": (parity or {}).get("overall"),
                "warnings": [w["code"] for w in warnings],
                "artifacts": arts,
                "verification": SMOKE_NOTE,
            }
        )

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _plan(model, o) -> dict[str, Any]:
        """解析输入、校验 min/opt/max 与 ONNX 的一致性。返回运行形状（动态取 opt）。"""
        from .. import onnx_tools as ot

        ins = ot.graph_inputs(model)
        if not ins:
            raise RuntimeError("模型没有输入")
        names = [i.name for i in ins]
        orig = {i.name: ot.dim_list(i) for i in ins}
        prof: dict[str, dict[str, list[int]]] = {}
        raw = {k: o.get(k) for k in ("min_shape", "opt_shape", "max_shape")}
        if raw["opt_shape"] is not None:
            if isinstance(raw["opt_shape"], dict):
                for k, v in raw.items():
                    for n, dims in v.items():
                        prof.setdefault(n, {})[k] = dims
            else:
                tgt = o.get("input_name") or (names[0] if len(names) == 1 else None)
                if tgt is None:
                    raise RuntimeError(
                        f"模型有多个输入 {names}，min/opt/max_shape 请用 {{输入名: 形状}} 形式"
                    )
                for k, v in raw.items():
                    prof.setdefault(tgt, {})[k] = v
        bad = sorted(set(prof) - set(names))
        if bad:
            raise RuntimeError(f"shape 选项中的输入 {bad} 不在模型输入 {names} 中")
        if o.get("input_name") and o["input_name"] not in names:
            raise RuntimeError(f"input_name {o['input_name']!r} 不在模型输入 {names} 中")
        dynamic, run_shapes = [], {}
        for n in names:
            dims = orig[n]
            is_dyn = any(not isinstance(d, int) or d <= 0 for d in dims)
            p = prof.get(n)
            if p:
                for k in ("min_shape", "opt_shape", "max_shape"):
                    if len(p[k]) != len(dims):
                        raise RuntimeError(f"{k}[{n}] 维数 {len(p[k])} 与模型 {dims} 不一致")
                    for d, s in zip(dims, p[k], strict=True):
                        if isinstance(d, int) and d > 0 and d != s:
                            raise RuntimeError(f"{k}[{n}]={p[k]} 与模型静态维度 {dims} 不一致")
            if is_dyn:
                if not p:
                    raise RuntimeError(
                        f"输入 {n} 含动态维度 {dims}：请设置 min_shape/opt_shape/max_shape "
                        f'（例如 {{"{n}": [1,3,640,640]}}）'
                    )
                dynamic.append(n)
                run_shapes[n] = list(p["opt_shape"])
            else:
                run_shapes[n] = [int(d) for d in dims]
        want = o.get("input_name")
        cands = [n for n in names if len(run_shapes[n]) == 4 and run_shapes[n][1] == 3]
        image = want or (cands[0] if len(cands) == 1 or (cands and not want) else None)
        dtypes = {}
        for i in ins:
            try:
                from onnx import helper

                dtypes[i.name] = np.dtype(
                    helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type)
                ).name
            except Exception:  # noqa: BLE001
                dtypes[i.name] = "float32"
        profile = {n: prof[n] for n in names if n in prof}
        return {
            "names": names,
            "run_shapes": run_shapes,
            "dynamic": dynamic,
            "profile": profile,
            "image_input": image,
            "dtypes": dtypes,
        }

    def _resolve_cache(self, o) -> Path | None:
        jid = o.get("calibration_cache_job_id")
        if not jid:
            return None
        p = self.settings.data_dir / "jobs" / jid / "artifacts" / "calibration.cache"
        if not p.is_file():
            raise RuntimeError(f"calibration_cache_job_id={jid} 没有 calibration.cache 产物")
        return p

    @staticmethod
    def _resolve_int8_mode(o, has_qdq: bool, cache_file: Path | None) -> str:
        if o["precision"] not in ("int8", "best"):
            return "none"
        mode = o["int8_mode"]
        if mode == "auto":
            if has_qdq:
                return "explicit_qdq"
            if cache_file is not None:
                return "calib_cache"
            raise RuntimeError(
                f"precision={o['precision']} 但模型不含 Q/DQ 节点：请提供 QDQ 模型（例如由 "
                "onnx_qdq_ptq 任务产生），或改用任务类型 tensorrt_ptq 做 INT8 校准，"
                "或提供 calibration_cache_job_id 复用校准缓存"
            )
        if mode == "explicit_qdq" and not has_qdq:
            raise RuntimeError(
                "int8_mode=explicit_qdq 但模型不含 Q/DQ 节点：请先用 onnx_qdq_ptq 生成 QDQ 模型，"
                "或使用 tensorrt_ptq"
            )
        return mode

    def _timing_cache_path(self, o, gpu, ver) -> Path | None:
        if not o["timing_cache"]:
            return None
        d = self.settings.data_dir / "timing_cache"
        d.mkdir(parents=True, exist_ok=True)
        gslug = slugify(gpu["name"]) if gpu else "unknown-gpu"
        return d / f"{gslug}-trt{ver or 'unknown'}.cache"

    @staticmethod
    def _build_cmd(trtexec, ctx, o, plan, int8_mode, cache_file, engine, timing_path) -> list[str]:
        cmd = [str(trtexec), f"--onnx={ctx.model_path}", f"--saveEngine={engine}"]
        p = o["precision"]
        fb = ["--fp16"] if o["fp16_fallback"] else []
        if p == "fp16":
            cmd.append("--fp16")
        elif p == "int8":
            cmd += ["--int8", *fb]
        elif p == "best":
            cmd.append("--best")
        if int8_mode == "calib_cache":
            cmd.append(f"--calib={cache_file}")
        prof = plan["profile"]
        if prof:
            for flag, key in (
                ("--minShapes", "min_shape"),
                ("--optShapes", "opt_shape"),
                ("--maxShapes", "max_shape"),
            ):
                cmd.append(f"{flag}={_fmt_shapes({n: v[key] for n, v in prof.items()})}")
        cmd.append(f"--memPoolSize=workspace:{o['workspace_mib']}MiB")
        if timing_path is not None:
            cmd.append(f"--timingCacheFile={timing_path}")
        if o["builder_optimization_level"] is not None:
            cmd.append(f"--builderOptimizationLevel={o['builder_optimization_level']}")
        if o["precision_constraints"] != "none":
            cmd.append(f"--precisionConstraints={o['precision_constraints']}")
        for flag, key in (
            ("--layerPrecisions", "layer_precisions"),
            ("--layerOutputTypes", "layer_output_types"),
        ):
            if o[key]:
                cmd.append(f"{flag}={','.join(f'{k}:{v}' for k, v in o[key].items())}")
        if o["sparsity"] != "disable":
            cmd.append(f"--sparsity={o['sparsity']}")
        if o["export_layer_info"]:
            cmd += [
                "--profilingVerbosity=detailed",
                f"--exportLayerInfo={ctx.artifacts_dir / 'layers.json'}",
            ]
        if o["verbose"]:
            cmd.append("--verbose")
        cmd += o["extra_trtexec_args"]
        cmd.append("--skipInference")  # 推理/基准由单独的 --loadEngine 步骤完成
        return cmd

    def _run_ptq_worker(self, ctx, o, plan, all_images, cache_file, engine, timing_path, lines):
        cache_out = ctx.artifacts_dir / "calibration.cache"
        batch = o["batch_size"]
        image = plan["image_input"]
        hw = None
        if image:
            shp = plan["run_shapes"][image]
            hw = [shp[2], shp[3]]
            if batch is None:
                batch = shp[0]
            elif batch != shp[0]:
                raise RuntimeError(
                    f"batch_size={batch} 与输入 {image} 的 batch={shp[0]}（静态维度或 opt_shape）"
                    "不一致：隐式校准按 opt 形状喂数据"
                )
        images = select_images(all_images, o["max_images"], o["shuffle_seed"])
        extras = {
            n: {"shape": s, "dtype": plan["dtypes"].get(n, "float32")}
            for n, s in plan["run_shapes"].items()
            if n != image
        }
        spec = {
            "onnx": str(ctx.model_path),
            "engine": str(engine),
            "result": str(ctx.workdir / "worker_result.json"),
            "calibration_cache_out": str(cache_out),
            "calibration_cache_in": str(cache_file) if cache_file else None,
            "algorithm": o["calibration_algorithm"],
            "workspace_mib": o["workspace_mib"],
            "fp16_fallback": o["fp16_fallback"],
            "profile": plan["profile"],
            "dynamic": plan["dynamic"],
            "images": [] if cache_file else [str(p) for p in images],
            "image_input": image,
            "hw": hw,
            "batch": batch or 1,
            "extras": extras,
            "preprocess": o["preprocess"],
            "builder_optimization_level": o["builder_optimization_level"],
            "timing_cache": str(timing_path) if timing_path else None,
            "layers_out": str(ctx.artifacts_dir / "layers.json")
            if o["export_layer_info"]
            else None,
            "verbose": o["verbose"],
        }
        spec_path = ctx.workdir / "worker_spec.json"
        spec_path.write_text(json.dumps(spec), "utf-8")
        wenv = {**_env_for_worker(), **trt_env(self.settings.tensorrt_root)}
        rc = ctx.run_subprocess(worker_cmd(spec_path), env=wenv, capture=lines)
        res_path = Path(spec["result"])
        wres = json.loads(res_path.read_text("utf-8")) if res_path.exists() else {}
        if rc != 0 or not wres.get("ok"):
            raise RuntimeError(f"TensorRT 校准构建失败 (rc={rc}): {wres.get('error', '见日志')}")
        return wres

    def _shapes_arg(self, plan) -> list[str]:
        """--loadEngine 运行动态形状引擎时必须用 --shapes 给定实际形状（取 opt）。"""
        if not plan["dynamic"]:
            return []
        return [f"--shapes={_fmt_shapes({n: plan['run_shapes'][n] for n in plan['dynamic']})}"]

    def _benchmark(self, ctx, trtexec, env, o, plan, engine) -> dict[str, Any]:
        cmd = [
            str(trtexec),
            f"--loadEngine={engine}",
            f"--iterations={o['benchmark_iterations']}",
            f"--warmUp={o['benchmark_warmup_ms']}",
            f"--duration={o['benchmark_duration_s']}",
            "--noDataTransfers",
            "--useSpinWait",
            *self._shapes_arg(plan),
        ]
        lines: list[str] = []
        rc = ctx.run_subprocess(cmd, env=env, capture=lines)
        text = "\n".join(lines)
        parsed = tp.parse_trtexec_output(text)
        out: dict[str, Any] = {
            "indicative_only": True,
            "note": BENCH_NOTE,
            "verification": SMOKE_NOTE,
            "command": cmd,
            "returncode": rc,
            "ok": rc == 0 and parsed.get("passed") is not False,
        }
        for k in (
            "latency", "gpu_compute", "enqueue", "h2d", "d2h", "throughput_qps",
            "host_walltime_s", "engine_deserialize_seconds", "device",
        ):  # fmt: skip
            if k in parsed:
                out[k] = parsed[k]
        if not out["ok"]:
            out["error"] = tp.failure_message(text, parsed)
        elif "gpu_compute" not in parsed and "latency" not in parsed:
            out["ok"] = False
            out["error"] = "未能从 trtexec 输出中解析出延迟统计（格式未知）"
        return out

    # ------------------------------------------------------------- parity
    def _parity(self, ctx, check, trtexec, env, o, plan, engine, all_images) -> dict[str, Any]:
        n = o["parity_images"]
        if n == 0:
            return {"available": False, "reason": "parity_images=0（已关闭）"}
        try:
            from ..layer_report import new_session

            sess = new_session(ctx.model_path)
        except Exception as e:  # noqa: BLE001
            return {"available": False, "reason": f"ORT 无法加载浮点模型: {type(e).__name__}: {e}"}
        onames = [x.name for x in sess.get_outputs()]
        feeds = self._parity_feeds(o, plan, all_images, n)
        pdir = ctx.workdir / "parity"
        pdir.mkdir(exist_ok=True)
        stats = {k: TensorStats() for k in onames}
        match_by = "name"
        done = 0
        for i, feed in enumerate(feeds):
            check()
            cmd = [
                str(trtexec),
                f"--loadEngine={engine}",
                "--iterations=1",
                "--warmUp=0",
                "--duration=0",
                *self._shapes_arg(plan),
            ]
            files = []
            for name, arr in feed.items():
                f = pdir / f"in_{i}_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.bin"
                a = arr.astype(np.int32) if arr.dtype == np.int64 else arr
                f.write_bytes(np.ascontiguousarray(a).tobytes())
                files.append(f"{name}:{f}")
            out_json = pdir / f"out_{i}.json"
            cmd += [f"--loadInputs={','.join(files)}", f"--exportOutput={out_json}"]
            lines: list[str] = []
            rc = ctx.run_subprocess(cmd, env=env, capture=lines)
            if rc != 0 or not out_json.exists():
                return {
                    "available": False,
                    "reason": f"trtexec 推理失败或未导出输出 (rc={rc}): "
                    f"{tp.failure_message(chr(10).join(lines))}",
                    "command": cmd,
                }
            try:
                got = tp.parse_export_output(out_json.read_text("utf-8"))
            except tp.OutputFormatError as e:
                return {"available": False, "reason": f"无法解析 --exportOutput 的格式: {e}"}
            ref = sess.run(onames, feed)
            if set(onames) <= set(got):
                vals = [got[k] for k in onames]
            else:
                match_by = "index"
                vals = list(got.values())
                if len(vals) != len(onames):
                    return {
                        "available": False,
                        "reason": f"输出个数不一致: ONNX {onames} vs 引擎 {list(got)}",
                    }
            for k, a, b in zip(onames, ref, vals, strict=True):
                if np.issubdtype(a.dtype, np.floating):
                    if b.size != a.size:
                        return {"available": False, "reason": f"输出 {k} 元素数不一致"}
                    stats[k].update(a, b.reshape(a.shape))
            done += 1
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
        return {
            "available": True,
            "images": done,
            "source": "calibration_images"
            if plan["image_input"] and all_images
            else "seeded_random",
            "output_match_by": match_by,
            "outputs": outputs,
            "overall": {
                "pass": not warns,
                "min_cosine": min((r["cosine"] for r in outputs.values()), default=None),
                "min_sqnr_db": min(sq) if sq else None,
                "thresholds": {
                    "cosine_warn_below": COSINE_WARN,
                    "sqnr_db_warn_below": SQNR_WARN_DB,
                },
            },
            "warnings": warns,
            "note": "参考为 ORT 在原 ONNX 上的 CPU 输出（QDQ 模型则为其自身的 QDQ 语义）",
        }

    @staticmethod
    def _parity_feeds(o, plan, all_images, n) -> list[dict[str, np.ndarray]]:
        img = plan["image_input"]
        shapes, dtypes = plan["run_shapes"], plan["dtypes"]
        use_img = bool(img and all_images)
        picked = select_images(all_images, n, o["shuffle_seed"]) if use_img else []
        count = len(picked) if use_img else n
        rng = np.random.default_rng(o["shuffle_seed"] & 0xFFFFFFFF)
        feeds = []
        for i in range(count):
            feed: dict[str, np.ndarray] = {}
            for name, shp in shapes.items():
                dt = np.dtype(dtypes.get(name, "float32"))
                if name == img and use_img:
                    a = preprocess_image(picked[i], shp[2], shp[3], o["preprocess"])
                    feed[name] = np.repeat(a, shp[0], axis=0) if shp[0] > 1 else a
                elif np.issubdtype(dt, np.floating) and (name == img or img is None):
                    feed[name] = rng.standard_normal(shp).astype(dt)
                else:
                    feed[name] = np.zeros(shp, dt)
            feeds.append(feed)
        return feeds
