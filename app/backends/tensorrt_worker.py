"""TensorRT Python API 子进程：`python -m app.backends.tensorrt_worker <spec.json>`。

隐式 INT8 PTQ（校准器）。放进子进程是为了隔离 CUDA 上下文，并让 `ctx.run_subprocess` 的
取消/超时能杀掉整个进程组。结果以 JSON 写到 spec["result"]。

!!! 状态：只用假的 `tensorrt` / `cuda` 模块测过流程，**未在真实 TensorRT 上运行**。
TensorRT Python API 的以下用法来自对 8.6 的记忆，首次真机运行需重点确认：
`trt.OnnxParser.parse_from_file`、`config.set_memory_pool_limit`、`config.int8_calibrator`、
`config.set_calibration_profile`、`config.builder_optimization_level`、`create_timing_cache`、
`create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)`、
`IInt8LegacyCalibrator` 的附加方法。
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

CUDA_INSTALL_HINT = (
    "找不到可用的 CUDA 显存管理库：请安装 `pip install cuda-python`（提供 `from cuda import cudart`"
    " 或 `from cuda.bindings import runtime`），或 `pip install pycuda`"
)

ALGO_CLASSES = {
    "entropy2": "IInt8EntropyCalibrator2",
    "minmax": "IInt8MinMaxCalibrator",
    "entropy": "IInt8EntropyCalibrator",
    "legacy": "IInt8LegacyCalibrator",
}


class CudaBindingMissing(RuntimeError):
    pass


# ------------------------------------------------------------------ CUDA 抽象
class CudaPythonMem:
    """cuda-python：`from cuda import cudart` 或 `from cuda.bindings import runtime`。"""

    name = "cuda-python"

    def __init__(self, cudart: Any):
        self.rt = cudart

    def _chk(self, ret: Any, what: str) -> Any:
        err = ret[0] if isinstance(ret, tuple) else ret
        ok = getattr(getattr(self.rt, "cudaError_t", None), "cudaSuccess", 0)
        if err != ok and int(err) != 0:
            raise RuntimeError(f"CUDA 调用失败 {what}: {err}")
        return ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None

    def alloc(self, nbytes: int) -> int:
        return int(self._chk(self.rt.cudaMalloc(nbytes), "cudaMalloc"))

    def htod(self, ptr: int, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        kind = self.rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        self._chk(self.rt.cudaMemcpy(ptr, arr.ctypes.data, arr.nbytes, kind), "cudaMemcpy")

    def free(self, ptr: int) -> None:
        self.rt.cudaFree(ptr)


class PyCudaMem:
    name = "pycuda"

    def __init__(self, driver: Any):
        self.drv = driver
        self._allocs: dict[int, Any] = {}

    def alloc(self, nbytes: int) -> int:
        a = self.drv.mem_alloc(nbytes)
        ptr = int(a)
        self._allocs[ptr] = a
        return ptr

    def htod(self, ptr: int, arr: np.ndarray) -> None:
        self.drv.memcpy_htod(self._allocs[ptr], np.ascontiguousarray(arr))

    def free(self, ptr: int) -> None:
        a = self._allocs.pop(ptr, None)
        if a is not None:
            a.free()


def load_cuda() -> Any:
    """依次尝试 cuda-python（旧/新导入路径）与 pycuda；都没有则抛 CudaBindingMissing。"""
    errors = []
    for mod in ("cuda.cudart", "cuda.bindings.runtime"):
        try:
            return CudaPythonMem(importlib.import_module(mod))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{mod}: {type(e).__name__}")
    try:
        importlib.import_module("pycuda.autoinit")
        return PyCudaMem(importlib.import_module("pycuda.driver"))
    except Exception as e:  # noqa: BLE001
        errors.append(f"pycuda: {type(e).__name__}")
    raise CudaBindingMissing(f"{CUDA_INSTALL_HINT}（已尝试: {', '.join(errors)}）")


# ------------------------------------------------------------------ 校准器
def make_calibrator(trt, algo, *, batches, names, shapes, dtypes, cuda, cache_in, cache_out, stats):
    """动态生成校准器类（基类随 algo 变）。batches: 迭代器，产出 {输入名: ndarray}。"""
    base = getattr(trt, ALGO_CLASSES[algo])
    batch_size = int(shapes[names[0]][0]) if names else 1

    class QsCalibrator(base):  # type: ignore[misc, valid-type]
        def __init__(self):
            base.__init__(self)
            self.dev: dict[str, int] = {}

        def get_batch_size(self):
            return batch_size

        def get_batch(self, names_):
            try:
                feed = next(batches)
            except StopIteration:
                return None
            ptrs = []
            for n in names_:
                arr = np.ascontiguousarray(feed[n], dtype=dtypes.get(n, np.float32))
                if n not in self.dev:
                    self.dev[n] = cuda.alloc(arr.nbytes)
                cuda.htod(self.dev[n], arr)
                ptrs.append(self.dev[n])
            stats["batches_fed"] += 1
            return ptrs

        def read_calibration_cache(self):
            if cache_in and Path(cache_in).is_file():
                stats["cache_read"] = True
                return Path(cache_in).read_bytes()
            return None

        def write_calibration_cache(self, cache):
            Path(cache_out).write_bytes(bytes(cache))
            stats["cache_written"] = True

        def release(self):
            for p in self.dev.values():
                cuda.free(p)
            self.dev.clear()

    if algo == "legacy":

        def get_quantile(self):
            return 0.9999

        def get_regression_cutoff(self):
            return 1.0

        def read_histogram_cache(self, length):
            return None

        def write_histogram_cache(self, data, length):
            return None

        for fn in (
            get_quantile,
            get_regression_cutoff,
            read_histogram_cache,
            write_histogram_cache,
        ):
            setattr(QsCalibrator, fn.__name__, fn)
    return QsCalibrator()


def iter_batches(spec: dict[str, Any], stats: dict[str, Any]):
    """校准图片 -> 批（preprocess 与其它后端完全一致）。额外输入以 0 填充。"""
    from ..preprocess import preprocess_image

    images = [Path(p) for p in spec.get("images") or []]
    batch = int(spec.get("batch", 1))
    if not images:
        return
    in_name, (h, w) = spec["image_input"], spec["hw"]
    extras = {
        k: np.zeros(v["shape"], dtype=np.dtype(v["dtype"]))
        for k, v in (spec.get("extras") or {}).items()
    }
    for i in range(0, len(images) - batch + 1, batch):
        arrs = [preprocess_image(p, h, w, spec["preprocess"]) for p in images[i : i + batch]]
        feed = {in_name: np.concatenate(arrs, axis=0)}
        feed.update(extras)
        stats["batch_shapes"].append(list(feed[in_name].shape))
        yield feed


# ------------------------------------------------------------------ 构建
def build_engine(spec: dict[str, Any], trt: Any, cuda: Any) -> dict[str, Any]:
    logger = trt.Logger(trt.Logger.VERBOSE if spec.get("verbose") else trt.Logger.INFO)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(spec["onnx"]):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败: " + "; ".join(errs[:5]))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(spec["workspace_mib"]) << 20)
    config.set_flag(trt.BuilderFlag.INT8)
    if spec.get("fp16_fallback"):
        config.set_flag(trt.BuilderFlag.FP16)
    if spec.get("builder_optimization_level") is not None:
        config.builder_optimization_level = int(spec["builder_optimization_level"])
    if spec.get("layers_out"):
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    names = [network.get_input(i).name for i in range(network.num_inputs)]
    profile_spec = spec.get("profile") or {}
    profile = None
    if spec.get("dynamic") or profile_spec:
        profile = builder.create_optimization_profile()
        for n, p in profile_spec.items():
            profile.set_shape(
                n, tuple(p["min_shape"]), tuple(p["opt_shape"]), tuple(p["max_shape"])
            )
        config.add_optimization_profile(profile)
        try:  # 校准按该 profile 的 opt 形状取数
            config.set_calibration_profile(profile)
        except Exception:  # noqa: BLE001 - 部分版本没有此 API
            pass
    shapes: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        if n in profile_spec:
            shapes[n] = list(profile_spec[n]["opt_shape"])
        elif n == spec.get("image_input"):
            shapes[n] = [int(spec["batch"]), 3, *spec["hw"]]
        elif n in (spec.get("extras") or {}):
            shapes[n] = list(spec["extras"][n]["shape"])
        else:
            shapes[n] = [int(d) for d in network.get_input(i).shape]
    if spec.get("image_input") in shapes and spec.get("images"):
        shapes[spec["image_input"]][0] = int(spec["batch"])
    dtypes = {
        n: np.dtype((spec.get("extras", {}).get(n) or {}).get("dtype", "float32")) for n in names
    }

    stats: dict[str, Any] = {
        "batches_fed": 0, "batch_shapes": [], "cache_read": False, "cache_written": False,
    }  # fmt: skip
    calib = make_calibrator(
        trt,
        spec["algorithm"],
        batches=iter_batches(spec, stats),
        names=names,
        shapes=shapes,
        dtypes=dtypes,
        cuda=cuda,
        cache_in=spec.get("calibration_cache_in"),
        cache_out=spec["calibration_cache_out"],
        stats=stats,
    )
    config.int8_calibrator = calib

    tc_path = spec.get("timing_cache")
    timing = {"used": False, "loaded": False, "saved": False}
    if tc_path:
        try:
            data = Path(tc_path).read_bytes() if Path(tc_path).is_file() else b""
            cache = config.create_timing_cache(data)
            config.set_timing_cache(cache, False)
            timing.update(used=True, loaded=bool(data))
        except Exception as e:  # noqa: BLE001 - 可选优化
            timing["error"] = f"{type(e).__name__}: {e}"
    print(f"开始 build_serialized_network（algorithm={spec['algorithm']}）", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("build_serialized_network 返回 None（见上方 TensorRT 日志）")
    Path(spec["engine"]).write_bytes(bytes(serialized))
    if timing["used"]:
        try:
            Path(tc_path).write_bytes(bytes(memoryview(config.get_timing_cache().serialize())))
            timing["saved"] = True
        except Exception as e:  # noqa: BLE001
            timing["error"] = f"{type(e).__name__}: {e}"
    release = getattr(calib, "release", None)
    if release:
        release()
    layers_ok = False
    if spec.get("layers_out"):
        layers_ok = _dump_layers(trt, logger, bytes(serialized), spec["layers_out"])
    return {
        "tensorrt_version": getattr(trt, "__version__", None),
        "cuda_binding": cuda.name,
        "calibrator": type(calib).__mro__[1].__name__,
        "algorithm": spec["algorithm"],
        "batches_fed": stats["batches_fed"],
        "batch_shapes": stats["batch_shapes"][:3],
        "cache_read": stats["cache_read"],
        "cache_written": Path(spec["calibration_cache_out"]).exists(),
        "timing_cache": timing,
        "layers_json": layers_ok,
        "engine_bytes": len(bytes(serialized)),
    }


def _dump_layers(trt, logger, blob: bytes, out: str) -> bool:
    """IEngineInspector 层信息（best-effort；失败只返回 False）。"""
    try:
        engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
        info = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        Path(out).write_text(info if isinstance(info, str) else json.dumps(info), "utf-8")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"层信息导出失败（忽略）: {type(e).__name__}: {e}", flush=True)
        return False


def run_spec(spec: dict[str, Any]) -> dict[str, Any]:
    try:
        trt = importlib.import_module("tensorrt")
    except ImportError as e:
        raise RuntimeError(
            "无法 import tensorrt：请安装 $QS_TENSORRT_ROOT/python 下与 Python 版本匹配的 wheel"
            "（scripts/install_tensorrt_python.sh）"
        ) from e
    # 只有真的需要喂图片时才需要 CUDA 显存绑定；仅复用校准缓存时也尝试加载，失败则用空实现
    try:
        cuda = load_cuda()
    except CudaBindingMissing:
        if spec.get("calibration_cache_in"):
            cuda = _NoCuda()
        else:
            raise
    return build_engine(spec, trt, cuda)


class _NoCuda:
    name = "none(cache-only)"

    def alloc(self, nbytes):
        raise RuntimeError("校准缓存复用模式不应申请显存")

    def htod(self, ptr, arr):
        raise RuntimeError("校准缓存复用模式不应拷贝数据")

    def free(self, ptr):
        return None


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[0]).read_text("utf-8"))
    try:
        out = run_spec(spec)
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        print(f"worker 失败: {type(e).__name__}: {e}", flush=True)
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    Path(spec["result"]).write_text(json.dumps(out), "utf-8")
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
