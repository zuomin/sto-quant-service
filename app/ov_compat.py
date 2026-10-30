"""OpenVINO 跨版本适配层。

目标运行镜像里的 OpenVINO 版本未知，所以这里在运行时探测并选择 API：

* modern（2023.1+）：`import openvino as ov`，`ov.convert_model` / `ov.save_model` / `ov.Core`；
* legacy（更老）：`openvino.tools.mo.convert_model` + `openvino.runtime.serialize`；
* 两者都没有：抛 OvUnavailable，消息里带检测到的版本。

所有模块导入都经 `_import`，便于单元测试用假模块模拟不同版本。
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class OvUnavailable(RuntimeError):
    """OpenVINO 未安装或当前版本既无 modern 也无 legacy 转换 API。"""


def _import(name: str):
    return importlib.import_module(name)


@dataclass(frozen=True)
class OvInfo:
    installed: bool
    version: str | None  # 完整版本串，例如 2024.4.0-16579-c3152d32c9c-releases/2024/4
    mode: str  # modern | legacy | none
    reason: str | None = None

    @property
    def short_version(self) -> str | None:
        if not self.version:
            return None
        m = re.match(r"\d+(?:\.\d+){0,2}", self.version)
        return m.group(0) if m else self.version

    @property
    def supports_mean_scale(self) -> bool:
        return self.mode in ("modern", "legacy") and (self.mode == "legacy" or _has_ppp())


def _has_ppp() -> bool:
    try:
        _import("openvino.preprocess").PrePostProcessor  # noqa: B018
        return True
    except Exception:  # noqa: BLE001
        return False


def get_version() -> str | None:
    """返回 OpenVINO 版本串；未安装返回 None。"""
    try:
        ov = _import("openvino")
    except Exception:  # noqa: BLE001
        return None
    for getter in (
        lambda: ov.get_version(),
        lambda: ov.__version__,
        lambda: importlib.metadata.version("openvino"),
    ):
        try:
            v = getter()
            if v:
                return str(v)
        except Exception:  # noqa: BLE001
            continue
    return "unknown"


def detect() -> OvInfo:
    """探测 OpenVINO 及可用 API 模式；绝不抛异常。"""
    version = get_version()
    if version is None:
        return OvInfo(False, None, "none", "openvino 未安装")
    try:
        ov = _import("openvino")
        if callable(getattr(ov, "convert_model", None)) and callable(
            getattr(ov, "save_model", None)
        ):
            return OvInfo(True, version, "modern")
    except Exception:  # noqa: BLE001
        pass
    try:
        mo = _import("openvino.tools.mo")
        rt = _import("openvino.runtime")
        if callable(getattr(mo, "convert_model", None)) and callable(
            getattr(rt, "serialize", None)
        ):
            return OvInfo(True, version, "legacy")
    except Exception as e:  # noqa: BLE001
        return OvInfo(
            True,
            version,
            "none",
            f"既无 openvino.convert_model/save_model（需要 2023.1+）也无 "
            f"openvino.tools.mo + openvino.runtime.serialize（{type(e).__name__}）",
        )
    return OvInfo(True, version, "none", "未找到可用的转换 API")


def require(info: OvInfo | None = None) -> OvInfo:
    info = info or detect()
    if not info.installed:
        raise OvUnavailable(
            "OpenVINO 未安装（pip install openvino，或构建镜像时指定 OPENVINO_VERSION）"
        )
    if info.mode == "none":
        raise OvUnavailable(
            f"检测到 OpenVINO {info.version}，但无可用的 ONNX 转换 API: {info.reason}。"
            "请升级到 2023.1+（modern API）或安装 openvino-dev 以提供 openvino.tools.mo"
        )
    return info


# ----------------------------------------------------------------- Core / 读写
def core_cls():
    """返回 openvino.Core（modern）或 openvino.runtime.Core（legacy）。"""
    try:
        return _import("openvino").Core
    except Exception:  # noqa: BLE001
        return _import("openvino.runtime").Core


def read_model(path: str):
    return core_cls()().read_model(str(path))


def available_devices() -> list[str]:
    return [str(d) for d in core_cls()().available_devices]


def _layout_cls():
    try:
        return _import("openvino").Layout
    except Exception:  # noqa: BLE001
        return _import("openvino.runtime").Layout


def reshape(model, shapes: dict[str, list[int]]) -> None:
    model.reshape({k: list(v) for k, v in shapes.items()})


def _apply_mean_scale(model, layout: str | None, mean, scale, log: Callable[[str], None]):
    """modern：用 PrePostProcessor 把 mean/scale/layout 烘进模型。"""
    try:
        ppp_mod = _import("openvino.preprocess")
        PrePostProcessor = ppp_mod.PrePostProcessor
        Layout = _layout_cls()
    except Exception as e:  # noqa: BLE001
        raise OvUnavailable(
            f"当前 OpenVINO {get_version()} 不支持 PrePostProcessor，无法烘入 "
            f"mean_values/scale_values: {e}"
        ) from e
    ppp = PrePostProcessor(model)
    inp = ppp.input()
    inp.model().set_layout(Layout(layout or "NCHW"))
    if mean is not None:
        inp.preprocess().mean(list(mean))
    if scale is not None:
        inp.preprocess().scale(list(scale))
    log(f"烘入 PrePostProcessor: layout={layout or 'NCHW'} mean={mean} scale={scale}")
    return ppp.build()


def convert_onnx(
    onnx_path: str,
    xml_path: str,
    *,
    precision: str,
    input_shapes: dict[str, list[int]],
    layout: str | None = None,
    mean_values: list[float] | None = None,
    scale_values: list[float] | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """ONNX -> IR（xml+bin）。返回 {api, version, precision}。失败抛异常。"""
    info = require()
    want_ms = mean_values is not None or scale_values is not None
    if info.mode == "modern":
        ov = _import("openvino")
        model = ov.convert_model(str(onnx_path))
        if input_shapes:
            reshape(model, input_shapes)
        if want_ms:
            model = _apply_mean_scale(model, layout, mean_values, scale_values, log)
        elif layout:
            model = _apply_mean_scale(model, layout, None, None, log)
        ov.save_model(model, str(xml_path), compress_to_fp16=(precision == "fp16"))
    else:  # legacy
        mo = _import("openvino.tools.mo")
        rt = _import("openvino.runtime")
        kwargs: dict[str, Any] = {
            "input_model": str(onnx_path),
            "data_type": "FP16" if precision == "fp16" else "FP32",
        }
        if input_shapes:
            if len(input_shapes) != 1:
                kwargs["input"] = ",".join(input_shapes)
                kwargs["input_shape"] = ",".join(str(list(s)) for s in input_shapes.values())
            else:
                ((nm, shp),) = input_shapes.items()
                kwargs["input"] = nm
                kwargs["input_shape"] = list(shp)
        if layout:
            kwargs["layout"] = layout
        if mean_values is not None:
            kwargs["mean_values"] = list(mean_values)
        if scale_values is not None:
            kwargs["scale_values"] = list(scale_values)
        model = mo.convert_model(**kwargs)
        xml = Path(xml_path)
        rt.serialize(model, str(xml), str(xml.with_suffix(".bin")))
    return {"api": info.mode, "version": info.version, "precision": precision}


def save_ir(model, xml_path: str, compress_fp16: bool) -> dict[str, Any]:
    """保存已有 ov.Model。legacy 无 FP16 压缩能力，返回 effective 标记。"""
    info = require()
    if info.mode == "modern":
        _import("openvino").save_model(model, str(xml_path), compress_to_fp16=compress_fp16)
        return {"api": "modern", "compress_to_fp16_effective": compress_fp16}
    xml = Path(xml_path)
    _import("openvino.runtime").serialize(model, str(xml), str(xml.with_suffix(".bin")))
    return {"api": "legacy", "compress_to_fp16_effective": False}
