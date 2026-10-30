"""ov_compat 版本探测/legacy 回退：用假模块模拟各版本（不需要安装 OpenVINO）。"""

import types

import pytest

import app.ov_compat as oc
from app.backends.base import OptionsError
from app.backends.openvino_backend import OpenVinoBackend


def fake_env(monkeypatch, modules: dict[str, object]):
    def _imp(name):
        if name in modules:
            return modules[name]
        raise ImportError(name)

    monkeypatch.setattr(oc, "_import", _imp)


def ns(**kw):
    return types.SimpleNamespace(**kw)


def modern_modules(calls, version="2024.2.0-1-abc"):
    def convert_model(path):
        calls.append(("convert_model", path))
        return ns(reshaped=None, reshape=lambda s: calls.append(("reshape", s)))

    def save_model(model, xml, compress_to_fp16):
        calls.append(("save_model", xml, compress_to_fp16))

    return {
        "openvino": ns(
            get_version=lambda: version, convert_model=convert_model, save_model=save_model
        )
    }


def legacy_modules(calls, version="2022.3.0-9052-9752fafe8eb"):
    def mo_convert(**kw):
        calls.append(("mo", kw))
        return "MODEL"

    def serialize(model, xml, bin_):
        calls.append(("serialize", model, xml, bin_))

    return {
        "openvino": ns(get_version=lambda: version),  # 没有 convert_model/save_model
        "openvino.tools.mo": ns(convert_model=mo_convert),
        "openvino.runtime": ns(serialize=serialize),
    }


def test_detect_modern(monkeypatch):
    calls = []
    fake_env(monkeypatch, modern_modules(calls))
    i = oc.detect()
    assert (i.installed, i.mode, i.short_version) == (True, "modern", "2024.2.0")


def test_detect_not_installed(monkeypatch):
    fake_env(monkeypatch, {})
    i = oc.detect()
    assert i.installed is False and i.mode == "none" and oc.get_version() is None
    with pytest.raises(oc.OvUnavailable, match="未安装"):
        oc.require()


def test_version_fallbacks(monkeypatch):
    fake_env(monkeypatch, {"openvino": ns(__version__="2023.0.1")})
    assert oc.get_version() == "2023.0.1"
    monkeypatch.setattr(oc.importlib.metadata, "version", lambda _n: "2022.1.0")
    fake_env(monkeypatch, {"openvino": ns()})
    assert oc.get_version() == "2022.1.0"


def test_modern_convert_path(monkeypatch):
    calls = []
    fake_env(monkeypatch, modern_modules(calls))
    out = oc.convert_onnx(
        "m.onnx", "o/model.xml", precision="fp16", input_shapes={"x": [1, 3, 8, 8]}
    )
    assert out["api"] == "modern"
    assert [c[0] for c in calls] == ["convert_model", "reshape", "save_model"]
    assert calls[-1] == ("save_model", "o/model.xml", True)


def test_legacy_fallback_when_modern_api_missing(monkeypatch):
    calls = []
    fake_env(monkeypatch, legacy_modules(calls))
    assert oc.detect().mode == "legacy"
    out = oc.convert_onnx(
        "m.onnx",
        "o/model.xml",
        precision="fp32",
        input_shapes={"x": [1, 3, 8, 8]},
        layout="NCHW",
        mean_values=[1, 2, 3],
        scale_values=[2, 2, 2],
    )
    assert out == {"api": "legacy", "version": "2022.3.0-9052-9752fafe8eb", "precision": "fp32"}
    kw = calls[0][1]
    assert kw["data_type"] == "FP32" and kw["input"] == "x" and kw["input_shape"] == [1, 3, 8, 8]
    assert kw["mean_values"] == [1, 2, 3] and kw["scale_values"] == [2, 2, 2]
    assert kw["layout"] == "NCHW"
    assert calls[1] == ("serialize", "MODEL", "o/model.xml", "o/model.bin")


def test_legacy_fp16_data_type_and_save_ir_flag(monkeypatch):
    calls = []
    fake_env(monkeypatch, legacy_modules(calls))
    oc.convert_onnx("m.onnx", "o/model.xml", precision="fp16", input_shapes={})
    assert calls[0][1]["data_type"] == "FP16"
    assert oc.save_ir("M", "o/q.xml", True) == {
        "api": "legacy",
        "compress_to_fp16_effective": False,
    }


def test_neither_api_gives_clear_error_with_version(monkeypatch):
    fake_env(monkeypatch, {"openvino": ns(get_version=lambda: "2021.4.2")})
    i = oc.detect()
    assert i.installed and i.mode == "none"
    with pytest.raises(oc.OvUnavailable) as e:
        oc.convert_onnx("m.onnx", "o/model.xml", precision="fp16", input_shapes={})
    assert "2021.4.2" in str(e.value) and "2023.1" in str(e.value)


def test_validate_reports_unusable_version(monkeypatch):
    fake_env(monkeypatch, {"openvino": ns(get_version=lambda: "2021.4.2")})
    with pytest.raises(OptionsError, match="2021.4.2"):
        OpenVinoBackend().validate("openvino_convert", {})


def test_validate_not_installed(monkeypatch):
    fake_env(monkeypatch, {})
    with pytest.raises(OptionsError, match="未安装"):
        OpenVinoBackend().validate("openvino_convert", {})


def test_mean_scale_rejected_when_ppp_missing(monkeypatch):
    calls = []
    fake_env(monkeypatch, modern_modules(calls))  # modern，但没有 openvino.preprocess
    assert oc.detect().supports_mean_scale is False
    with pytest.raises(OptionsError, match="mean_values"):
        OpenVinoBackend().validate("openvino_convert", {"mean_values": [1, 2, 3]})
    # 运行期同样明确失败而不是静默忽略
    with pytest.raises(oc.OvUnavailable, match="PrePostProcessor"):
        oc.convert_onnx(
            "m.onnx", "o/model.xml", precision="fp32", input_shapes={}, mean_values=[1, 2, 3]
        )


def test_legacy_supports_mean_scale(monkeypatch):
    fake_env(monkeypatch, legacy_modules([]))
    assert OpenVinoBackend().validate("openvino_convert", {"mean_values": [1, 2, 3]})


def test_openvino_info_never_raises(monkeypatch):
    from app.capabilities import openvino_info

    fake_env(monkeypatch, {})
    i = openvino_info()
    assert i["version"] is None and i["api"] is None and i["devices"] == []
