"""OpenVINO 重活子进程：`python -m app.backends.openvino_worker <spec.json>`。

转换与 NNCF 量化是纯 Python/C++ 长调用，进程内无法中断；放进子进程后，
`ctx.run_subprocess` 的取消/超时会杀掉整个进程组。结果以 JSON 写到 spec["result"]。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .. import ov_compat as oc


def run_convert(spec: dict[str, Any]) -> dict[str, Any]:
    info = oc.convert_onnx(
        spec["onnx"],
        spec["xml"],
        precision=spec["precision"],
        input_shapes=spec.get("input_shapes") or {},
        layout=spec.get("layout"),
        mean_values=spec.get("mean_values"),
        scale_values=spec.get("scale_values"),
        log=lambda m: print(m, flush=True),
    )
    return {"convert": info}


def run_ptq(spec: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    try:
        import nncf
    except ImportError as e:
        raise RuntimeError("需要 NNCF: pip install nncf") from e
    from ..preprocess import preprocess_image

    model = oc.read_model(spec["onnx"])
    if spec.get("input_shapes"):
        oc.reshape(model, spec["input_shapes"])
    in_name, (h, w) = spec["image_input"], spec["hw"]
    extras = {k: tuple(v) for k, v in (spec.get("extras") or {}).items()}
    batch = int(spec.get("batch", 1))
    pre = spec["preprocess"]
    images = [Path(p) for p in spec["images"]]

    def transform(p: Path) -> dict[str, Any]:
        a = preprocess_image(p, h, w, pre)
        if batch > 1:
            a = np.repeat(a, batch, axis=0)
        feed = {in_name: a}
        for k, shp in extras.items():
            feed[k] = np.zeros(shp, dtype=np.float32)
        return feed

    ds = nncf.Dataset(images, transform)
    kw: dict[str, Any] = {
        "preset": {
            "performance": nncf.QuantizationPreset.PERFORMANCE,
            "mixed": nncf.QuantizationPreset.MIXED,
        }[spec["preset"]],
        "subset_size": min(int(spec["subset_size"]), len(images)),
        "fast_bias_correction": bool(spec["fast_bias_correction"]),
    }
    if spec["model_type"] == "transformer":
        kw["model_type"] = nncf.ModelType.TRANSFORMER
    td = spec.get("target_device", "cpu")
    if td != "cpu":
        kw["target_device"] = {
            "gpu": nncf.TargetDevice.GPU,
            "npu": nncf.TargetDevice.NPU,
            "any": nncf.TargetDevice.ANY,
        }[td]
    ign = spec.get("ignored_scope")
    ign_applied = False
    if ign:
        kw["ignored_scope"] = nncf.IgnoredScope(
            names=ign.get("names") or [],
            patterns=ign.get("patterns") or [],
            types=ign.get("types") or [],
        )
        ign_applied = True
    print(f"nncf.quantize {nncf.__version__}: {kw}", flush=True)
    q = nncf.quantize(model, ds, **kw)
    saved = oc.save_ir(q, spec["xml"], bool(spec["compress_weights_fp16"]))
    return {"save": saved, "ignored_scope_applied": ign_applied, "nncf_version": nncf.__version__}


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[0]).read_text("utf-8"))
    try:
        out = {"convert": run_convert, "ptq": run_ptq}[spec["mode"]](spec)
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        print(f"worker 失败: {type(e).__name__}: {e}", flush=True)
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    Path(spec["result"]).write_text(json.dumps(out), "utf-8")
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
