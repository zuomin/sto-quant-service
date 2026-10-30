"""校准图片预处理：letterbox/stretch 缩放、RGB/BGR、scale/mean/std、NCHW float32（确定性）。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .security import IMAGE_EXTS

DEFAULTS: dict[str, Any] = {
    "resize": "letterbox",
    "color": "rgb",
    "scale": 1 / 255,
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "pad_value": 114,
    "dtype": "float32",
}


class PreprocessError(ValueError):
    pass


def _num(v: Any, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PreprocessError(f"preprocess.{key} 必须是数字")
    return float(v)


def _triple(v: Any, key: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) not in (1, 3):
        raise PreprocessError(f"preprocess.{key} 必须是长度 1 或 3 的数字列表")
    out = [_num(x, key) for x in v]
    return out * 3 if len(out) == 1 else out


def normalize_preprocess(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise PreprocessError(f"preprocess 含未知字段 {unknown}，支持: {sorted(DEFAULTS)}")
    p = {**DEFAULTS, **raw}
    if p["resize"] not in ("letterbox", "stretch"):
        raise PreprocessError("preprocess.resize 必须是 letterbox 或 stretch")
    if p["color"] not in ("rgb", "bgr"):
        raise PreprocessError("preprocess.color 必须是 rgb 或 bgr")
    p["scale"] = _num(p["scale"], "scale")
    if p["scale"] <= 0:
        raise PreprocessError("preprocess.scale 必须 > 0")
    p["mean"] = _triple(p["mean"], "mean")
    p["std"] = _triple(p["std"], "std")
    if any(s <= 0 for s in p["std"]):
        raise PreprocessError("preprocess.std 必须 > 0")
    pv = p["pad_value"]
    if isinstance(pv, bool) or not isinstance(pv, int) or not 0 <= pv <= 255:
        raise PreprocessError("preprocess.pad_value 必须是 0..255 的整数")
    if p["dtype"] != "float32":
        raise PreprocessError("preprocess.dtype 目前只支持 float32")
    return p


def list_images(directory: Path) -> list[Path]:
    """递归列出图片，按相对路径排序（确定性）。"""
    files = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: p.relative_to(directory).as_posix())


def select_images(files: list[Path], max_images: int, seed: int) -> list[Path]:
    """固定种子打乱后取前 max_images 张。"""
    order = list(files)
    random.Random(seed).shuffle(order)
    return order[:max_images]


def preprocess_image(path: Path, height: int, width: int, p: dict[str, Any]) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        iw, ih = im.size
        if p["resize"] == "stretch":
            canvas = im.resize((width, height), Image.BILINEAR)
        else:
            r = min(height / ih, width / iw)
            nw, nh = max(1, round(iw * r)), max(1, round(ih * r))
            resized = im.resize((nw, nh), Image.BILINEAR)
            pv = int(p["pad_value"])
            canvas = Image.new("RGB", (width, height), (pv, pv, pv))
            canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
        arr = np.asarray(canvas, dtype=np.float32)  # HWC, RGB
    if p["color"] == "bgr":
        arr = arr[:, :, ::-1]
    arr = arr * np.float32(p["scale"])
    arr = (arr - np.asarray(p["mean"], np.float32)) / np.asarray(p["std"], np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
