"""浮点 vs 量化输出的对比指标（cosine / max|diff| / mean|diff| / SQNR dB）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SQNR_CAP_DB = 200.0  # 误差为 0 时的上限（JSON 不能表示 inf）


class TensorStats:
    """流式累加，避免保存所有图片的完整张量。"""

    def __init__(self) -> None:
        self.n = 0
        self.dot = 0.0
        self.ref2 = 0.0
        self.q2 = 0.0
        self.err2 = 0.0
        self.abs_sum = 0.0
        self.max_abs = 0.0
        self.has_nan = False

    def update(self, ref: np.ndarray, q: np.ndarray) -> None:
        r = np.asarray(ref, dtype=np.float64).ravel()
        x = np.asarray(q, dtype=np.float64).ravel()
        if r.shape != x.shape:
            raise ValueError(f"形状不一致: {r.shape} vs {x.shape}")
        if not (np.isfinite(r).all() and np.isfinite(x).all()):
            self.has_nan = True
            bad = ~(np.isfinite(r) & np.isfinite(x))
            r, x = np.where(bad, 0.0, r), np.where(bad, 0.0, x)
        d = r - x
        self.n += r.size
        with np.errstate(all="ignore"):  # macOS Accelerate 上 numpy 2.x 的 matmul 会误报 FP 警告
            self.dot += float(np.einsum("i,i->", r, x))
            self.ref2 += float(np.einsum("i,i->", r, r))
            self.q2 += float(np.einsum("i,i->", x, x))
            self.err2 += float(np.einsum("i,i->", d, d))
        self.abs_sum += float(np.abs(d).sum())
        if d.size:
            self.max_abs = max(self.max_abs, float(np.abs(d).max()))

    def result(self) -> dict[str, Any]:
        denom = math.sqrt(self.ref2) * math.sqrt(self.q2)
        if denom > 0:
            cos = self.dot / denom
        else:
            cos = 1.0 if self.ref2 == 0 and self.q2 == 0 else 0.0
        if self.err2 == 0:
            sqnr: float | None = SQNR_CAP_DB
        elif self.ref2 == 0:
            sqnr = None  # 参考信号全 0，SQNR 无意义
        else:
            sqnr = min(SQNR_CAP_DB, 10.0 * math.log10(self.ref2 / self.err2))
        return {
            "cosine": float(cos),
            "max_abs_diff": self.max_abs,
            "mean_abs_diff": self.abs_sum / self.n if self.n else 0.0,
            "sqnr_db": sqnr,
            "has_nan": self.has_nan,
        }


def compare_arrays(ref: np.ndarray, q: np.ndarray) -> dict[str, Any]:
    st = TensorStats()
    st.update(ref, q)
    return st.result()
