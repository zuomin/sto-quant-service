"""逐层误差定位（Layer -> Drill -> Op）。

方法：在浮点模型与 QDQ 模型的图上把中间张量加为额外输出，用同一批图片分别运行，
按张量计算 SQNR/cosine，按 SQNR 升序排名并给出产生该张量的节点（name, op_type）。

张量匹配（见 docs/DESIGN.md）：ORT 的 QDQ 量化保留原始张量名。对浮点张量 t：
1. 若 QDQ 图中存在 QuantizeLinear(t) -> DequantizeLinear，则比较 DQ 输出（下游真正看到的值，
   含激活量化误差），compare_at = "dq_output"；
2. 否则若 t 在 QDQ 图中仍是某节点输出，则按同名比较（含上游量化误差，但该处未插 Q/DQ），
   compare_at = "same_name"；
3. 否则（被融合/删除/改名）无法匹配，计入 unmatched。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from .metrics import TensorStats

LAYER_SQNR_WARN_DB = 20.0  # 首个 SQNR 低于该值的张量记为 first_divergence
MAX_TENSORS = 1000  # 额外输出张量上限（按拓扑序截断）


def new_session(path: str | Path | bytes) -> ort.InferenceSession:
    """关闭图优化：保持逐节点语义（不把 Q/DQ 融合成 QLinearConv），使中间张量可取。"""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(
        path if isinstance(path, bytes) else str(path), so, providers=["CPUExecutionProvider"]
    )


def _with_outputs(model: onnx.ModelProto, names: list[str]) -> bytes:
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    for n in names:
        if n not in have:
            m.graph.output.append(helper.make_empty_tensor_value_info(n))
            m.graph.output[-1].type.tensor_type.elem_type = TensorProto.FLOAT
            have.add(n)
    return m.SerializeToString()


def build_layer_report(
    float_model: onnx.ModelProto,
    qdq_model: onnx.ModelProto,
    feeds: list[dict[str, np.ndarray]],
    top_n: int,
    check_cancel: Callable[[], None],
) -> dict[str, Any]:
    try:
        return _build(float_model, qdq_model, feeds, top_n, check_cancel)
    except (RuntimeError, ValueError, KeyError, onnx.checker.ValidationError) as e:
        return {"available": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    except Exception as e:  # noqa: BLE001 - ORT 抛 Fail/InvalidGraph 等自有异常类型
        if type(e).__module__.startswith("onnxruntime"):
            return {"available": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
        raise


def _build(float_model, qdq_model, feeds, top_n, check_cancel) -> dict[str, Any]:
    if not feeds:
        return {"available": False, "reason": "没有可用的校准图片"}
    inferred = onnx.shape_inference.infer_shapes(float_model)
    ftype = {
        v.name: v.type.tensor_type.elem_type
        for v in list(inferred.graph.value_info) + list(inferred.graph.output)
    }
    producer = {}
    order: list[str] = []
    for n in float_model.graph.node:
        for o in n.output:
            if o:
                producer[o] = n
                order.append(o)
    q_nodes = {n.input[0]: n for n in qdq_model.graph.node if n.op_type == "QuantizeLinear"}
    dq_of = {}
    for n in qdq_model.graph.node:
        if n.op_type == "DequantizeLinear":
            dq_of.setdefault(n.input[0], n.output[0])
    qdq_outputs = {o for n in qdq_model.graph.node for o in n.output}

    pairs: list[tuple[str, str, str]] = []  # (float tensor, qdq tensor, compare_at)
    unmatched: list[dict[str, str]] = []
    for t in order:
        if ftype.get(t) != TensorProto.FLOAT:
            continue
        qn = q_nodes.get(t)
        if qn is not None and qn.output[0] in dq_of:
            pairs.append((t, dq_of[qn.output[0]], "dq_output"))
        elif t in qdq_outputs:
            pairs.append((t, t, "same_name"))
        else:
            unmatched.append({"tensor": t, "reason": "not_in_qdq_graph"})
    truncated = len(pairs) > MAX_TENSORS
    pairs = pairs[:MAX_TENSORS]
    if not pairs:
        return {"available": False, "reason": "浮点与 QDQ 模型之间没有可匹配的中间张量"}

    fs = new_session(_with_outputs(float_model, [p[0] for p in pairs]))
    qs = new_session(_with_outputs(qdq_model, [p[1] for p in pairs]))
    f_names = [o.name for o in fs.get_outputs()]
    q_names = [o.name for o in qs.get_outputs()]
    stats = {p[0]: TensorStats() for p in pairs}
    for feed in feeds:
        check_cancel()
        fv = dict(zip(f_names, fs.run(f_names, feed), strict=True))
        qv = dict(zip(q_names, qs.run(q_names, feed), strict=True))
        for t, qt, _ in pairs:
            if fv[t].shape == qv[qt].shape:
                stats[t].update(fv[t], qv[qt])

    rows = []
    for idx, (t, qt, at) in enumerate(pairs):
        r = stats[t].result()
        node = producer[t]
        rows.append(
            {
                "order": idx,
                "tensor": t,
                "compare_tensor": qt,
                "compare_at": at,
                "producer": {"name": node.name, "op_type": node.op_type},
                "sqnr_db": r["sqnr_db"],
                "cosine": r["cosine"],
                "max_abs_diff": r["max_abs_diff"],
                "mean_abs_diff": r["mean_abs_diff"],
            }
        )
    scored = [r for r in rows if r["sqnr_db"] is not None]
    first = next((r for r in scored if r["sqnr_db"] < LAYER_SQNR_WARN_DB), None)
    worst = sorted(scored, key=lambda r: (r["sqnr_db"], r["order"]))[: max(1, top_n)]
    return {
        "available": True,
        "images": len(feeds),
        "tensors_compared": len(rows),
        "truncated": truncated,
        "unmatched_count": len(unmatched),
        "unmatched_examples": unmatched[:10],
        "sqnr_warn_db": LAYER_SQNR_WARN_DB,
        "first_divergence": first,
        "worst": worst,
    }
