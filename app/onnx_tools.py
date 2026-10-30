"""ONNX 图工具：输入解析、节点排除计划、QDQ 模型静态分析。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

COMPUTE_OPS = {"Conv", "ConvTranspose", "MatMul", "Gemm"}
HEAD_FEEDER_OPS = {"Conv", "MatMul", "Gemm"}
_DTYPE_NAMES = {
    TensorProto.INT8: "int8",
    TensorProto.UINT8: "uint8",
    TensorProto.INT16: "int16",
    TensorProto.UINT16: "uint16",
    TensorProto.INT32: "int32",
}


def dim_list(vi: onnx.ValueInfoProto) -> list[int | str | None]:
    out: list[int | str | None] = []
    for d in vi.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            out.append(d.dim_value)
        elif d.HasField("dim_param") and d.dim_param:
            out.append(d.dim_param)
        else:
            out.append(None)
    return out


def graph_inputs(model: onnx.ModelProto) -> list[onnx.ValueInfoProto]:
    inits = {i.name for i in model.graph.initializer}
    return [i for i in model.graph.input if i.name not in inits]


def ensure_node_names(model: onnx.ModelProto) -> int:
    """给无名/重名节点补唯一名字（ORT 量化器按节点名工作）。返回修改数。"""
    seen: set[str] = set()
    changed = 0
    for i, n in enumerate(model.graph.node):
        if not n.name or n.name in seen:
            base = f"{n.op_type}_{i}"
            name, k = base, 0
            while name in seen:
                k += 1
                name = f"{base}_{k}"
            n.name = name
            changed += 1
        seen.add(n.name)
    return changed


def resolve_input(
    model: onnx.ModelProto, input_name: str | None, input_shape: list[int] | None
) -> tuple[str, list[int], dict[str, list[int]]]:
    """确定校准图片输入。返回 (名字, 形状[1,C,H,W], 其它输入名->全 0 填充形状)。"""
    ins = graph_inputs(model)
    names = [i.name for i in ins]
    if input_name is None:
        if len(ins) != 1:
            raise ValueError(
                f"模型有 {len(ins)} 个输入 {names}，请用 options.input_name 指定图片输入"
            )
        vi = ins[0]
    else:
        match = [i for i in ins if i.name == input_name]
        if not match:
            raise ValueError(f"input_name {input_name!r} 不在模型输入 {names} 中")
        vi = match[0]
    dims = dim_list(vi)
    if len(dims) != 4:
        raise ValueError(f"输入 {vi.name} 不是 4 维 NCHW 图像张量: {dims}")
    if any(not isinstance(d, int) for d in dims):
        if input_shape is None:
            raise ValueError(
                f"输入 {vi.name} 含动态维度 {dims}，必须通过 options.input_shape 给出固定形状"
            )
    if input_shape is not None:
        if len(input_shape) != 4:
            raise ValueError("input_shape 必须是 4 个整数 [N,C,H,W]")
        for d, s in zip(dims, input_shape, strict=True):
            if isinstance(d, int) and d != s:
                raise ValueError(f"input_shape {input_shape} 与模型静态维度 {dims} 不一致")
        shape = [int(s) for s in input_shape]
    else:
        shape = [int(d) for d in dims]  # type: ignore[arg-type]
    if shape[0] != 1 or shape[1] != 3:
        raise ValueError(f"目前仅支持 batch=1、3 通道的图像输入，得到 {shape}")
    extras: dict[str, list[int]] = {}
    for i in ins:
        if i.name == vi.name:
            continue
        d = dim_list(i)
        if any(not isinstance(x, int) for x in d):
            raise ValueError(f"另一个输入 {i.name} 含动态维度 {d}，无法自动填充")
        extras[i.name] = [int(x) for x in d]  # type: ignore[misc]
    return vi.name, shape, extras


def exclusion_plan(
    model: onnx.ModelProto,
    candidate_ops: set[str],
    nodes_to_exclude: list[str],
    exclude_regex: list[str],
    exclude_output_producers: bool,
) -> dict[str, str]:
    """返回 {节点名: 原因}。只会包含模型中真实存在的节点。"""
    nodes = list(model.graph.node)
    by_name = {n.name: n for n in nodes}
    plan: dict[str, str] = {}
    unknown = [n for n in nodes_to_exclude if n not in by_name]
    if unknown:
        raise ValueError(f"nodes_to_exclude 中的节点不存在: {unknown[:10]}")
    for name in nodes_to_exclude:
        plan[name] = "nodes_to_exclude"
    for pat in exclude_regex:
        rx = re.compile(pat)
        for n in nodes:
            if n.name in plan:
                continue
            if rx.search(n.name) or rx.search(f"op:{n.op_type}"):
                plan[n.name] = f"exclude_regex:{pat}"
    if exclude_output_producers:
        prod = {o: n for n in nodes for o in n.output}
        outs = {o.name for o in model.graph.output}
        for n in nodes:
            if not (set(n.output) & outs):
                continue
            plan.setdefault(n.name, "exclude_output_producers:producer")
            for inp in n.input:
                p = prod.get(inp)
                if p is not None and p.op_type in HEAD_FEEDER_OPS:
                    plan.setdefault(p.name, "exclude_output_producers:feeder")
    return plan


def _scalar_or_list(arr: np.ndarray, limit: int = 8) -> Any:
    flat = arr.ravel()
    vals = flat[:limit].tolist()
    return vals[0] if flat.size == 1 else vals


def analyze_qdq(
    model: onnx.ModelProto, *, candidate_ops: set[str], excluded: dict[str, str]
) -> dict[str, Any]:
    """静态分析 QDQ 模型：Q/DQ 计数、dtype、zero point、量化/排除节点、TensorRT 兼容性。"""
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    arr_cache: dict[str, np.ndarray] = {}

    def arr(name: str) -> np.ndarray | None:
        if name not in inits:
            return None
        if name not in arr_cache:
            arr_cache[name] = numpy_helper.to_array(inits[name])
        return arr_cache[name]

    pairs: list[dict[str, Any]] = []
    for n in g.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        is_weight = n.input[0] in inits
        dtype = None
        zp_name = n.input[2] if len(n.input) > 2 else ""
        if zp_name and zp_name in inits:
            dtype = _DTYPE_NAMES.get(inits[zp_name].data_type, str(inits[zp_name].data_type))
        elif n.op_type == "DequantizeLinear" and n.input[0] in inits:
            dtype = _DTYPE_NAMES.get(inits[n.input[0]].data_type)
        elif not zp_name:
            dtype = "uint8"  # ONNX 规范：缺省 zero point 为 uint8 0
        zp = arr(zp_name) if zp_name else None
        scale = arr(n.input[1])
        role = "weight" if is_weight else "activation"
        if dtype == "int32":
            role = "bias"
        pairs.append(
            {
                "node": n.name,
                "op_type": n.op_type,
                "role": role,
                "dtype": dtype,
                "zero_point": _scalar_or_list(zp) if zp is not None else 0,
                "nonzero_zp": bool(zp is not None and np.any(zp != 0)),
                "scale_size": int(scale.size) if scale is not None else 1,
                "scale": float(scale.ravel()[0]) if scale is not None and scale.size == 1 else None,
                "axis": next((a.i for a in n.attribute if a.name == "axis"), None),
                "output": n.output[0],
                "input": n.input[0],
            }
        )

    def dtypes(role: str) -> dict[str, int]:
        return dict(sorted(Counter(p["dtype"] for p in pairs if p["role"] == role).items()))

    weights = [p for p in pairs if p["role"] == "weight" and p["op_type"] == "DequantizeLinear"]
    nonzero = [
        {"node": p["node"], "role": p["role"], "dtype": p["dtype"], "zero_point": p["zero_point"]}
        for p in pairs
        if p["nonzero_zp"] and p["role"] in ("activation", "weight")
    ]
    ops = [n for n in g.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear")]
    dq_outs = {p["output"] for p in pairs if p["op_type"] == "DequantizeLinear"}
    q_inputs = {p["input"] for p in pairs if p["op_type"] == "QuantizeLinear"}

    def is_quantized(n: onnx.NodeProto) -> bool:
        """节点自身是否被量化。被排除节点的输入激活可能因其它消费者而带 DQ，所以不能只看输入。
        带权重算子：权重必须来自 DQ；其余算子：有 DQ 输入且某个输出被 Q 消费。"""
        if n.op_type in COMPUTE_OPS:
            return len(n.input) > 1 and n.input[1] in dq_outs
        return any(i in dq_outs for i in n.input) and any(o in q_inputs for o in n.output)

    quantized = [{"name": n.name, "op_type": n.op_type} for n in ops if is_quantized(n)]
    qnames = {q["name"] for q in quantized}
    excluded_nodes = [
        {"name": n.name, "op_type": n.op_type, "reason": excluded[n.name]}
        for n in ops
        if n.name in excluded
    ]
    leaked = sorted(set(excluded) & qnames)
    not_quantized = [
        {"name": n.name, "op_type": n.op_type, "reason": "ort_skipped"}
        for n in ops
        if n.op_type in candidate_ops and n.name not in qnames and n.name not in excluded
    ]

    warnings: list[dict[str, Any]] = []
    # Q/DQ 对是否紧邻计算算子
    loose = []
    for p in pairs:
        if p["role"] != "activation" or p["op_type"] != "DequantizeLinear":
            continue
        q = prod.get(p["input"])
        near = [c.op_type for c in cons.get(p["output"], [])]
        if q is not None and q.op_type == "QuantizeLinear":
            src = prod.get(q.input[0])
            if src is not None:
                near.append(src.op_type)
        if not (set(near) & COMPUTE_OPS):
            loose.append(p["node"])
    if loose:
        warnings.append(
            {
                "code": "qdq_not_adjacent_to_compute",
                "severity": "info",
                "message": f"{len(loose)} 个激活 Q/DQ 不与 Conv/MatMul/Gemm 相邻",
                "nodes": loose[:20],
            }
        )
    # Add/Concat 输入 scale 不一致
    dq_by_out = {p["output"]: p for p in pairs if p["op_type"] == "DequantizeLinear"}
    for n in ops:
        if n.op_type not in ("Add", "Concat") or len(n.input) < 2:
            continue
        ps = [dq_by_out.get(i) for i in n.input]
        if any(p is None or p["scale"] is None for p in ps):
            continue
        scales = [p["scale"] for p in ps]  # type: ignore[index]
        if max(scales) > min(scales) * (1 + 1e-3):
            warnings.append(
                {
                    "code": "qdq_scale_mismatch",
                    "severity": "warn",
                    "message": f"{n.op_type} {n.name} 的输入 DQ scale 不一致（TensorRT 会插入 "
                    "额外 requantize 或无法融合）",
                    "node": n.name,
                    "scales": scales,
                }
            )
    return {
        "pairs": pairs,
        "quantize_linear_nodes": sum(p["op_type"] == "QuantizeLinear" for p in pairs),
        "dequantize_linear_nodes": sum(p["op_type"] == "DequantizeLinear" for p in pairs),
        "activation_dtypes": dtypes("activation"),
        "weight_dtypes": dtypes("weight"),
        "bias_quantized": sum(p["role"] == "bias" for p in pairs),
        "weight_per_channel": sum(p["scale_size"] > 1 for p in weights),
        "weight_per_tensor": sum(p["scale_size"] == 1 for p in weights),
        "nonzero_zero_points": nonzero,
        "quantized_nodes": quantized,
        "excluded_nodes": excluded_nodes,
        "excluded_but_quantized": leaked,
        "not_quantized_candidates": not_quantized,
        "warnings": warnings,
    }
