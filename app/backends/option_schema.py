"""手写 options JSON Schema 的小工具（供 GET /api/v1/job-types 与 Swagger 展示）。

各后端的 validate 是唯一的校验实现；这里的 schema 只用于文档与发现。为防止两者漂移，
tests/test_job_types.py 会检查 schema 的属性集合与 validate 接受的键集合完全一致，
且 schema 中的 default 与 validate({}) 补出的默认值一致。
"""

from __future__ import annotations

from typing import Any


def integer(desc: str, default: int | None, lo: int, hi: int) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "integer", "minimum": lo, "maximum": hi, "description": desc}
    if default is not None:
        s["default"] = default
    return s


def number(desc: str, default: float | None = None, **kw: Any) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "number", "description": desc, **kw}
    if default is not None:
        s["default"] = default
    return s


def boolean(desc: str, default: bool) -> dict[str, Any]:
    return {"type": "boolean", "default": default, "description": desc}


def enum(desc: str, values: tuple[str, ...] | list[str], default: str | None) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "string", "enum": list(values), "description": desc}
    if default is not None:
        s["default"] = default
    return s


def string(desc: str, **kw: Any) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "description": desc, **kw}


def str_list(desc: str, default: list[str] | None = None) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "array", "items": {"type": "string", "minLength": 1}}
    s["description"] = desc
    if default is not None:
        s["default"] = default
    return s


POS_DIMS: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "items": {"type": "integer", "minimum": 1},
}


def shape(desc: str, *, allow_map: bool = True) -> dict[str, Any]:
    """正整数列表；allow_map 时也可写 {输入名: 正整数列表}。"""
    if not allow_map:
        return {**POS_DIMS, "description": desc}
    return {
        "description": desc,
        "oneOf": [
            POS_DIMS,
            {"type": "object", "minProperties": 1, "additionalProperties": POS_DIMS},
        ],
    }


def _triple(desc: str) -> dict[str, Any]:
    return {
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "items": {"type": "number"},
        "description": desc,
    }


PREPROCESS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "description": "校准/对比图片的预处理（与模型训练时一致）。缺省字段取 default。",
    "properties": {
        "resize": enum("缩放方式", ("letterbox", "stretch"), "letterbox"),
        "color": enum("通道顺序", ("rgb", "bgr"), "rgb"),
        "scale": number("像素乘数（先乘 scale 再减 mean 除 std）", 1 / 255, exclusiveMinimum=0),
        "mean": _triple("均值，长度 1 或 3（默认 [0,0,0]）"),
        "std": _triple("标准差，长度 1 或 3，必须 > 0（默认 [1,1,1]）"),
        "pad_value": integer("letterbox 填充值", 114, 0, 255),
        "dtype": enum("输入张量类型（目前只支持 float32）", ("float32",), "float32"),
    },
}


def obj(properties: dict[str, dict[str, Any]], desc: str) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "description": desc,
        "properties": properties,
    }


def defaults_of(schema: dict[str, Any]) -> dict[str, Any]:
    return {k: v["default"] for k, v in schema.get("properties", {}).items() if "default" in v}
