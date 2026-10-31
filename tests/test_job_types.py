"""GET /api/v1/job-types 与手写 options schema 的防漂移检查。

schema 是手写的（后端 validate 没有 pydantic 模型），这里保证：
1. schema 的属性集合 == validate 接受的键集合（逐键探测：schema 里的键不会被报"未知选项"，
   schema 外的键一定会被报"未知选项"）；
2. schema 中的 default == validate({}) 补出的默认值；
3. Swagger 中的任务示例都能通过对应后端的 validate。
"""

import pytest
from starlette.testclient import TestClient

from app.backends import openvino_backend as ovb
from app.backends import ort_qdq, tensorrt_backend
from app.backends.base import OptionsError
from app.backends.option_schema import defaults_of
from app.backends.registry import build_default_registry
from app.config import Settings
from app.main import create_app
from tests.conftest import AUTH, TOKEN


def _backends(tmp_path):
    s = Settings(api_token=TOKEN, data_dir=tmp_path / "d", tensorrt_root=str(tmp_path / "trt"))
    return [
        (ort_qdq.OrtQdqBackend(), ort_qdq.JOB_TYPE, ort_qdq.KNOWN_KEYS),
        (ovb.OpenVinoBackend(), ovb.CONVERT, ovb.CONVERT_KEYS),
        (ovb.OpenVinoBackend(), ovb.PTQ, ovb.PTQ_KEYS),
        (tensorrt_backend.TensorRtBackend(s), tensorrt_backend.BUILD, tensorrt_backend.BUILD_KEYS),
        (tensorrt_backend.TensorRtBackend(s), tensorrt_backend.PTQ, tensorrt_backend.PTQ_KEYS),
    ]


def _unknown_rejected(backend, job_type, key) -> bool:
    try:
        backend.validate(job_type, {key: object()})
    except OptionsError as e:
        return str(e).startswith("未知选项")
    except Exception:  # noqa: BLE001 - 其它异常说明键已通过"未知选项"检查
        return False
    return False


@pytest.mark.parametrize("idx", range(5))
def test_schema_keys_match_validate(tmp_path, idx):
    backend, jt, keys = _backends(tmp_path)[idx]
    schema = backend.options_schema(jt)
    props = set(schema["properties"])
    assert props == set(keys)
    assert schema["additionalProperties"] is False
    for k in props:
        assert not _unknown_rejected(backend, jt, k), f"{jt}: schema 键 {k} 被 validate 拒绝"
    for k in ("bogus_option", "precisionx"):
        assert _unknown_rejected(backend, jt, k)
    for k, v in schema["properties"].items():
        assert v.get("description"), f"{jt}.{k} 缺少中文说明"


@pytest.mark.parametrize("idx", range(5))
def test_schema_defaults_match_validate(tmp_path, idx):
    backend, jt, _ = _backends(tmp_path)[idx]
    try:
        normalized = backend.validate(jt, {})
    except OptionsError as e:  # 例如本机缺 NNCF/OpenVINO
        pytest.skip(f"validate 需要可选依赖: {e}")
    schema = backend.options_schema(jt)
    defaults = defaults_of(schema)
    assert defaults, jt
    for k, v in defaults.items():
        assert normalized[k] == v, (jt, k, normalized[k], v)
    # 预处理的默认值同样一致
    from app.preprocess import DEFAULTS

    pre = schema["properties"]["preprocess"]["properties"]
    for k, v in DEFAULTS.items():
        if "default" in pre[k]:
            assert pre[k]["default"] == v, k


def test_job_examples_pass_validate(tmp_path):
    from app.api_docs import JOB_EXAMPLES

    by_type = {jt: b for b, jt, _ in _backends(tmp_path)}
    for name, ex in JOB_EXAMPLES.items():
        v = ex["value"]
        try:
            by_type[v["type"]].validate(v["type"], dict(v["options"]))
        except OptionsError as e:
            if "未安装" in str(e) or "需要 NNCF" in str(e):
                continue
            raise AssertionError(f"示例 {name} 未通过 validate: {e}") from e


def test_job_types_endpoint(tmp_path):
    s = Settings(api_token=TOKEN, data_dir=tmp_path / "d", tensorrt_root=str(tmp_path / "trt"))
    with TestClient(create_app(s, build_default_registry(s)), headers=AUTH) as tc:
        r = tc.get("/api/v1/job-types")
        assert r.status_code == 200
        items = {x["type"]: x for x in r.json()["job_types"]}
    assert set(items) == {
        "onnx_qdq_ptq",
        "openvino_convert",
        "openvino_ptq",
        "tensorrt_build",
        "tensorrt_ptq",
    }
    assert items["tensorrt_build"]["requires_gpu"] is True
    assert items["onnx_qdq_ptq"]["requires_gpu"] is False
    assert items["onnx_qdq_ptq"]["backend"] == "ort_qdq"
    assert items["openvino_ptq"]["requires_calibration"] is True
    assert "未在真实 TensorRT/GPU 上验证" in items["tensorrt_ptq"]["verification"]
    assert items["tensorrt_build"]["defaults"]["precision"] == "fp16"
    assert items["tensorrt_ptq"]["defaults"]["calibration_algorithm"] == "entropy2"
    assert "int8_mode" in items["tensorrt_build"]["options_schema"]["properties"]
    for x in items.values():
        assert x["description"] and x["verification"]


def test_job_types_requires_auth(client):
    assert TestClient(client.app).get("/api/v1/job-types").status_code == 401
    types = {x["type"] for x in client.get("/api/v1/job-types").json()["job_types"]}
    assert types == {"fake", "fake_gpu"}
