"""接口文档：OpenAPI 内容、Bearer 安全方案、离线 Swagger UI / ReDoc、QS_DOCS_ENABLED。"""

import re

import pytest
from starlette.testclient import TestClient

from app.backends.fake import register_fakes
from app.backends.registry import BackendRegistry
from app.config import Settings
from app.main import create_app
from tests.conftest import TOKEN

EXPECTED_PATHS = {
    "/healthz": {"get"},
    "/api/v1/capabilities": {"get"},
    "/api/v1/models": {"get", "post"},
    "/api/v1/models/{model_id}": {"get", "delete"},
    "/api/v1/calibration-sets": {"get", "post"},
    "/api/v1/calibration-sets/{cid}": {"get", "delete"},
    "/api/v1/job-types": {"get"},
    "/api/v1/jobs": {"get", "post"},
    "/api/v1/jobs/{job_id}": {"get", "delete"},
    "/api/v1/jobs/{job_id}/logs": {"get"},
    "/api/v1/jobs/{job_id}/artifacts": {"get"},
    "/api/v1/jobs/{job_id}/artifacts/{name}": {"get"},
    "/api/v1/jobs/{job_id}/cancel": {"post"},
}
TAGS = ["健康检查", "环境能力", "模型", "校准集", "任务"]


@pytest.fixture
def spec(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    return r.json()


def _ops(spec):
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            yield path, method, op


def test_every_real_route_is_documented(client, spec):
    documented = {p: set(ops) for p, ops in spec["paths"].items()}
    assert documented == EXPECTED_PATHS
    # 与应用实际注册的路由对照（排除文档自身与静态资源）
    # 新版 FastAPI 的 include_router 会包一层（original_router），递归展开
    real: dict[str, set[str]] = {}

    def walk(routes):
        for r in routes:
            sub = getattr(r, "original_router", None)
            if sub is not None:
                walk(sub.routes)
                continue
            methods = getattr(r, "methods", None)
            # web/dist 存在时还会注册 SPA（/ 与 /{full_path:path}），它们不进 OpenAPI。
            spa_paths = ("/", "/{full_path:path}")
            if not methods or r.path in ("/docs", "/redoc", "/openapi.json", *spa_paths):
                continue
            real.setdefault(r.path, set()).update(m.lower() for m in methods - {"HEAD"})

    walk(client.app.routes)
    assert real == EXPECTED_PATHS


def test_openapi_is_valid(spec):
    from openapi_spec_validator import validate

    validate(spec)


def test_info_tags_and_operation_docs(spec):
    from importlib import metadata

    assert spec["info"]["version"] == metadata.version("sto-quant-service")
    desc = spec["info"]["description"]
    assert "Authorize" in desc and "未在真实 TensorRT/GPU 上验证" in desc
    assert "未对真实阿里云 OSS 验证" in desc
    assert [t["name"] for t in spec["tags"]] == TAGS
    assert all(t["description"] for t in spec["tags"])
    for path, method, op in _ops(spec):
        assert len(op.get("tags", [])) == 1 and op["tags"][0] in TAGS, (path, method)
        assert re.search(r"[一-鿿]", op["summary"]), (path, method, op["summary"])
        assert re.search(r"[一-鿿]", op["description"]), (path, method)


def test_bearer_security_scheme_and_per_operation_security(spec):
    scheme = spec["components"]["securitySchemes"]["BearerAuth"]
    assert scheme["type"] == "http" and scheme["scheme"] == "bearer"
    for path, method, op in _ops(spec):
        if path == "/healthz":
            assert "security" not in op
        else:
            assert op["security"] == [{"BearerAuth": []}], (path, method)
            # 不应把 Authorization 再暴露成普通 header 参数
            names = [p["name"].lower() for p in op.get("parameters", [])]
            assert "authorization" not in names, (path, method)


def test_error_responses_use_shared_schema(spec):
    ref = "#/components/schemas/ErrorResponse"
    schemas = spec["components"]["schemas"]
    assert schemas["ErrorResponse"]["required"] == ["error"]
    assert "HTTPValidationError" not in schemas
    for path, method, op in _ops(spec):
        for code, resp in op["responses"].items():
            if code.startswith(("4", "5")):
                assert resp["content"]["application/json"]["schema"]["$ref"] == ref, (
                    path,
                    method,
                    code,
                )
        if path != "/healthz":
            assert "401" in op["responses"], (path, method)


def test_upload_endpoints_document_multipart_and_json(spec):
    for path, names in (
        ("/api/v1/models", {"local", "oss_object", "oss_string", "url"}),
        ("/api/v1/calibration-sets", {"oss_zip", "oss_prefix", "local_dir", "url_zip"}),
    ):
        content = spec["paths"][path]["post"]["requestBody"]["content"]
        mp = content["multipart/form-data"]["schema"]
        assert mp["properties"]["file"]["format"] == "binary"
        js = content["application/json"]
        assert js["schema"]["$ref"] == "#/components/schemas/SourceRegisterRequest"
        assert set(js["examples"]) == names
        resp = spec["paths"][path]["post"]["responses"]
        assert {"201", "202"} <= set(resp)
    text = str(spec)
    assert "my-bucket" in text
    assert not re.search(r"LTAI[0-9A-Za-z]{8,}", text)  # 不出现真实格式的 AccessKey


def test_source_examples_are_accepted_by_parser(spec):
    from app.sources.spec import parse_source

    for path in ("/api/v1/models", "/api/v1/calibration-sets"):
        ex = spec["paths"][path]["post"]["requestBody"]["content"]["application/json"]["examples"]
        for name, e in ex.items():
            parse_source(e["value"]["source"])  # 不抛异常即合法
            assert e["summary"], name


def test_job_examples_cover_every_type(spec):
    op = spec["paths"]["/api/v1/jobs"]["post"]
    ex = op["requestBody"]["content"]["application/json"]["examples"]
    types = {e["value"]["type"] for e in ex.values()}
    assert types == {
        "onnx_qdq_ptq",
        "openvino_convert",
        "openvino_ptq",
        "tensorrt_build",
        "tensorrt_ptq",
    }
    assert "/api/v1/job-types" in op["description"]
    assert op["responses"]["202"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/Job"
    )


def test_swagger_authorize_header_works(client):
    """Swagger UI 的 Authorize 会发送 Authorization: Bearer <token>。"""
    tc = TestClient(client.app)  # 不带默认头
    assert tc.get("/api/v1/job-types").status_code == 401
    assert tc.get("/api/v1/job-types").json() == {"error": "未授权：缺少或错误的 Bearer 令牌"}
    r = tc.get("/api/v1/job-types", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert tc.get("/api/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
    # 文档与健康检查无需鉴权
    for p in ("/healthz", "/docs", "/redoc", "/openapi.json"):
        assert tc.get(p).status_code == 200, p


def test_docs_pages_use_only_local_assets(client):
    for page in ("/docs", "/redoc"):
        html = client.get(page).text
        assert "cdn.jsdelivr.net" not in html and "unpkg" not in html
        assert "fonts.googleapis" not in html
        assert not re.search(r"""(src|href)=["']https?://""", html), page
    sw = client.get("/docs").text
    assert "/static/docs/swagger-ui-bundle.js" in sw and "/static/docs/swagger-ui.css" in sw
    assert '"persistAuthorization": true' in sw and '"docExpansion": "none"' in sw
    assert '"filter": true' in sw and '"displayRequestDuration": true' in sw
    assert "/static/docs/redoc.standalone.js" in client.get("/redoc").text


@pytest.mark.parametrize(
    "name,ctype",
    [
        ("swagger-ui-bundle.js", "javascript"),
        ("swagger-ui.css", "text/css"),
        ("redoc.standalone.js", "javascript"),
        ("favicon-32x32.png", "image/png"),
    ],
)
def test_static_assets_served(client, name, ctype):
    r = client.get(f"/static/docs/{name}")
    assert r.status_code == 200
    assert ctype in r.headers["content-type"]
    assert len(r.content) > 500


def test_docs_disabled(tmp_path):
    s = Settings(api_token=TOKEN, data_dir=tmp_path / "d", docs_enabled=False)
    reg = BackendRegistry()
    register_fakes(reg)
    with TestClient(create_app(s, reg)) as tc:
        for p in ("/docs", "/redoc", "/openapi.json", "/static/docs/swagger-ui.css"):
            r = tc.get(p)
            assert r.status_code == 404, p
            assert r.json() == {"error": "资源不存在"}
        assert tc.get("/healthz").status_code == 200


def test_docs_enabled_env():
    base = {"QS_API_TOKEN": "x"}
    assert Settings.from_env(base).docs_enabled is True
    assert Settings.from_env({**base, "QS_DOCS_ENABLED": "1"}).docs_enabled is True
    assert Settings.from_env({**base, "QS_DOCS_ENABLED": "0"}).docs_enabled is False
    assert Settings.from_env({**base, "QS_DOCS_ENABLED": "false"}).docs_enabled is False
