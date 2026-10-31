"""OpenAPI / Swagger 文档：应用说明、标签、示例、离线 Swagger UI 与 ReDoc。"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .schemas import DOC_MODELS, ErrorResponse

STATIC_DIR = Path(__file__).parent / "static" / "docs"
STATIC_PREFIX = "/static/docs"
SECURITY_SCHEME = "BearerAuth"

TAG_HEALTH = "健康检查"
TAG_CAPS = "环境能力"
TAG_MODELS = "模型"
TAG_CALIB = "校准集"
TAG_JOBS = "任务"

OPENAPI_TAGS = [
    {"name": TAG_HEALTH, "description": "存活探针，无需鉴权。"},
    {"name": TAG_CAPS, "description": "探测本机 ONNX Runtime / OpenVINO / TensorRT / GPU 等环境。"},
    {
        "name": TAG_MODELS,
        "description": "注册 ONNX 模型：multipart 上传，或 JSON 指定 source"
        "（本地路径 / OSS / https 直链）。远程来源异步下载（202），"
        "轮询 GET /api/v1/models/{id} 直到 status=ready。",
    },
    {
        "name": TAG_CALIB,
        "description": "注册校准图片集：上传 zip，或 JSON 指定 source（本地目录或 zip / OSS 前缀或 "
        "zip 对象 / https zip 直链）。",
    },
    {
        "name": TAG_JOBS,
        "description": "提交量化/转换任务并查询状态、日志与产物。各任务类型的 options 见 "
        "GET /api/v1/job-types。",
    },
]


def package_version() -> str:
    try:
        return metadata.version("sto-quant-service")
    except metadata.PackageNotFoundError:  # 未安装（直接从源码运行）
        return "0.0.0+unknown"


DESCRIPTION = """
模型量化与转换服务：把 ONNX 模型量化/转换为 **ONNX QDQ**、**OpenVINO IR** 或 **TensorRT 引擎**。

## 鉴权
除 `/healthz` 和文档页外，所有 `/api/v1/*` 接口都需要请求头
`Authorization: Bearer <QS_API_TOKEN>`。在本页右上角点 **Authorize**，填入令牌（只填令牌本身，
不要带 `Bearer ` 前缀），之后 "Try it out" 会自动带上该请求头（刷新页面后仍保留）。
缺少或错误的令牌返回 `401 {"error": "..."}`。

## 典型流程
1. **注册模型**：`POST /api/v1/models`（上传文件 → 201；本地路径 → 201；OSS/直链 → 202 异步下载，
   轮询 `GET /api/v1/models/{id}` 直到 `status=ready`，得到 `model_id`（sha256））。
2. **注册校准集**（INT8 任务需要）：`POST /api/v1/calibration-sets`，同样支持上传/本地/OSS/直链。
3. **查看任务类型与 options**：`GET /api/v1/job-types`（每种类型的 options JSON Schema 与默认值）。
4. **提交任务**：`POST /api/v1/jobs` → `202`，返回 `status=queued` 的任务。
5. **轮询**：`GET /api/v1/jobs/{job_id}`：`queued → running → succeeded | failed | cancelled`；
   日志 `GET .../logs`，产物 `GET .../artifacts` 与 `GET .../artifacts/{name}`。
6. 可 `POST .../cancel` 取消排队/运行中的任务，`DELETE` 删除已结束的任务。

## 错误格式
所有错误响应都是 `{"error": "<中文说明>"}`：400 参数/选项不合法，401 未授权，403 路径/来源不被允许，
404 不存在，409 状态冲突（如模型未就绪），413 请求体超限，422 请求体结构不合法，
503 服务端缺少可选依赖（如未安装 oss2）。异步下载中的网络错误（502/504 类）不会作为响应返回，
而是记录在模型/校准集的 `status=failed` 与 `error` 字段。

## 验证状态（如实说明）
| 任务类型 | 验证情况 |
|---|---|
| `onnx_qdq_ptq` | 已在 Mac 上用 ONNX Runtime 1.23.2 / 1.19.2 验证 |
| `openvino_convert` | 已在 Mac 上用真实 OpenVINO 2026.4.1 / 2025.2.0 验证 |
| `openvino_ptq` | 已在 Mac 上用 OpenVINO + NNCF 验证（CPU）；GPU/NPU 未验证 |
| `tensorrt_build` / `tensorrt_ptq` | **未在真实 TensorRT/GPU 上验证**（只用假模块测试） |

输入来源：OSS 只用假 `oss2` 模块测试过，**未对真实阿里云 OSS 验证**；
https 直链用本地测试服务器验证。
"""

_SIGNED = "?Expires=...&OSSAccessKeyId=...&Signature=..."
_OSS_HOST = "https://my-bucket.oss-cn-shanghai.aliyuncs.com"

MODEL_JSON_EXAMPLES: dict[str, Any] = {
    "local": {
        "summary": "本地路径（需在 QS_ALLOWED_MODEL_ROOTS 内）",
        "value": {"source": {"type": "local", "path": "/data/models/yolo.onnx"}},
    },
    "oss_object": {
        "summary": "OSS 对象（凭证来自服务端环境变量）",
        "value": {"source": {"type": "oss", "bucket": "my-bucket", "object": "models/yolo.onnx"}},
    },
    "oss_string": {
        "summary": "OSS 简写字符串 oss://bucket/key",
        "value": {"source": "oss://my-bucket/models/yolo.onnx"},
    },
    "url": {
        "summary": "https 直链（如 OSS 预签名 URL；主机需在 QS_ALLOWED_DOWNLOAD_HOSTS 内）",
        "value": {"source": {"type": "url", "url": f"{_OSS_HOST}/models/yolo.onnx{_SIGNED}"}},
    },
}

CALIB_JSON_EXAMPLES: dict[str, Any] = {
    "oss_zip": {
        "summary": "OSS 上的 zip 对象",
        "value": {"source": {"type": "oss", "bucket": "my-bucket", "object": "calib/coco200.zip"}},
    },
    "oss_prefix": {
        "summary": "OSS 前缀（object 以 / 结尾，下载其中的图片）",
        "value": {
            "source": {
                "type": "oss",
                "bucket": "my-bucket",
                "object": "calib/coco200/",
                "max_objects": 2000,
            }
        },
    },
    "local_dir": {
        "summary": "本地目录（或本地 .zip；需在 QS_ALLOWED_MODEL_ROOTS 内）",
        "value": {"source": {"type": "local", "path": "/data/calib/coco200"}},
    },
    "url_zip": {
        "summary": "https zip 直链（字符串自动识别）",
        "value": {"source": f"{_OSS_HOST}/calib/coco200.zip{_SIGNED}"},
    },
}

_MODEL = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
_CALIB = "0b1f6c2d9e8a4f3b8c7d6e5f4a3b2c1d"


def _job(type_: str, options: dict[str, Any], calib: bool) -> dict[str, Any]:
    v: dict[str, Any] = {"type": type_, "model_id": _MODEL}
    if calib:
        v["calibration_id"] = _CALIB
    v["options"] = options
    return v


JOB_EXAMPLES: dict[str, Any] = {
    "onnx_qdq_ptq": {
        "summary": "ONNX QDQ INT8（target=tensorrt，供 TensorRT 显式量化）",
        "value": _job(
            "onnx_qdq_ptq",
            {
                "target": "tensorrt",
                "calibrate_method": "percentile",
                "percentile": 99.99,
                "max_images": 200,
                "preprocess": {"resize": "letterbox", "color": "rgb", "scale": 0.00392156862745098},
            },
            True,
        ),
    },
    "openvino_convert": {
        "summary": "OpenVINO IR FP16",
        "value": _job(
            "openvino_convert", {"precision": "fp16", "input_shape": [1, 3, 640, 640]}, False
        ),
    },
    "openvino_ptq": {
        "summary": "OpenVINO NNCF INT8",
        "value": _job(
            "openvino_ptq",
            {"preset": "performance", "subset_size": 300, "ignored_scope": {"types": ["Softmax"]}},
            True,
        ),
    },
    "tensorrt_build_fp16_dynamic": {
        "summary": "TensorRT FP16 + 动态形状（未经真机验证）",
        "value": _job(
            "tensorrt_build",
            {
                "precision": "fp16",
                "input_name": "images",
                "min_shape": [1, 3, 640, 640],
                "opt_shape": [4, 3, 640, 640],
                "max_shape": [8, 3, 640, 640],
                "workspace_mib": 4096,
            },
            False,
        ),
    },
    "tensorrt_build_qdq_int8": {
        "summary": "TensorRT 显式 QDQ INT8（模型来自 onnx_qdq_ptq 产物；未经真机验证）",
        "value": _job(
            "tensorrt_build",
            {"precision": "int8", "int8_mode": "explicit_qdq", "fp16_fallback": True},
            False,
        ),
    },
    "tensorrt_ptq_entropy2": {
        "summary": "TensorRT 隐式 INT8 校准 entropy2（未经真机验证）",
        "value": _job(
            "tensorrt_ptq",
            {"calibration_algorithm": "entropy2", "max_images": 500, "batch_size": 8},
            True,
        ),
    },
}


def errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    desc = {
        400: "参数或 options 不合法",
        401: "未授权：缺少或错误的 Bearer 令牌",
        403: "路径或来源不被允许（白名单 / 允许目录）",
        404: "资源不存在",
        409: "状态冲突",
        413: "请求体超过大小上限",
        422: "请求体结构不合法",
        503: "服务端缺少可选依赖（如未安装 oss2）",
    }
    return {c: {"model": ErrorResponse, "description": desc[c]} for c in codes}


def upload_request_body(file_desc: str, examples: dict[str, Any]) -> dict[str, Any]:
    """multipart 上传与 JSON 注册两种请求体（处理逻辑按 Content-Type 分流，未改变）。"""
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {"type": "string", "format": "binary", "description": file_desc}
                        },
                    }
                },
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/SourceRegisterRequest"},
                    "examples": examples,
                },
            },
        }
    }


def _errors_use_error_schema(schema: dict[str, Any]) -> None:
    """所有 4xx/5xx 实际都由异常处理器返回 JSON {"error": ...}。

    统一改为 application/json + ErrorResponse：包括 FastAPI 自动生成的 422（HTTPValidationError），
    以及 text/plain、文件下载接口上按 response_class 推断出的错误媒体类型。
    """
    ref = {"$ref": "#/components/schemas/ErrorResponse"}
    for ops in schema.get("paths", {}).values():
        for op in ops.values():
            for code, r in op.get("responses", {}).items():
                if code.startswith(("4", "5")):
                    if code == "422":
                        r["description"] = "请求体结构不合法"
                    r["content"] = {"application/json": {"schema": ref}}
    comps = schema.get("components", {}).get("schemas", {})
    for name in ("HTTPValidationError", "ValidationError"):
        comps.pop(name, None)


def install_openapi(app: FastAPI) -> None:
    """在默认生成结果上补充只用于文档的组件 schema。"""
    original = app.openapi

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = original()
        comps = schema.setdefault("components", {}).setdefault("schemas", {})
        for model in DOC_MODELS:
            js = model.model_json_schema(ref_template="#/components/schemas/{model}")
            for name, sub in js.pop("$defs", {}).items():
                comps.setdefault(name, sub)
            comps[model.__name__] = js
        _errors_use_error_schema(schema)
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]


SWAGGER_UI_PARAMETERS = {
    "persistAuthorization": True,
    "displayRequestDuration": True,
    "docExpansion": "none",
    "filter": True,
    "tryItOutEnabled": False,
    "validatorUrl": None,  # 不访问外网 validator.swagger.io
}


def install_docs_routes(app: FastAPI, title: str) -> None:
    """离线 Swagger UI（/docs）与 ReDoc（/redoc），静态资源由本服务 /static/docs 提供。"""
    app.mount(STATIC_PREFIX, StaticFiles(directory=STATIC_DIR), name="docs-static")

    def _prefix(request: Request) -> str:
        return request.scope.get("root_path", "").rstrip("/")

    @app.get("/docs", include_in_schema=False)
    def swagger_ui(request: Request) -> HTMLResponse:
        root = _prefix(request)
        return get_swagger_ui_html(
            openapi_url=root + (app.openapi_url or "/openapi.json"),
            title=f"{title} - Swagger UI",
            swagger_js_url=f"{root}{STATIC_PREFIX}/swagger-ui-bundle.js",
            swagger_css_url=f"{root}{STATIC_PREFIX}/swagger-ui.css",
            swagger_favicon_url=f"{root}{STATIC_PREFIX}/favicon-32x32.png",
            oauth2_redirect_url=None,
            swagger_ui_parameters=SWAGGER_UI_PARAMETERS,
        )

    @app.get("/redoc", include_in_schema=False)
    def redoc(request: Request) -> HTMLResponse:
        root = _prefix(request)
        return get_redoc_html(
            openapi_url=root + (app.openapi_url or "/openapi.json"),
            title=f"{title} - ReDoc",
            redoc_js_url=f"{root}{STATIC_PREFIX}/redoc.standalone.js",
            redoc_favicon_url=f"{root}{STATIC_PREFIX}/favicon-32x32.png",
            with_google_fonts=False,
        )
