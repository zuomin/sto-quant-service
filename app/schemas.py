"""仅用于 OpenAPI 文档的请求/响应模型。

路由本身仍返回原来的 dict / JSONResponse（不设置 response_model），因此这些模型不会过滤或改写
响应字段，线上格式与之前完全一致；它们只通过 ``responses=`` / ``openapi_extra`` 出现在文档里。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .jobs.models import Job
from .sources.spec import LocalSource, OssSource, UrlSource


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class ErrorResponse(BaseModel):
    """所有错误响应的统一格式。"""

    error: str = Field(description="中文错误说明（不回显 URL 签名/密钥）", examples=["模型不存在"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ModelView(_Open):
    id: str = Field(description="模型 id：已入库为 sha256；下载中/失败为随机下载记录 id")
    model_id: str | None = Field(None, description="已入库模型的 sha256（下载中的记录无此字段）")
    status: Literal["ready", "downloading", "failed"] = "ready"
    sha256: str | None = None
    size: int | None = Field(None, description="字节数")
    inputs: list[dict[str, Any]] | None = Field(None, description="图输入（name/shape/dtype）")
    outputs: list[dict[str, Any]] | None = None
    opset: int | None = None
    producer: str | None = None
    original_name: str | None = None
    duplicate: bool | None = Field(None, description="内容与已入库模型相同（此时返回 200）")
    duplicate_of: str | None = None
    source: dict[str, Any] | None = Field(None, description="来源记录（URL 已脱敏）")
    error: str | None = Field(None, description="status=failed 时的失败原因")


class ModelList(BaseModel):
    models: list[ModelView]


class SourceRegisterRequest(BaseModel):
    """JSON 注册请求：source 与 server_path 二选一。"""

    model_config = ConfigDict(extra="allow")

    source: LocalSource | OssSource | UrlSource | str | None = Field(
        None,
        description="对象形式（按 type 判别 local/oss/url），或字符串自动识别："
        "/abs/path、oss://bucket/key、https://...",
    )
    server_path: str | None = Field(
        None, description='旧写法，等价于 {"type":"local","path":...}；不能与 source 同时提供'
    )


class CalibrationView(_Open):
    calibration_id: str
    id: str = Field(description="同 calibration_id")
    status: Literal["ready", "downloading", "failed"] = "ready"
    images: int = Field(description="图片数（下载中为 0）")
    bytes: int = Field(description="图片总字节数")
    source: dict[str, Any] | None = None
    error: str | None = None


class CalibrationList(BaseModel):
    calibration_sets: list[CalibrationView]


class JobList(BaseModel):
    jobs: list[Job]


class Artifact(BaseModel):
    name: str
    size: int
    sha256: str


class ArtifactList(BaseModel):
    artifacts: list[Artifact]


class JobTypeInfo(BaseModel):
    type: str
    backend: str
    requires_gpu: bool
    requires_calibration: bool
    description: str
    verification: str = Field(description="真实环境验证情况（如实说明）")
    options_schema: dict[str, Any] = Field(description="options 的 JSON Schema")
    defaults: dict[str, Any] = Field(description="省略时生效的默认值（不含随其它选项变化的项）")


class JobTypeList(BaseModel):
    job_types: list[JobTypeInfo]


DOC_MODELS: tuple[type[BaseModel], ...] = (SourceRegisterRequest,)
