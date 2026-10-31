"""环境变量配置（纯标准库解析，无额外依赖）。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TENSORRT_ROOT = "/opt/navidia/TensorRT-8.6.1.6"


class ConfigError(ValueError):
    pass


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in {"1", "true", "yes", "on"}


def _csv(raw: str | None) -> list[str]:
    return [x.strip() for x in (raw or "").split(",") if x.strip()]


def _int(env: Mapping[str, str], key: str, default: int, minimum: int = 1) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw)
    except ValueError as e:
        raise ConfigError(f"{key} 必须是整数，当前为 {raw!r}") from e
    if val < minimum:
        raise ConfigError(f"{key} 不能小于 {minimum}")
    return val


@dataclass
class Settings:
    api_token: str | None = None
    allow_no_auth: bool = False
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    tensorrt_root: str = DEFAULT_TENSORRT_ROOT
    max_upload_mb: int = 2048
    max_concurrent_jobs: int = 2
    max_gpu_jobs: int = 1
    job_timeout_seconds: int = 7200
    allowed_model_roots: list[Path] = field(default_factory=list)
    enable_fake_backend: bool = False
    # 仅测试用：跳过 TensorRT 任务开头的 nvidia-smi/GPU 预检（QS_SKIP_GPU_CHECK=1）
    skip_gpu_check: bool = False
    # 校准集解压上限
    max_calib_files: int = 20000
    max_calib_bytes: int = 4 * 1024**3
    max_calib_ratio: int = 200
    # ---- 输入来源（OSS / 直链下载）----
    # 凭证只来自服务端环境变量，绝不接受请求体传入；不进入 repr，避免被日志打印。
    oss_access_key_id: str | None = field(default=None, repr=False)
    oss_access_key_secret: str | None = field(default=None, repr=False)
    oss_security_token: str | None = field(default=None, repr=False)
    oss_endpoint: str = "oss-cn-shanghai.aliyuncs.com"
    oss_allowed_buckets: list[str] = field(default_factory=list)  # 空 = 凭证可读的任意 bucket
    oss_default_bucket: str | None = None
    allowed_download_hosts: list[str] = field(default_factory=lambda: ["*.aliyuncs.com"])
    # 仅测试用：允许 http 与非 443 端口，并对白名单内主机跳过私网地址拦截
    allow_http_downloads: bool = False
    download_timeout_seconds: float = 3600
    download_connect_timeout: float = 10
    download_read_timeout: float = 60
    max_concurrent_downloads: int = 2
    # 接口文档：/docs、/redoc、/openapi.json（QS_DOCS_ENABLED=0 全部关闭）
    docs_enabled: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        roots = [
            Path(p).resolve() for p in (env.get("QS_ALLOWED_MODEL_ROOTS") or "").split(":") if p
        ]
        s = cls(
            api_token=env.get("QS_API_TOKEN") or None,
            allow_no_auth=_truthy(env.get("QS_ALLOW_NO_AUTH")),
            data_dir=Path(env.get("QS_DATA_DIR") or "./data"),
            tensorrt_root=env.get("QS_TENSORRT_ROOT")
            or env.get("TENSORRT_ROOT")
            or DEFAULT_TENSORRT_ROOT,
            max_upload_mb=_int(env, "QS_MAX_UPLOAD_MB", 2048),
            max_concurrent_jobs=_int(env, "QS_MAX_CONCURRENT_JOBS", 2),
            max_gpu_jobs=_int(env, "QS_MAX_GPU_JOBS", 1),
            job_timeout_seconds=_int(env, "QS_JOB_TIMEOUT_SECONDS", 7200),
            allowed_model_roots=roots,
            enable_fake_backend=_truthy(env.get("QS_ENABLE_FAKE_BACKEND")),
            skip_gpu_check=_truthy(env.get("QS_SKIP_GPU_CHECK")),
            oss_access_key_id=env.get("QS_OSS_ACCESS_KEY_ID") or None,
            oss_access_key_secret=env.get("QS_OSS_ACCESS_KEY_SECRET") or None,
            oss_security_token=env.get("QS_OSS_SECURITY_TOKEN") or None,
            oss_endpoint=env.get("QS_OSS_ENDPOINT") or "oss-cn-shanghai.aliyuncs.com",
            oss_allowed_buckets=_csv(env.get("QS_OSS_ALLOWED_BUCKETS")),
            oss_default_bucket=env.get("QS_OSS_DEFAULT_BUCKET") or None,
            allowed_download_hosts=_csv(env.get("QS_ALLOWED_DOWNLOAD_HOSTS")) or ["*.aliyuncs.com"],
            allow_http_downloads=_truthy(env.get("QS_ALLOW_HTTP_DOWNLOADS")),
            download_timeout_seconds=_int(env, "QS_DOWNLOAD_TIMEOUT_SECONDS", 3600),
            max_concurrent_downloads=_int(env, "QS_MAX_CONCURRENT_DOWNLOADS", 2),
            docs_enabled=_truthy(env.get("QS_DOCS_ENABLED") or "1"),
        )
        s.validate()
        return s

    def validate(self) -> None:
        if not self.api_token and not self.allow_no_auth:
            raise ConfigError("必须设置 QS_API_TOKEN（本地开发可设 QS_ALLOW_NO_AUTH=1 关闭鉴权）")
