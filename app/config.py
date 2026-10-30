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
        )
        s.validate()
        return s

    def validate(self) -> None:
        if not self.api_token and not self.allow_no_auth:
            raise ConfigError("必须设置 QS_API_TOKEN（本地开发可设 QS_ALLOW_NO_AUTH=1 关闭鉴权）")
