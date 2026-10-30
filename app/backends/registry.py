"""按任务类型注册后端。"""

from __future__ import annotations

from .base import Backend


class BackendRegistry:
    def __init__(self) -> None:
        self._by_type: dict[str, Backend] = {}
        self._backends: dict[str, Backend] = {}

    def register(self, backend: Backend) -> None:
        for t in backend.job_types:
            if t in self._by_type:
                raise ValueError(f"任务类型已被注册: {t}")
        self._backends[backend.name] = backend
        for t in backend.job_types:
            self._by_type[t] = backend

    def for_type(self, job_type: str) -> Backend | None:
        return self._by_type.get(job_type)

    def types(self) -> list[str]:
        return sorted(self._by_type)

    def backends(self) -> list[Backend]:
        return list(self._backends.values())


def build_default_registry(settings) -> BackendRegistry:
    """注册内置后端。"""
    reg = BackendRegistry()
    if settings.enable_fake_backend:
        from .fake import register_fakes

        register_fakes(reg)
    from .ort_qdq import OrtQdqBackend

    reg.register(OrtQdqBackend())
    from .openvino_backend import OpenVinoBackend

    reg.register(OpenVinoBackend())
    from .tensorrt_backend import TensorRtBackend

    reg.register(TensorRtBackend(settings))
    return reg
