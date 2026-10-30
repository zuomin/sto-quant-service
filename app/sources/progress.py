"""下载预算：大小上限、总时限、取消。"""

from __future__ import annotations

import threading
import time

from ..errors import ApiError


class DownloadCancelled(Exception):
    """下载被用户取消（DELETE）。"""


class Budget:
    def __init__(
        self, max_bytes: int, timeout_seconds: float, cancel: threading.Event | None = None
    ):
        self.max_bytes = max_bytes
        self.deadline = time.monotonic() + timeout_seconds
        self.cancel = cancel

    def with_limit(self, max_bytes: int) -> Budget:
        """共享时限与取消信号、但大小上限不同的预算。"""
        b = Budget(max_bytes, 0, self.cancel)
        b.deadline = self.deadline
        return b

    def check(self, nbytes: int = 0) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise DownloadCancelled()
        if time.monotonic() > self.deadline:
            raise ApiError(504, "下载总耗时超过上限（QS_DOWNLOAD_TIMEOUT_SECONDS）")
        if nbytes > self.max_bytes:
            mb = max(self.max_bytes // (1024 * 1024), 1)
            raise ApiError(413, f"文件超过大小上限（约 {mb} MB）")

    def callback(self, base: int = 0):
        """oss2 风格进度回调 (consumed, total)；base 为此前已下载字节数。"""

        def cb(consumed: int, total: int | None = None) -> None:
            self.check(base + consumed)

        return cb
