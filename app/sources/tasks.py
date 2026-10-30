"""轻量后台下载任务：线程池 + 每任务取消信号。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

log = logging.getLogger("sto_quant.download")


class DownloadManager:
    def __init__(self, workers: int):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qs-dl")
        self._lock = threading.Lock()
        self._tasks: dict[str, tuple[threading.Event, Future]] = {}

    def submit(self, key: str, fn: Callable[[threading.Event], None]) -> None:
        ev = threading.Event()

        def run():
            try:
                fn(ev)
            except Exception as e:  # noqa: BLE001 - fn 应自行处理；只记录类型，避免泄露 URL
                log.warning("下载任务异常 key=%s err=%s", key, type(e).__name__)
            finally:
                with self._lock:
                    self._tasks.pop(key, None)

        with self._lock:
            fut = self.pool.submit(run)
            self._tasks[key] = (ev, fut)

    def active(self, key: str) -> bool:
        with self._lock:
            return key in self._tasks

    def cancel(self, key: str, wait: float = 10.0) -> None:
        """通知取消并等待任务收尾（任务在每个数据块上检查信号，通常很快）。"""
        with self._lock:
            item = self._tasks.get(key)
        if item is None:
            return
        ev, fut = item
        ev.set()
        if not fut.cancel():
            try:
                fut.result(timeout=wait)
            except Exception:  # noqa: BLE001
                pass

    def shutdown(self) -> None:
        with self._lock:
            items = list(self._tasks.values())
        for ev, _ in items:
            ev.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
