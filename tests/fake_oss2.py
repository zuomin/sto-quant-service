"""假的 oss2 模块（不触网）。通过 fake_oss fixture 注入 sys.modules。"""

from __future__ import annotations

import sys
import threading
import time
import types
from dataclasses import dataclass, field


class OssError(Exception):
    def __init__(self, status=500, msg="oss error"):
        super().__init__(msg)
        self.status = status


class NoSuchKey(OssError):
    def __init__(self):
        super().__init__(404, "NoSuchKey")


class NoSuchBucket(OssError):
    def __init__(self):
        super().__init__(404, "NoSuchBucket")


class AccessDenied(OssError):
    def __init__(self):
        super().__init__(403, "AccessDenied")


class RequestError(OssError):
    pass


@dataclass
class FakeOss:
    objects: dict = field(default_factory=dict)  # (bucket, key) -> bytes
    buckets_denied: set = field(default_factory=set)
    keys_denied: set = field(default_factory=set)
    missing_buckets: set = field(default_factory=set)
    auth_calls: list = field(default_factory=list)  # ("Auth"|"StsAuth", args)
    bucket_calls: list = field(default_factory=list)  # (endpoint, bucket)
    downloaded: list = field(default_factory=list)  # keys
    list_calls: list = field(default_factory=list)  # prefixes
    chunk: int = 4
    gate: threading.Event | None = None  # 设置后，下载会阻塞到 gate.set()
    started: threading.Event = field(default_factory=threading.Event)

    def put(self, bucket: str, key: str, data: bytes):
        self.objects[(bucket, key)] = data


def install(monkeypatch) -> FakeOss:
    fake = FakeOss()
    mod = types.ModuleType("oss2")
    exc = types.ModuleType("oss2.exceptions")
    for c in (OssError, NoSuchKey, NoSuchBucket, AccessDenied, RequestError):
        setattr(exc, c.__name__, c)
    mod.exceptions = exc

    def Auth(i, s):  # noqa: N802
        fake.auth_calls.append(("Auth", (i, s)))
        return ("auth", i)

    def StsAuth(i, s, t):  # noqa: N802
        fake.auth_calls.append(("StsAuth", (i, s, t)))
        return ("sts", i)

    class Bucket:
        def __init__(self, auth, endpoint, name, connect_timeout=None, **kw):
            self.name = name
            fake.bucket_calls.append((endpoint, name))

        def _check(self, key):
            if self.name in fake.missing_buckets:
                raise NoSuchBucket()
            if self.name in fake.buckets_denied or (self.name, key) in fake.keys_denied:
                raise AccessDenied()

        def head_object(self, key):
            self._check(key)
            if (self.name, key) not in fake.objects:
                raise NoSuchKey()
            return types.SimpleNamespace(content_length=len(fake.objects[(self.name, key)]))

        def get_object_to_file(self, key, filename, progress_callback=None, **kw):
            self._check(key)
            if (self.name, key) not in fake.objects:
                raise NoSuchKey()
            data = fake.objects[(self.name, key)]
            fake.downloaded.append(key)
            if fake.gate is not None:
                fake.started.set()
                while not fake.gate.is_set():
                    if progress_callback:
                        progress_callback(0, len(data))  # 让取消信号得以生效
                    time.sleep(0.01)
            with open(filename, "wb") as f:
                done = 0
                for i in range(0, len(data), fake.chunk):
                    part = data[i : i + fake.chunk]
                    f.write(part)
                    done += len(part)
                    if progress_callback:
                        progress_callback(done, len(data))
            return types.SimpleNamespace(status=200)

    def ObjectIteratorV2(bucket, prefix="", **kw):  # noqa: N802
        bucket._check("")
        fake.list_calls.append(prefix)
        for (b, k), v in sorted(fake.objects.items()):
            if b == bucket.name and k.startswith(prefix):
                yield types.SimpleNamespace(key=k, size=len(v))

    mod.Auth, mod.StsAuth, mod.Bucket, mod.ObjectIteratorV2 = (
        Auth,
        StsAuth,
        Bucket,
        ObjectIteratorV2,
    )
    monkeypatch.setitem(sys.modules, "oss2", mod)
    monkeypatch.setitem(sys.modules, "oss2.exceptions", exc)
    return fake
