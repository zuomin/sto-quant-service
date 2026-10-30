import os
import zipfile

import pytest

from app.security import (
    UnsafeZipError,
    resolve_under_roots,
    safe_artifact_name,
    safe_extract_zip,
    token_ok,
)
from tests.conftest import make_zip, png_bytes

P = png_bytes()


def write(tmp_path, entries):
    z = tmp_path / "t.zip"
    z.write_bytes(make_zip(entries))
    return z


def test_token_ok():
    assert token_ok("a", "a") and not token_ok("a", "b") and not token_ok("a", None)


def test_extract_ok_and_leading_slash(tmp_path):
    z = write(tmp_path, {"/data/imgs/a.png": P, "/data/imgs/b.png": P, "x/readme.txt": b"t"})
    n, b = safe_extract_zip(z, tmp_path / "out")
    assert n == 2 and b == 2 * len(P)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "data__imgs__a.png",
        "data__imgs__b.png",
    ]


@pytest.mark.parametrize(
    "name", ["../evil.png", "a/../../evil.png", "a\\b.png", "C:/x.png", "c:evil.png"]
)
def test_extract_rejects_bad_names(tmp_path, name):
    z = write(tmp_path, {name: P})
    with pytest.raises(UnsafeZipError):
        safe_extract_zip(z, tmp_path / "out")


def test_extract_rejects_duplicates(tmp_path):
    z = tmp_path / "d.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.png", P)
        zf.writestr("/a.png", P)
    with pytest.raises(UnsafeZipError, match="重复"):
        safe_extract_zip(z, tmp_path / "out")


def test_extract_rejects_symlink(tmp_path):
    z = tmp_path / "s.zip"
    with zipfile.ZipFile(z, "w") as zf:
        info = zipfile.ZipInfo("link.png")
        info.external_attr = (0o120777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeZipError, match="符号链接"):
        safe_extract_zip(z, tmp_path / "out")


def test_extract_rejects_encrypted(tmp_path):
    z = tmp_path / "e.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.png", P)
    raw = bytearray(z.read_bytes())
    # 置位 central directory 与 local header 的加密标志（bit0）
    for sig, off in ((b"PK\x01\x02", 8), (b"PK\x03\x04", 6)):
        i = raw.find(sig)
        raw[i + off] |= 1
    z.write_bytes(bytes(raw))
    with pytest.raises(UnsafeZipError, match="加密"):
        safe_extract_zip(z, tmp_path / "out")


def test_extract_limits(tmp_path):
    z = write(tmp_path, {f"{i}.png": P for i in range(5)})
    with pytest.raises(UnsafeZipError, match="文件数"):
        safe_extract_zip(z, tmp_path / "o1", max_files=3)
    with pytest.raises(UnsafeZipError, match="总大小"):
        safe_extract_zip(z, tmp_path / "o2", max_total_bytes=10)


def test_extract_ratio_bomb(tmp_path):
    z = tmp_path / "b.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.png", b"\0" * 5_000_000)
    with pytest.raises(UnsafeZipError, match="压缩比"):
        safe_extract_zip(z, tmp_path / "out", max_ratio=100)


def test_extract_empty_and_not_zip(tmp_path):
    with pytest.raises(UnsafeZipError):
        safe_extract_zip(write(tmp_path, {"a.txt": b"x"}), tmp_path / "o")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"nope")
    with pytest.raises(UnsafeZipError):
        safe_extract_zip(bad, tmp_path / "o2")


@pytest.mark.parametrize("n", ["", "..", "a/b", "a\\b", ".hidden", "a%2fb", "a b", "x" * 300])
def test_artifact_name_rejects(n):
    with pytest.raises(Exception):  # noqa: B017
        safe_artifact_name(n)


def test_artifact_name_ok():
    assert safe_artifact_name("model.int8.engine") == "model.int8.engine"


def test_resolve_under_roots(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "m.onnx").write_bytes(b"x")
    (tmp_path / "secret.onnx").write_bytes(b"x")
    assert resolve_under_roots(str(root / "m.onnx"), [root]).name == "m.onnx"
    for bad in (str(root / ".." / "secret.onnx"), str(tmp_path / "secret.onnx")):
        with pytest.raises(Exception, match="范围"):
            resolve_under_roots(bad, [root])
    os.symlink(tmp_path / "secret.onnx", root / "link.onnx")
    with pytest.raises(Exception, match="范围"):
        resolve_under_roots(str(root / "link.onnx"), [root])
    with pytest.raises(Exception):  # noqa: B017
        resolve_under_roots(str(root / "m.onnx"), [])
