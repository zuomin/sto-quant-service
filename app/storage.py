"""内容寻址模型库（sha256）与校准集库，原子写入。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .errors import ApiError, bad_request, too_large
from .security import UnsafeZipError, safe_extract_zip


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


async def spool_upload(upload, tmp_dir: Path, max_bytes: int) -> Path:
    """把 UploadFile 流式写入磁盘，超限立即中止并删除临时文件。"""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=tmp_dir, suffix=".upload")
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise too_large(f"上传文件超过大小上限 {max_bytes // (1024 * 1024)} MB")
                out.write(chunk)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def onnx_info(path: Path) -> dict[str, Any]:
    """解析 ONNX 元信息；onnx 不可用时仅做最小检查。非法 ONNX 抛 ApiError(400)。"""
    try:
        import onnx
        from onnx import TensorProto
    except ImportError:  # pragma: no cover - onnx 是核心依赖
        return {"inputs": [], "outputs": [], "opset": None, "producer": None}
    try:
        model = onnx.load(str(path), load_external_data=False)
        onnx.checker.check_model(model)
    except Exception as e:
        raise bad_request(f"不是有效的 ONNX 模型: {str(e)[:200]}") from e
    for t in model.graph.initializer:
        if t.data_location == TensorProto.EXTERNAL:
            raise bad_request("暂不支持带外部数据（external data）的 ONNX，请合并为单文件")

    def _vi(v) -> dict[str, Any]:
        tt = v.type.tensor_type
        shape: list[Any] = []
        if tt.HasField("shape"):
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    shape.append(d.dim_value)
                elif d.HasField("dim_param") and d.dim_param:
                    shape.append(d.dim_param)
                else:
                    shape.append(None)
        try:
            dtype = TensorProto.DataType.Name(tt.elem_type).lower()
        except ValueError:
            dtype = str(tt.elem_type)
        return {"name": v.name, "dtype": dtype, "shape": shape}

    init_names = {t.name for t in model.graph.initializer}
    inputs = [_vi(i) for i in model.graph.input if i.name not in init_names]
    outputs = [_vi(o) for o in model.graph.output]
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    return {
        "inputs": inputs,
        "outputs": outputs,
        "opset": opset,
        "producer": model.producer_name or None,
    }


class ModelStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, model_id: str) -> Path:
        return self.root / model_id

    def valid_id(self, model_id: str) -> bool:
        return len(model_id) == 64 and all(c in "0123456789abcdef" for c in model_id)

    def add_file(self, src: Path, *, move: bool, original_name: str) -> dict[str, Any]:
        """校验并入库；move=True 时源文件被移动（上传临时文件）。重复内容自动去重。"""
        info = onnx_info(src)
        sha = sha256_file(src)
        d = self._dir(sha)
        meta_path = d / "meta.json"
        if meta_path.exists():
            if move:
                src.unlink(missing_ok=True)
            meta = json.loads(meta_path.read_text("utf-8"))
            meta["duplicate"] = True
            return meta
        d.mkdir(parents=True, exist_ok=True)
        target = d / "model.onnx"
        tmp = d / f".model.{uuid.uuid4().hex}.tmp"
        if move:
            shutil.move(str(src), tmp)
        else:
            shutil.copyfile(src, tmp)
        os.replace(tmp, target)
        meta = {
            "model_id": sha,
            "sha256": sha,
            "size": target.stat().st_size,
            "original_name": original_name,
            **info,
        }
        atomic_write_json(meta_path, meta)
        meta = dict(meta)
        meta["duplicate"] = False
        return meta

    def get(self, model_id: str) -> dict[str, Any] | None:
        if not self.valid_id(model_id):
            return None
        p = self._dir(model_id) / "meta.json"
        if not p.exists():
            return None
        return json.loads(p.read_text("utf-8"))

    def path(self, model_id: str) -> Path:
        return self._dir(model_id) / "model.onnx"

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            m = d / "meta.json"
            if m.exists():
                out.append(json.loads(m.read_text("utf-8")))
        return out


class CalibrationStore:
    def __init__(self, root: Path, *, max_files: int, max_bytes: int, max_ratio: int):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_files, self.max_bytes, self.max_ratio = max_files, max_bytes, max_ratio

    def valid_id(self, cid: str) -> bool:
        return len(cid) == 32 and all(c in "0123456789abcdef" for c in cid)

    def images_dir(self, cid: str) -> Path:
        return self.root / cid / "images"

    def get(self, cid: str) -> dict[str, Any] | None:
        if not self.valid_id(cid):
            return None
        p = self.root / cid / "meta.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else None

    def _finish(self, cid: str, tmp_root: Path, images: int, nbytes: int, src: str) -> dict:
        final = self.root / cid
        os.replace(tmp_root, final)
        meta = {"calibration_id": cid, "images": images, "bytes": nbytes, "source": src}
        atomic_write_json(final / "meta.json", meta)
        return meta

    def add_zip(self, zip_path: Path) -> dict[str, Any]:
        cid = uuid.uuid4().hex
        tmp_root = self.root / f".tmp-{cid}"
        try:
            n, b = safe_extract_zip(
                zip_path,
                tmp_root / "images",
                max_files=self.max_files,
                max_total_bytes=self.max_bytes,
                max_ratio=self.max_ratio,
            )
        except UnsafeZipError as e:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise bad_request(f"校准集 zip 不合法: {e}") from e
        except BaseException:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise
        return self._finish(cid, tmp_root, n, b, "zip")

    def add_dir(self, src_dir: Path) -> dict[str, Any]:
        from .security import IMAGE_EXTS

        files: Iterable[Path] = sorted(
            p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        files = list(files)
        if not files:
            raise bad_request("目录中没有图片文件")
        if len(files) > self.max_files:
            raise bad_request(f"图片数量超过上限 {self.max_files}")
        cid = uuid.uuid4().hex
        tmp_root = self.root / f".tmp-{cid}"
        img_dir = tmp_root / "images"
        img_dir.mkdir(parents=True)
        total = 0
        copied = 0
        try:
            for p in files:
                if p.is_symlink():
                    continue
                total += p.stat().st_size
                if total > self.max_bytes:
                    raise bad_request("目录总大小超过上限")
                shutil.copyfile(p, img_dir / f"{copied:06d}{p.suffix.lower()}")
                copied += 1
            if copied == 0:
                raise bad_request("目录中没有可用的图片文件")
        except ApiError:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise
        return self._finish(cid, tmp_root, copied, total, "server_path")
