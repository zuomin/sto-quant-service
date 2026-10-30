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

    def add_file(
        self,
        src: Path,
        *,
        move: bool,
        original_name: str,
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
            "status": "ready",
            "source": source or {"type": "upload"},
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

    # ---- 异步下载中的记录：id 为随机 uuid（sha256 下载完成前未知），存放在 _pending/ ----
    @property
    def _pending_dir(self) -> Path:
        return self.root / "_pending"

    def valid_pending_id(self, rid: str) -> bool:
        return len(rid) == 32 and all(c in "0123456789abcdef" for c in rid)

    def new_pending(self, source: dict[str, Any]) -> dict[str, Any]:
        rid = uuid.uuid4().hex
        rec = {"id": rid, "status": "downloading", "error": None, "source": source}
        atomic_write_json(self._pending_dir / f"{rid}.json", rec)
        return rec

    def get_pending(self, rid: str) -> dict[str, Any] | None:
        if not self.valid_pending_id(rid):
            return None
        p = self._pending_dir / f"{rid}.json"
        try:
            return json.loads(p.read_text("utf-8"))
        except (OSError, ValueError):
            return None

    def finish_pending(self, rid: str, meta: dict[str, Any]) -> None:
        """下载完成：记录指向内容寻址 blob；若 blob 早已存在则标记 duplicate_of。"""
        rec = self.get_pending(rid)
        if rec is None:  # 已被 DELETE
            return
        rec.update(
            status="ready",
            error=None,
            model_id=meta["sha256"],
            sha256=meta["sha256"],
            size=meta["size"],
            original_name=meta.get("original_name"),
            inputs=meta.get("inputs", []),
            outputs=meta.get("outputs", []),
            opset=meta.get("opset"),
            producer=meta.get("producer"),
            duplicate_of=meta["sha256"] if meta.get("duplicate") else None,
        )
        atomic_write_json(self._pending_dir / f"{rid}.json", rec)

    def fail_pending(self, rid: str, error: str) -> None:
        rec = self.get_pending(rid)
        if rec is None:
            return
        rec.update(status="failed", error=error)
        atomic_write_json(self._pending_dir / f"{rid}.json", rec)

    def delete_pending(self, rid: str) -> None:
        (self._pending_dir / f"{rid}.json").unlink(missing_ok=True)

    def list_pending(self) -> list[dict[str, Any]]:
        if not self._pending_dir.exists():
            return []
        out = []
        for p in sorted(self._pending_dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text("utf-8")))
            except (OSError, ValueError):
                continue
        return out

    def recover_pending(self) -> int:
        n = 0
        for rec in self.list_pending():
            if rec.get("status") == "downloading":
                self.fail_pending(rec["id"], "server_restarted")
                n += 1
        return n

    def resolve_ready(self, model_id: str) -> tuple[str | None, dict[str, Any] | None]:
        """任务引用的 model_id（sha256 或下载记录 id）-> (sha256 或 None, 记录或 None)。"""
        if self.valid_id(model_id):
            return (model_id, None) if self.get(model_id) else (None, None)
        rec = self.get_pending(model_id)
        if rec is None:
            return None, None
        return (rec.get("model_id") if rec["status"] == "ready" else None), rec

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

    def _finish(
        self, cid: str, tmp_root: Path, images: int, nbytes: int, src: dict[str, Any]
    ) -> dict:
        final = self.root / cid
        os.replace(tmp_root, final)
        meta = {
            "calibration_id": cid,
            "id": cid,
            "status": "ready",
            "error": None,
            "images": images,
            "bytes": nbytes,
            "source": src,
        }
        atomic_write_json(final / "meta.json", meta)
        return meta

    # ---- 异步下载：先建 status=downloading 的记录，完成后把 work/images 换入 ----
    def new_pending(self, source: dict[str, Any]) -> dict[str, Any]:
        cid = uuid.uuid4().hex
        meta = {
            "calibration_id": cid,
            "id": cid,
            "status": "downloading",
            "error": None,
            "images": 0,
            "bytes": 0,
            "source": source,
        }
        atomic_write_json(self.root / cid / "meta.json", meta)
        return meta

    def work_dir(self, cid: str) -> Path:
        return self.root / cid / ".work"

    def finish_pending(self, cid: str, images: int, nbytes: int) -> None:
        meta = self.get(cid)
        if meta is None:  # 已被 DELETE
            return
        os.replace(self.work_dir(cid) / "images", self.root / cid / "images")
        shutil.rmtree(self.work_dir(cid), ignore_errors=True)
        meta.update(status="ready", error=None, images=images, bytes=nbytes)
        atomic_write_json(self.root / cid / "meta.json", meta)

    def fail_pending(self, cid: str, error: str) -> None:
        meta = self.get(cid)
        shutil.rmtree(self.work_dir(cid), ignore_errors=True)
        if meta is None:
            return
        meta.update(status="failed", error=error)
        atomic_write_json(self.root / cid / "meta.json", meta)

    def delete(self, cid: str) -> None:
        if self.valid_id(cid):
            shutil.rmtree(self.root / cid, ignore_errors=True)

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            m = d / "meta.json"
            if m.exists():
                out.append(json.loads(m.read_text("utf-8")))
        return out

    def recover_pending(self) -> int:
        n = 0
        for m in self.list():
            if m.get("status") == "downloading":
                self.fail_pending(m["calibration_id"], "server_restarted")
                n += 1
        return n

    def add_zip(self, zip_path: Path, source: dict[str, Any] | None = None) -> dict[str, Any]:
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
        return self._finish(cid, tmp_root, n, b, source or {"type": "upload"})

    def add_dir(self, src_dir: Path, source: dict[str, Any] | None = None) -> dict[str, Any]:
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
        return self._finish(
            cid, tmp_root, copied, total, source or {"type": "local", "path": str(src_dir)}
        )
