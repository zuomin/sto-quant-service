"""SQLite 任务存储：标准库 sqlite3，每次操作一个连接，WAL。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Job, JobStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  model_id TEXT NOT NULL,
  calibration_id TEXT,
  options TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  result TEXT,
  error TEXT,
  error_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JobStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(_SCHEMA)
            c.commit()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    @staticmethod
    def _to_job(r: sqlite3.Row) -> Job:
        return Job(
            id=r["id"],
            type=r["type"],
            model_id=r["model_id"],
            calibration_id=r["calibration_id"],
            options=json.loads(r["options"]),
            status=JobStatus(r["status"]),
            created_at=r["created_at"],
            started_at=r["started_at"],
            finished_at=r["finished_at"],
            result=json.loads(r["result"]) if r["result"] else None,
            error=r["error"],
            error_reason=r["error_reason"],
        )

    def create(self, job_id: str, type_: str, model_id: str, calib: str | None, options: dict):
        with closing(self._conn()) as c:
            c.execute(
                "INSERT INTO jobs(id,type,model_id,calibration_id,options,status,created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (job_id, type_, model_id, calib, json.dumps(options), "queued", now_iso()),
            )
            c.commit()
        return self.get(job_id)

    def get(self, job_id: str) -> Job | None:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._to_job(r) if r else None

    def list(self, status: str | None = None, type_: str | None = None, limit: int = 50):
        q, args = "SELECT * FROM jobs WHERE 1=1", []
        if status:
            q += " AND status=?"
            args.append(status)
        if type_:
            q += " AND type=?"
            args.append(type_)
        q += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with closing(self._conn()) as c:
            rows = c.execute(q, args).fetchall()
        return [self._to_job(r) for r in rows]

    def transition(
        self,
        job_id: str,
        expect: tuple[JobStatus, ...],
        new: JobStatus,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        reason: str | None = None,
    ) -> bool:
        """条件更新（CAS）：仅当当前状态在 expect 中才变更，返回是否成功。"""
        sets = ["status=?"]
        args: list[Any] = [new.value]
        if new == JobStatus.running:
            sets.append("started_at=?")
            args.append(now_iso())
        if new in (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled):
            sets.append("finished_at=?")
            args.append(now_iso())
        if result is not None:
            sets.append("result=?")
            args.append(json.dumps(result, ensure_ascii=False))
        if error is not None:
            sets.append("error=?")
            args.append(error)
        if reason is not None:
            sets.append("error_reason=?")
            args.append(reason)
        marks = ",".join("?" * len(expect))
        args += [job_id, *[e.value for e in expect]]
        with closing(self._conn()) as c:
            cur = c.execute(
                f"UPDATE jobs SET {','.join(sets)} WHERE id=? AND status IN ({marks})", args
            )
            c.commit()
            return cur.rowcount == 1

    def delete(self, job_id: str) -> None:
        with closing(self._conn()) as c:
            c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            c.commit()

    def recover_stale(self) -> int:
        """启动恢复：崩溃时遗留的 running/queued 任务置为 failed(server_restarted)。"""
        with closing(self._conn()) as c:
            cur = c.execute(
                "UPDATE jobs SET status='failed', finished_at=?, error=?, error_reason=?"
                " WHERE status IN ('running','queued')",
                (now_iso(), "服务重启，任务被中断", "server_restarted"),
            )
            c.commit()
            return cur.rowcount
