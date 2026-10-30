import os
import time

import pytest

from app.backends import fake
from app.jobs.models import JobStatus
from app.jobs.store import JobStore
from tests.conftest import submit, wait_status


def pid_dead(pid: int, wait: float = 5.0) -> bool:
    end = time.time() + wait
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def wait_file(path, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if path.exists() and path.read_text().strip():
            return path.read_text().strip()
        time.sleep(0.05)
    raise AssertionError("file not created")


def test_success_lifecycle(client, model_id):
    jid = submit(client, model_id, mode="ok")
    j = wait_status(client, jid, {"succeeded"})
    assert j["started_at"] and j["finished_at"] and j["error"] is None
    assert j["result"]["mode"] == "ok" and j["options"]["mode"] == "ok"
    arts = client.get(f"/api/v1/jobs/{jid}/artifacts").json()["artifacts"]
    assert arts[0]["name"] == "out.txt" and arts[0]["size"] == 5 and len(arts[0]["sha256"]) == 64
    r = client.get(f"/api/v1/jobs/{jid}/artifacts/out.txt")
    assert r.status_code == 200 and r.content == b"hello"
    lst = client.get("/api/v1/jobs", params={"status": "succeeded", "type": "fake"}).json()
    assert [x["id"] for x in lst["jobs"]] == [jid]
    assert client.get("/api/v1/jobs", params={"status": "failed"}).json()["jobs"] == []


def test_failure(client, model_id):
    jid = submit(client, model_id, mode="fail")
    j = wait_status(client, jid, {"failed"})
    assert j["error_reason"] == "backend_error" and "fake failure" in j["error"]
    assert "fake failure" in client.get(f"/api/v1/jobs/{jid}/logs").text


def test_create_job_validation(client, model_id):
    r = client.post("/api/v1/jobs", json={"type": "nope", "model_id": model_id})
    assert r.status_code == 400 and "fake" in r.json()["error"] and "fake_gpu" in r.json()["error"]
    r = client.post("/api/v1/jobs", json={"type": "fake", "model_id": "0" * 64})
    assert r.status_code == 404
    r = client.post(
        "/api/v1/jobs", json={"type": "fake", "model_id": model_id, "calibration_id": "0" * 32}
    )
    assert r.status_code == 404
    r = client.post(
        "/api/v1/jobs", json={"type": "fake", "model_id": model_id, "options": {"mode": "zzz"}}
    )
    assert r.status_code == 400 and "options" in r.json()["error"]
    assert client.get("/api/v1/jobs/unknown").status_code == 404


def test_cancel_kills_process_group(client, model_id, tmp_path):
    pidfile = tmp_path / "child.pid"
    jid = submit(client, model_id, mode="spawn", seconds=60, pidfile=str(pidfile))
    wait_status(client, jid, {"running"})
    pid = int(wait_file(pidfile))
    assert not pid_dead(pid, 0.2)
    r = client.post(f"/api/v1/jobs/{jid}/cancel")
    assert r.status_code == 200
    j = wait_status(client, jid, {"cancelled"})
    assert j["finished_at"]
    assert pid_dead(pid), "孙进程未被杀死"
    assert client.post(f"/api/v1/jobs/{jid}/cancel").status_code == 409


def test_cancel_queued_job(make_client, onnx_bytes):
    c = make_client(max_concurrent_jobs=1)
    mid = c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).json()["model_id"]
    j1 = submit(c, mid, mode="sleep", seconds=0.8)
    j2 = submit(c, mid, mode="sleep", seconds=0.1)
    assert c.post(f"/api/v1/jobs/{j2}/cancel").json()["status"] == "cancelled"
    wait_status(c, j1, {"succeeded"})
    time.sleep(0.2)
    assert c.get(f"/api/v1/jobs/{j2}").json()["status"] == "cancelled"


def test_timeout_kills_group(make_client, onnx_bytes, tmp_path):
    c = make_client(job_timeout_seconds=1)
    mid = c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).json()["model_id"]
    pidfile = tmp_path / "t.pid"
    jid = submit(c, mid, mode="spawn", seconds=60, pidfile=str(pidfile))
    j = wait_status(c, jid, {"failed"}, timeout=15)
    assert j["error_reason"] == "timeout"
    assert pid_dead(int(wait_file(pidfile)))
    j2 = submit(c, mid, mode="sleep", seconds=30)
    assert wait_status(c, j2, {"failed"}, timeout=15)["error_reason"] == "timeout"


def test_startup_recovery(make_client, make_settings):
    s = make_settings()
    store = JobStore(s.data_dir / "jobs.sqlite3")
    store.create("a" * 32, "fake", "m", None, {})
    store.create("b" * 32, "fake", "m", None, {})
    store.transition("a" * 32, (JobStatus.queued,), JobStatus.running)
    from starlette.testclient import TestClient

    from app.backends.fake import register_fakes
    from app.backends.registry import BackendRegistry
    from app.main import create_app
    from tests.conftest import AUTH

    reg = BackendRegistry()
    register_fakes(reg)
    with TestClient(create_app(s, reg), headers=AUTH) as c:
        for jid in ("a" * 32, "b" * 32):
            j = c.get(f"/api/v1/jobs/{jid}").json()
            assert j["status"] == "failed" and j["error_reason"] == "server_restarted"


def test_concurrency_cap(make_client, onnx_bytes):
    c = make_client(max_concurrent_jobs=2)
    mid = c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).json()["model_id"]
    ids = [submit(c, mid, mode="sleep", seconds=0.4) for _ in range(4)]
    for i in ids:
        wait_status(c, i, {"succeeded"})
    assert fake.max_active == 2


def test_gpu_semaphore_serialises(make_client, onnx_bytes):
    c = make_client(max_concurrent_jobs=3, max_gpu_jobs=1)
    mid = c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).json()["model_id"]
    ids = [submit(c, mid, "fake_gpu", mode="sleep", seconds=0.3) for _ in range(3)]
    for i in ids:
        wait_status(c, i, {"succeeded"})
    assert fake.max_active == 1
    # 对照：非 GPU 任务可并行
    fake.reset_counters()
    ids = [submit(c, mid, "fake", mode="sleep", seconds=0.4) for _ in range(3)]
    for i in ids:
        wait_status(c, i, {"succeeded"})
    assert fake.max_active == 3


def test_cancel_gpu_waiting_job(make_client, onnx_bytes):
    c = make_client(max_concurrent_jobs=2, max_gpu_jobs=1)
    mid = c.post("/api/v1/models", files={"file": ("m.onnx", onnx_bytes)}).json()["model_id"]
    j1 = submit(c, mid, "fake_gpu", mode="sleep", seconds=1.0)
    wait_status(c, j1, {"running"})
    j2 = submit(c, mid, "fake_gpu", mode="sleep", seconds=0.1)
    time.sleep(0.3)
    assert c.get(f"/api/v1/jobs/{j2}").json()["status"] == "queued"
    c.post(f"/api/v1/jobs/{j2}/cancel")
    wait_status(c, j2, {"cancelled"})
    wait_status(c, j1, {"succeeded"})


def test_logs_tail(client, model_id):
    jid = submit(client, model_id, mode="ok")
    wait_status(client, jid, {"succeeded"})
    full = client.get(f"/api/v1/jobs/{jid}/logs").text
    assert "fake start" in full and "任务成功" in full
    one = client.get(f"/api/v1/jobs/{jid}/logs", params={"tail": 1}).text
    assert one.strip().count("\n") == 0 and "任务成功" in one
    assert client.get(f"/api/v1/jobs/{jid}/logs", params={"tail": 0}).status_code == 422


def test_subprocess_output_in_log(client, model_id, tmp_path):
    jid = submit(client, model_id, mode="spawn", seconds=1, pidfile=str(tmp_path / "p"))
    wait_status(client, jid, {"succeeded"}, timeout=15)
    assert "spawned" in client.get(f"/api/v1/jobs/{jid}/logs").text


@pytest.mark.parametrize(
    "name",
    [
        "..%2f..%2fjob.log",
        "%2e%2e%2fjob.log",
        "..%5cjob.log",
        "a%2fb",
        "nope.txt",
        "%00",
        ".hidden",
    ],
)
def test_artifact_traversal(client, model_id, name):
    jid = submit(client, model_id, mode="ok")
    wait_status(client, jid, {"succeeded"})
    r = client.get(f"/api/v1/jobs/{jid}/artifacts/{name}")
    assert r.status_code in (400, 404) and "error" in r.json()


def test_delete_job(client, model_id):
    jid = submit(client, model_id, mode="sleep", seconds=0.8)
    assert client.delete(f"/api/v1/jobs/{jid}").status_code == 409
    wait_status(client, jid, {"succeeded"})
    wd = client.app.state.manager.workdir(jid)
    assert wd.exists()
    assert client.delete(f"/api/v1/jobs/{jid}").status_code == 204
    assert not wd.exists()
    assert client.get(f"/api/v1/jobs/{jid}").status_code == 404
    assert client.delete(f"/api/v1/jobs/{jid}").status_code == 404
