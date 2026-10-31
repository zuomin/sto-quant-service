import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import {
  apiGet,
  apiPostJson,
  downloadArtifact,
  errorLines,
  type ArtifactRecord,
  type JobRecord,
} from "../api";
import { statusLabel, typeLabel } from "../copy";
import { Shell } from "./Shell";

function ended(status: string): boolean {
  return status === "succeeded" || status === "failed" || status === "cancelled";
}

export function JobDetail() {
  const { id = "" } = useParams();
  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [logs, setLogs] = useState("");
  const [logError, setLogError] = useState<unknown>(null);
  const [artifacts, setArtifacts] = useState<ArtifactRecord[]>([]);
  const [artifactError, setArtifactError] = useState<unknown>(null);
  const [downloadError, setDownloadError] = useState<unknown>(null);
  const [cancelLocked, setCancelLocked] = useState(false);
  const [cancelError, setCancelError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;

    const loadLogs = async () => {
      try {
        const text = await apiGet<string>(`/api/v1/jobs/${encodeURIComponent(id)}/logs?tail=200`, ac.signal);
        if (!stopped) {
          setLogs(text);
          setLogError(null);
        }
      } catch (reason: unknown) {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        if (!stopped) setLogError(reason);
      }
    };

    const loadArtifacts = async () => {
      try {
        const data = await apiGet<{ artifacts: ArtifactRecord[] }>(
          `/api/v1/jobs/${encodeURIComponent(id)}/artifacts`,
          ac.signal,
        );
        if (!stopped) {
          setArtifacts(data.artifacts);
          setArtifactError(null);
        }
      } catch (reason: unknown) {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        if (!stopped) setArtifactError(reason);
      }
    };

    const tick = async () => {
      try {
        const next = await apiGet<JobRecord>(`/api/v1/jobs/${encodeURIComponent(id)}`, ac.signal);
        if (stopped) return;
        setJob(next);
        setError(null);
        if (next.status === "queued" || next.status === "running") {
          await loadLogs();
          if (stopped) return;
          timer = window.setTimeout(() => void tick(), 2000);
          return;
        }
        if (ended(next.status)) {
          await loadLogs();
          await loadArtifacts();
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };

    void tick();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [id]);

  async function onCancel() {
    setCancelLocked(true);
    setCancelError(null);
    try {
      await apiPostJson<JobRecord>(`/api/v1/jobs/${encodeURIComponent(id)}/cancel`, {});
    } catch (reason: unknown) {
      setCancelLocked(false);
      setCancelError(reason);
    }
  }

  async function onDownload(name: string) {
    setDownloadError(null);
    try {
      await downloadArtifact(id, name);
    } catch (reason: unknown) {
      setDownloadError(reason);
    }
  }

  const active = job?.status === "queued" || job?.status === "running";
  return (
    <Shell showNav>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {job ? (
        <>
          <h1>
            {typeLabel(job.type)} <span className="status">{statusLabel(job.status)}</span>
          </h1>
          <p className="note">时间是 UTC</p>
          <p>created_at {job.created_at}</p>
          {job.started_at ? <p>started_at {job.started_at}</p> : null}
          {job.finished_at ? <p>finished_at {job.finished_at}</p> : null}
          {job.error ? <p>{job.error}</p> : null}
          {job.error_reason ? <p className="note">{job.error_reason}</p> : null}
          {job.result != null ? (
            <details>
              <summary>结果</summary>
              <pre className="log">{JSON.stringify(job.result, null, 2)}</pre>
            </details>
          ) : null}
          <h2>日志</h2>
          <pre className="log">{logs.trim() ? logs : "暂无日志"}</pre>
          {errorLines(logError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          <h2>产物</h2>
          {errorLines(artifactError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          {errorLines(downloadError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          {!artifactError && (!ended(job.status) || artifacts.length === 0) ? <p>还没有产物</p> : null}
          {!artifactError && artifacts.length > 0 ? (
            <ul className="entries">
              {artifacts.map((item) => (
                <li key={item.name} className="entry">
                  <span>
                    {item.name} {item.size}
                  </span>
                  <button type="button" onClick={() => void onDownload(item.name)}>
                    下载
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
          {active ? (
            <p>
              <button type="button" disabled={cancelLocked} onClick={() => void onCancel()}>
                {cancelLocked ? "正在取消" : "取消任务"}
              </button>
            </p>
          ) : null}
          {errorLines(cancelError).map((line) => (
            <p key={line}>{line}</p>
          ))}
        </>
      ) : null}
    </Shell>
  );
}
