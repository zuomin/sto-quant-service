import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiGet, errorLines, type JobRecord } from "../api";
import { JOB_STATUS_FILTERS, JOB_TYPE_LABEL, JOB_TYPES, statusLabel, typeLabel } from "../copy";
import { Shell } from "./Shell";

function isActive(status: string): boolean {
  return status === "queued" || status === "running";
}

export function Jobs() {
  const [status, setStatus] = useState("");
  const [type, setType] = useState("");
  const [jobs, setJobs] = useState<JobRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;

    const run = async () => {
      const params = new URLSearchParams({ limit: "50" });
      if (status) params.set("status", status);
      if (type) params.set("type", type);
      try {
        const data = await apiGet<{ jobs: JobRecord[] }>(`/api/v1/jobs?${params.toString()}`, ac.signal);
        if (stopped) return;
        setJobs(data.jobs);
        setError(null);
        if (data.jobs.some((job) => isActive(job.status))) {
          timer = window.setTimeout(() => void run(), 3000);
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };

    void run();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [status, type]);

  return (
    <Shell showNav>
      <h1>任务</h1>
      <p className="note">最近 50 条</p>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <div className="filters">
        <label className="field">
          状态
          <select value={status} onChange={(event) => setStatus(event.target.value)}>
            {JOB_STATUS_FILTERS.map((item) => (
              <option key={item.value || "all"} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          类型
          <select value={type} onChange={(event) => setType(event.target.value)}>
            <option value="">全部</option>
            {JOB_TYPES.map((item) => (
              <option key={item} value={item}>
                {JOB_TYPE_LABEL[item]}
              </option>
            ))}
          </select>
        </label>
      </div>
      {jobs && jobs.length === 0 ? <p>还没有任务</p> : null}
      <div>
        {jobs?.map((job) => (
          <Link key={job.id} className="row" to={`/jobs/${job.id}`}>
            <span>{job.created_at}</span>
            <span>{typeLabel(job.type)}</span>
            <span className="status">{statusLabel(job.status)}</span>
            <span>{job.model_id.slice(0, 12)}</span>
          </Link>
        ))}
      </div>
    </Shell>
  );
}
