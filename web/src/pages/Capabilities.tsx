import { useEffect, useState } from "react";
import { apiGet, errorLines, type CapabilitiesRecord } from "../api";
import { isJobType, JOB_TYPE_LABEL } from "../copy";
import { Shell } from "./Shell";

const LIMITS = [
  ["max_upload_mb", "单次上传上限（MB）"],
  ["max_concurrent_jobs", "同时运行的任务"],
  ["max_gpu_jobs", "同时占用 GPU 的任务"],
  ["job_timeout_seconds", "单任务超时（秒）"],
] as const;

function leaf(value: unknown): string {
  if (value === null || value === undefined || value === "") return "无";
  if (typeof value === "boolean") return value ? "是" : "否";
  if (typeof value === "string" || typeof value === "number") return String(value);
  if (Array.isArray(value)) {
    if (value.length === 0) return "无";
    return value.map((item) => (item !== null && typeof item === "object" ? JSON.stringify(item) : leaf(item))).join("、");
  }
  return JSON.stringify(value);
}

function KeyLines({ value }: { value: Record<string, unknown> | null }) {
  if (!value) return <p>无</p>;
  const entries = Object.entries(value);
  if (entries.length === 0) return <p>无</p>;
  return (
    <>
      {entries.map(([key, item]) => (
        <p key={key}>
          {key} {leaf(item)}
        </p>
      ))}
    </>
  );
}

export function Capabilities() {
  const [data, setData] = useState<CapabilitiesRecord | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    apiGet<CapabilitiesRecord>("/api/v1/capabilities", ac.signal)
      .then((row) => setData(row))
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason);
      });
    return () => ac.abort();
  }, []);

  const gpu = data?.environment.gpu;
  const gpuEmpty = gpu == null || gpu.length === 0;
  return (
    <Shell showNav>
      <h1>环境</h1>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {data ? (
        <>
          <h2>已注册任务类型</h2>
          {data.job_types.map((type) => (
            <p key={type}>{isJobType(type) ? `${type}　${JOB_TYPE_LABEL[type]}` : type}</p>
          ))}
          <hr />
          <h2>限制</h2>
          {LIMITS.map(([key, label]) => (
            <p key={key}>
              {label} {leaf(data.limits[key])}
            </p>
          ))}
          <hr />
          <h2>环境</h2>
          <h2>onnxruntime</h2>
          <KeyLines value={data.environment.onnxruntime} />
          <h2>tensorrt</h2>
          <KeyLines value={data.environment.tensorrt} />
          <h2>openvino</h2>
          <KeyLines value={data.environment.openvino} />
          <h2>gpu</h2>
          {gpuEmpty ? <p>未检测到 GPU</p> : gpu?.map((item, index) => <KeyLines key={index} value={item} />)}
          <hr />
          <h2>后端</h2>
          {Object.entries(data.backends).map(([name, backend]) => (
            <p key={name}>
              {name} {backend.job_types.join("、")} {backend.requires_gpu ? "需要 GPU" : "不需要 GPU"}
            </p>
          ))}
        </>
      ) : null}
    </Shell>
  );
}
