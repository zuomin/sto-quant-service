export type ModelRecord = {
  id: string;
  model_id?: string;
  status: string;
  original_name?: string | null;
  size?: number | null;
  error?: string | null;
  duplicate?: boolean;
};

export type CalibrationRecord = {
  id: string;
  calibration_id: string;
  status: string;
  images?: number | null;
  bytes?: number | null;
  error?: string | null;
};

export type JobRecord = {
  id: string;
  type: string;
  model_id: string;
  calibration_id?: string | null;
  options: Record<string, unknown>;
  status: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
  error_reason?: string | null;
};

export type ArtifactRecord = { name: string; size: number; sha256: string };

export type CapabilitiesRecord = {
  job_types: string[];
  environment: {
    onnxruntime: Record<string, unknown> | null;
    tensorrt: Record<string, unknown> | null;
    openvino: Record<string, unknown> | null;
    gpu: Array<Record<string, string>> | null;
  };
  backends: Record<string, { job_types: string[]; requires_gpu: boolean }>;
  limits: {
    max_upload_mb?: number | null;
    max_concurrent_jobs?: number | null;
    max_gpu_jobs?: number | null;
    job_timeout_seconds?: number | null;
  };
};

export function authorizationHeader(token: string): Record<string, string> {
  if (!token) return {};
  return { Authorization: `Bearer ${token}` };
}

function currentToken(): string {
  const value = import.meta.env.VITE_QS_API_TOKEN;
  return typeof value === "string" ? value : "";
}

export function messageFromResponse(
  status: number,
  bodyText: string,
): { detail: string; note: string | null } {
  let detail = "服务没有返回可读的错误";
  try {
    const parsed: unknown = JSON.parse(bodyText);
    if (parsed !== null && typeof parsed === "object" && "error" in parsed) {
      const error = (parsed as { error: unknown }).error;
      if (typeof error === "string") detail = error;
    }
  } catch {
    /* 非 JSON */
  }
  const note =
    status === 401
      ? "未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。"
      : null;
  return { detail, note };
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly note: string | null;

  constructor(status: number, detail: string, note: string | null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.note = note;
  }
}

export function errorLines(error: unknown): string[] {
  if (error instanceof DOMException && error.name === "AbortError") return [];
  if (error instanceof ApiError) return error.note ? [error.detail, error.note] : [error.detail];
  return [];
}

export type ApiResult<T> = { status: number; data: T };

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

async function apiFetch(path: string, init: RequestInit, signal?: AbortSignal): Promise<Response> {
  const headers = new Headers(authorizationHeader(currentToken()));
  if (init.headers) new Headers(init.headers).forEach((value, key) => headers.set(key, value));
  try {
    const response = await fetch(path, { ...init, headers, signal });
    if (!response.ok) {
      const parsed = messageFromResponse(response.status, await response.text());
      throw new ApiError(response.status, parsed.detail, parsed.note);
    }
    return response;
  } catch (error) {
    if (error instanceof ApiError || isAbort(error)) throw error;
    throw new ApiError(0, "无法连接服务", null);
  }
}

async function readBody<T>(response: Response): Promise<T> {
  if (response.status === 204) return undefined as T;
  const type = response.headers.get("content-type") ?? "";
  if (type.includes("text/plain")) return (await response.text()) as T;
  return (await response.json()) as T;
}

export async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await apiFetch(path, { method: "GET" }, signal);
  return readBody<T>(response);
}

export async function apiPostJson<T>(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<ApiResult<T>> {
  const response = await apiFetch(
    path,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
    signal,
  );
  return { status: response.status, data: await readBody<T>(response) };
}

export async function apiPostForm<T>(
  path: string,
  form: FormData,
  signal?: AbortSignal,
): Promise<ApiResult<T>> {
  const response = await apiFetch(path, { method: "POST", body: form }, signal);
  return { status: response.status, data: await readBody<T>(response) };
}

export async function apiDelete<T>(path: string, signal?: AbortSignal): Promise<ApiResult<T>> {
  const response = await apiFetch(path, { method: "DELETE" }, signal);
  return { status: response.status, data: await readBody<T>(response) };
}

export async function downloadArtifact(jobId: string, name: string, signal?: AbortSignal): Promise<void> {
  const response = await apiFetch(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(name)}`,
    { method: "GET" },
    signal,
  );
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
