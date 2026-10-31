export type SourceMode = "upload" | "local" | "oss" | "url";

export type SourceDraft = {
  mode: SourceMode;
  file: File | null;
  path: string;
  objectKey: string;
  bucket: string;
  endpoint: string;
  region: string;
  maxObjects: string;
  url: string;
};

export function emptySourceDraft(): SourceDraft {
  return {
    mode: "upload",
    file: null,
    path: "",
    objectKey: "",
    bucket: "",
    endpoint: "",
    region: "",
    maxObjects: "",
    url: "",
  };
}

export type SourceBody =
  | { kind: "form"; body: FormData }
  | { kind: "json"; body: { source: Record<string, unknown> } };

export function buildSourceBody(
  resource: "model" | "calibration",
  draft: SourceDraft,
): { ok: true; body: SourceBody } | { ok: false; error: string } {
  if (draft.mode === "upload") {
    if (!draft.file) return { ok: false, error: "请选择文件" };
    const name = draft.file.name.toLowerCase();
    if (resource === "model" && !name.endsWith(".onnx")) return { ok: false, error: "请选择 .onnx 文件" };
    if (resource === "calibration" && !name.endsWith(".zip")) return { ok: false, error: "请选择 .zip 文件" };
    const body = new FormData();
    body.append("file", draft.file);
    return { ok: true, body: { kind: "form", body } };
  }
  if (draft.mode === "local") {
    const path = draft.path.trim();
    if (!path.startsWith("/")) return { ok: false, error: "path 必须是服务器上的绝对路径" };
    return { ok: true, body: { kind: "json", body: { source: { type: "local", path } } } };
  }
  if (draft.mode === "oss") {
    const objectKey = draft.objectKey.trim();
    if (!objectKey) return { ok: false, error: "请填写 object" };
    if (objectKey.startsWith("/")) return { ok: false, error: "object 不合法（不能以 / 开头）" };
    if (resource === "model" && objectKey.endsWith("/")) {
      return { ok: false, error: "模型的 object 不能以 / 结尾" };
    }
    if (
      resource === "calibration" &&
      !objectKey.endsWith("/") &&
      !objectKey.toLowerCase().endsWith(".zip")
    ) {
      return { ok: false, error: "校准集的 object 必须是 .zip 对象，或以 / 结尾的前缀" };
    }
    const source: Record<string, unknown> = { type: "oss", object: objectKey };
    if (draft.bucket.trim()) source.bucket = draft.bucket.trim();
    if (draft.endpoint.trim()) source.endpoint = draft.endpoint.trim();
    if (draft.region.trim()) source.region = draft.region.trim();
    if (resource === "calibration" && draft.maxObjects.trim()) {
      const max = Number(draft.maxObjects.trim());
      if (!Number.isInteger(max)) return { ok: false, error: "max_objects 需要是整数" };
      source.max_objects = max;
    }
    return { ok: true, body: { kind: "json", body: { source } } };
  }
  const url = draft.url.trim();
  if (!url.startsWith("https://")) return { ok: false, error: "url 必须是 https 链接" };
  return { ok: true, body: { kind: "json", body: { source: { type: "url", url } } } };
}
