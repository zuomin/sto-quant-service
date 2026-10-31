import { useState } from "react";
import { buildSourceBody, emptySourceDraft, type SourceBody, type SourceMode } from "../sourcePayload";

const MODES: { id: SourceMode; label: string }[] = [
  { id: "upload", label: "上传" },
  { id: "local", label: "本地路径" },
  { id: "oss", label: "OSS" },
  { id: "url", label: "直链" },
];

export function SourceFields({
  resource,
  busy,
  onSubmit,
}: {
  resource: "model" | "calibration";
  busy: boolean;
  onSubmit: (body: SourceBody) => void;
}) {
  const [draft, setDraft] = useState(emptySourceDraft);
  const [error, setError] = useState<string | null>(null);
  const patch = (partial: Partial<typeof draft>) => setDraft((prev) => ({ ...prev, ...partial }));

  function submit() {
    const built = buildSourceBody(resource, draft);
    if (!built.ok) {
      setError(built.error);
      return;
    }
    setError(null);
    onSubmit(built.body);
  }

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <div>
        {MODES.map((mode) => (
          <button
            key={mode.id}
            type="button"
            className={draft.mode === mode.id ? "text-button current" : "text-button"}
            onClick={() => patch({ mode: mode.id })}
          >
            {mode.label}
          </button>
        ))}
      </div>
      {draft.mode === "upload" ? (
        <label className="field">
          文件
          <input
            type="file"
            accept={resource === "model" ? ".onnx" : ".zip"}
            onChange={(event) => patch({ file: event.target.files?.[0] ?? null })}
          />
        </label>
      ) : null}
      {draft.mode === "local" ? (
        <>
          <label className="field">
            路径
            <input value={draft.path} onChange={(event) => patch({ path: event.target.value })} />
          </label>
          <p className="note">服务器上的绝对路径，且必须在允许的目录内。</p>
          {resource === "calibration" ? <p className="note">校准集可以是图片目录或 zip。</p> : null}
        </>
      ) : null}
      {draft.mode === "oss" ? (
        <>
          <p className="note">凭证只在服务器上配置。不要把密钥贴到这里。</p>
          <label className="field">
            object
            <input value={draft.objectKey} onChange={(event) => patch({ objectKey: event.target.value })} />
          </label>
          {resource === "calibration" ? (
            <p className="note">以 / 结尾表示图片前缀，否则必须是 .zip。object 不能以 / 开头。</p>
          ) : null}
          <label className="field">
            bucket
            <input value={draft.bucket} onChange={(event) => patch({ bucket: event.target.value })} />
          </label>
          {resource === "calibration" ? (
            <label className="field">
              max_objects
              <input value={draft.maxObjects} onChange={(event) => patch({ maxObjects: event.target.value })} />
            </label>
          ) : null}
          <details>
            <summary>高级选项</summary>
            <label className="field">
              endpoint
              <input value={draft.endpoint} onChange={(event) => patch({ endpoint: event.target.value })} />
            </label>
            <label className="field">
              region
              <input value={draft.region} onChange={(event) => patch({ region: event.target.value })} />
            </label>
          </details>
        </>
      ) : null}
      {draft.mode === "url" ? (
        <>
          <label className="field">
            URL
            <input value={draft.url} onChange={(event) => patch({ url: event.target.value })} />
          </label>
          <p className="note">使用 https。签名留在链接里即可，服务不会把链接原文返回来。</p>
        </>
      ) : null}
      {error ? <p>{error}</p> : null}
      <button type="submit" disabled={busy}>
        {busy ? (draft.mode === "upload" ? "正在上传" : "正在提交") : "登记"}
      </button>
    </form>
  );
}
