import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  apiDelete,
  apiGet,
  apiPostForm,
  apiPostJson,
  errorLines,
  type ModelRecord,
} from "../api";
import type { SourceBody } from "../sourcePayload";
import { statusLabel } from "../copy";
import { wizardReturnTarget } from "../wizardReturn";
import { Shell } from "./Shell";
import { SourceFields } from "./SourceFields";

function modelName(row: ModelRecord): string {
  if (row.original_name) return row.original_name;
  return (row.model_id || row.id).slice(0, 12);
}

export function Models() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const returnPath = params.get("return") ?? "";
  const passthroughModel = params.get("model");
  const passthroughCal = params.get("calibration");
  const back = wizardReturnTarget(returnPath, { model: passthroughModel, calibration: passthroughCal });
  const [rows, setRows] = useState<ModelRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [acting, setActing] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;
    const run = async () => {
      try {
        const data = await apiGet<{ models: ModelRecord[] }>("/api/v1/models", ac.signal);
        if (stopped) return;
        setRows(data.models);
        setError(null);
        if (data.models.some((row) => row.status === "downloading")) {
          timer = window.setTimeout(() => void run(), 2000);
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
  }, [formKey, acting]);

  async function onSubmit(body: SourceBody) {
    setBusy(true);
    setNotice(null);
    setError(null);
    try {
      const result =
        body.kind === "form"
          ? await apiPostForm<ModelRecord>("/api/v1/models", body.body)
          : await apiPostJson<ModelRecord>("/api/v1/models", body.body);
      const ready = result.status !== 202 && result.data.status === "ready" && result.data.model_id;
      if (ready && result.data.model_id) {
        const target = wizardReturnTarget(returnPath, {
          model: result.data.model_id,
          calibration: passthroughCal,
        });
        if (result.status === 200) {
          if (target) {
            navigate(target, { state: { notice: "已有相同内容，使用已有模型" } });
            return;
          }
          setNotice("已有相同内容，使用已有模型");
        } else if (target) {
          navigate(target);
          return;
        }
      }
      setFormKey((value) => value + 1);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }

  async function onAct(id: string) {
    setActing(id);
    setError(null);
    try {
      await apiDelete(`/api/v1/models/${encodeURIComponent(id)}`);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setActing(null);
    }
  }

  return (
    <Shell showNav>
      <h1>模型</h1>
      {back ? (
        <p>
          <Link to={back}>返回向导</Link>
        </p>
      ) : null}
      {notice ? <p>{notice}</p> : null}
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {rows && rows.length === 0 ? <p>还没有模型</p> : null}
      <div>
        {rows?.map((row) => (
          <div key={row.id} className="row">
            <span>{modelName(row)}</span>
            <span className="status">{statusLabel(row.status)}</span>
            <span>{row.size == null ? "无" : String(row.size)}</span>
            <span>{(row.status === "failed" || row.status === "downloading") && row.error ? row.error : ""}</span>
            {row.status === "downloading" ? (
              <button type="button" disabled={acting === row.id} onClick={() => void onAct(row.id)}>
                {acting === row.id ? "正在取消" : "取消下载"}
              </button>
            ) : null}
            {row.status === "failed" ? (
              <button type="button" disabled={acting === row.id} onClick={() => void onAct(row.id)}>
                {acting === row.id ? "正在提交" : "删除记录"}
              </button>
            ) : null}
          </div>
        ))}
      </div>
      <hr />
      <SourceFields key={formKey} resource="model" busy={busy} onSubmit={(body) => void onSubmit(body)} />
    </Shell>
  );
}
