import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  apiDelete,
  apiGet,
  apiPostForm,
  apiPostJson,
  errorLines,
  type CalibrationRecord,
} from "../api";
import { statusLabel } from "../copy";
import type { SourceBody } from "../sourcePayload";
import { wizardReturnTarget } from "../wizardReturn";
import { Shell } from "./Shell";
import { SourceFields } from "./SourceFields";

export function CalibrationSets() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const returnPath = params.get("return") ?? "";
  const passthroughModel = params.get("model");
  const passthroughCal = params.get("calibration");
  const back = wizardReturnTarget(returnPath, { model: passthroughModel, calibration: passthroughCal });
  const [rows, setRows] = useState<CalibrationRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [acting, setActing] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;
    const run = async () => {
      try {
        const data = await apiGet<{ calibration_sets: CalibrationRecord[] }>(
          "/api/v1/calibration-sets",
          ac.signal,
        );
        if (stopped) return;
        setRows(data.calibration_sets);
        setError(null);
        if (data.calibration_sets.some((row) => row.status === "downloading")) {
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
    setError(null);
    try {
      const result =
        body.kind === "form"
          ? await apiPostForm<CalibrationRecord>("/api/v1/calibration-sets", body.body)
          : await apiPostJson<CalibrationRecord>("/api/v1/calibration-sets", body.body);
      const ready = result.status !== 202 && result.data.status === "ready" && result.data.calibration_id;
      if (ready) {
        const target = wizardReturnTarget(returnPath, {
          model: passthroughModel,
          calibration: result.data.calibration_id,
        });
        if (target) {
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
      await apiDelete(`/api/v1/calibration-sets/${encodeURIComponent(id)}`);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setActing(null);
    }
  }

  return (
    <Shell showNav>
      <h1>校准集</h1>
      {back ? (
        <p>
          <Link to={back}>返回向导</Link>
        </p>
      ) : null}
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {rows && rows.length === 0 ? <p>还没有校准集</p> : null}
      <div>
        {rows?.map((row) => (
          <div key={row.calibration_id} className="row">
            <span>{row.calibration_id.slice(0, 12)}</span>
            <span className="status">{statusLabel(row.status)}</span>
            <span>{row.images == null ? "无" : String(row.images)}</span>
            <span>{(row.status === "failed" || row.status === "downloading") && row.error ? row.error : ""}</span>
            {row.status === "downloading" ? (
              <button type="button" disabled={acting === row.calibration_id} onClick={() => void onAct(row.calibration_id)}>
                {acting === row.calibration_id ? "正在取消" : "取消下载"}
              </button>
            ) : null}
            {row.status === "failed" ? (
              <button type="button" disabled={acting === row.calibration_id} onClick={() => void onAct(row.calibration_id)}>
                {acting === row.calibration_id ? "正在提交" : "删除记录"}
              </button>
            ) : null}
          </div>
        ))}
      </div>
      <hr />
      <SourceFields key={formKey} resource="calibration" busy={busy} onSubmit={(body) => void onSubmit(body)} />
    </Shell>
  );
}
