import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { apiGet, apiPostJson, errorLines, type CalibrationRecord, type ModelRecord } from "../api";
import {
  ADVANCED_FIELDS,
  CALIBRATION_MODE,
  JOB_TYPE_LABEL,
  PRESETS,
  TRT_INT8_NOTE,
  emptyAdvanced,
  isJobType,
  presetById,
  type AdvancedInput,
  type FieldSpec,
  type JobType,
} from "../copy";
import {
  buildJobBody,
  calibrationReady,
  validateAdvanced,
  type CalibrationChoice,
} from "../jobOptions";
import { registerHref } from "../wizardReturn";
import { Shell } from "./Shell";

const STEP_TITLE = ["模型", "校准", "预设", "确认"] as const;

function initialCalibration(type: JobType): CalibrationChoice {
  if (CALIBRATION_MODE[type] === "optional") return { kind: "skip" };
  return { kind: "set", calibrationId: "" };
}

function modelLabel(row: ModelRecord): string {
  return row.original_name || (row.model_id || row.id).slice(0, 12);
}

function AdvancedEditor({
  type,
  value,
  onChange,
}: {
  type: JobType;
  value: AdvancedInput;
  onChange: (next: AdvancedInput) => void;
}) {
  const fields = ADVANCED_FIELDS[type].filter((field) => !field.when || field.when(value));
  return (
    <details>
      <summary>高级选项</summary>
      {fields.map((field) => (
        <Field key={field.key} field={field} value={value} onChange={onChange} />
      ))}
    </details>
  );
}

function Field({
  field,
  value,
  onChange,
}: {
  field: FieldSpec;
  value: AdvancedInput;
  onChange: (next: AdvancedInput) => void;
}) {
  if (field.kind === "bool") {
    return (
      <label className="inline">
        <input
          type="checkbox"
          checked={value[field.key]}
          onChange={(event) => onChange({ ...value, [field.key]: event.target.checked } as AdvancedInput)}
        />
        {field.label}
      </label>
    );
  }
  if (field.kind === "enum" || field.kind === "preprocess") {
    return (
      <label className="field">
        {field.label}
        <select
          value={value[field.key]}
          onChange={(event) => onChange({ ...value, [field.key]: event.target.value } as AdvancedInput)}
        >
          <option value="">服务默认</option>
          {field.options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      </label>
    );
  }
  const textKey = field.key;
  return (
    <label className="field">
      {field.label}
      <input
        value={value[textKey] as string}
        onChange={(event) => onChange({ ...value, [textKey]: event.target.value } as AdvancedInput)}
      />
    </label>
  );
}

export function Wizard() {
  const { type: typeParam = "" } = useParams();
  const [search] = useSearchParams();
  const navigate = useNavigate();
  const location = useLocation();
  const notice =
    location.state && typeof location.state === "object" && "notice" in location.state
      ? String((location.state as { notice?: unknown }).notice ?? "")
      : "";
  if (!isJobType(typeParam)) {
    return (
      <Shell showNav>
        <p>未知任务类型</p>
        <p>
          <Link to="/">回到首页</Link>
        </p>
      </Shell>
    );
  }
  return <WizardForm type={typeParam} modelQuery={search.get("model")} calibrationQuery={search.get("calibration")} notice={notice} navigate={navigate} />;
}

function WizardForm({
  type,
  modelQuery,
  calibrationQuery,
  notice,
  navigate,
}: {
  type: JobType;
  modelQuery: string | null;
  calibrationQuery: string | null;
  notice: string;
  navigate: ReturnType<typeof useNavigate>;
}) {
  const [step, setStep] = useState(1);
  const [models, setModels] = useState<ModelRecord[] | null>(null);
  const [calibs, setCalibs] = useState<CalibrationRecord[] | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const [modelId, setModelId] = useState<string | null>(null);
  const [modelName, setModelName] = useState("");
  const [calibration, setCalibration] = useState<CalibrationChoice>(initialCalibration(type));
  const [presetId, setPresetId] = useState(PRESETS[type][0].id);
  const [advanced, setAdvanced] = useState<AdvancedInput>(emptyAdvanced);
  const [stepError, setStepError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<unknown>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    const ac = new AbortController();
    const ignore = (reason: unknown) => reason instanceof DOMException && reason.name === "AbortError";
    if (modelQuery) {
      apiGet<ModelRecord>(`/api/v1/models/${encodeURIComponent(modelQuery)}`, ac.signal)
        .then((row) => {
          if (row.status === "ready" && row.model_id) {
            setModelId(row.model_id);
            setModelName(modelLabel(row));
          }
        })
        .catch((reason: unknown) => {
          if (!ignore(reason)) setListError(null);
        });
    }
    if (calibrationQuery) {
      apiGet<CalibrationRecord>(`/api/v1/calibration-sets/${encodeURIComponent(calibrationQuery)}`, ac.signal)
        .then((row) => {
          if (row.status === "ready") setCalibration({ kind: "set", calibrationId: row.calibration_id });
        })
        .catch((reason: unknown) => {
          if (!ignore(reason)) setListError(null);
        });
    }
    return () => ac.abort();
  }, [modelQuery, calibrationQuery]);

  useEffect(() => {
    if (step !== 1) return;
    const ac = new AbortController();
    apiGet<{ models: ModelRecord[] }>("/api/v1/models", ac.signal)
      .then((data) => {
        setModels(data.models.filter((row) => row.status === "ready" && row.model_id));
        setListError(null);
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setListError(reason);
      });
    return () => ac.abort();
  }, [step]);

  useEffect(() => {
    if (step !== 2) return;
    const ac = new AbortController();
    apiGet<{ calibration_sets: CalibrationRecord[] }>("/api/v1/calibration-sets", ac.signal)
      .then((data) => {
        setCalibs(data.calibration_sets.filter((row) => row.status === "ready"));
        setListError(null);
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setListError(reason);
      });
    return () => ac.abort();
  }, [step]);

  const readyModels = models ?? [];
  const readyCalibs = calibs ?? [];
  const mode = CALIBRATION_MODE[type];
  const body = buildJobBody({
    type,
    modelId: modelId ?? "",
    calibration,
    presetId,
    advanced,
  });

  function goBack() {
    setStepError(null);
    if (step === 1) navigate("/");
    else setStep((value) => value - 1);
  }

  function goNext() {
    if (step === 3) {
      const problem = validateAdvanced(type, advanced);
      if (problem) {
        setStepError(problem);
        return;
      }
    }
    setStepError(null);
    setStep((value) => value + 1);
  }

  async function submit() {
    const problem = validateAdvanced(type, advanced);
    if (problem || !modelId || !calibrationReady(type, calibration)) {
      setStepError(problem);
      return;
    }
    setSubmitting(true);
    setSubmitError(null);
    try {
      const result = await apiPostJson<{ id: string }>("/api/v1/jobs", body);
      navigate(`/jobs/${result.data.id}`, { replace: true });
    } catch (reason: unknown) {
      setSubmitError(reason);
      setSubmitting(false);
    }
  }

  const canNext =
    (step === 1 && modelId !== null) ||
    (step === 2 && calibrationReady(type, calibration)) ||
    step === 3 ||
    (step === 4 && !submitting);

  return (
    <Shell showNav>
      <h1>{JOB_TYPE_LABEL[type]}</h1>
      <p>
        {step} / 4{"\u3000"}
        {STEP_TITLE[step - 1]}
      </p>
      {notice ? <p>{notice}</p> : null}
      {errorLines(listError).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {stepError ? <p>{stepError}</p> : null}
      {step === 4 ? errorLines(submitError).map((line) => <p key={line}>{line}</p>) : null}

      {step === 1 ? (
        listError ? null : readyModels.length === 0 && models ? (
          <p>
            <Link to={registerHref("models", type, { calibration: calibration.kind === "set" ? calibration.calibrationId : null })}>
              还没有就绪的模型
            </Link>
          </p>
        ) : (
          readyModels.map((row) => (
            <label className="inline" key={row.model_id}>
              <input
                type="radio"
                name="model"
                checked={modelId === row.model_id}
                onChange={() => {
                  setModelId(row.model_id ?? null);
                  setModelName(modelLabel(row));
                }}
              />
              {modelLabel(row)} <span className="note">{(row.model_id ?? "").slice(0, 12)}</span>
            </label>
          ))
        )
      ) : null}

      {step === 2 ? (
        <>
          {mode === "optional" ? (
            <div>
              <button type="button" className={calibration.kind === "skip" ? "text-button current" : "text-button"} onClick={() => setCalibration({ kind: "skip" })}>
                不使用校准集
              </button>
              <button type="button" className={calibration.kind === "set" ? "text-button current" : "text-button"} onClick={() => setCalibration({ kind: "set", calibrationId: "" })}>
                使用校准集
              </button>
            </div>
          ) : null}
          {mode === "cache-or-set" ? (
            <div>
              <button type="button" className={calibration.kind === "set" ? "text-button current" : "text-button"} onClick={() => setCalibration({ kind: "set", calibrationId: "" })}>
                使用校准集
              </button>
              <button type="button" className={calibration.kind === "cache" ? "text-button current" : "text-button"} onClick={() => setCalibration({ kind: "cache", jobId: "" })}>
                复用校准缓存
              </button>
            </div>
          ) : null}
          {calibration.kind === "cache" ? (
            <label className="field">
              已有任务 id
              <input value={calibration.jobId} onChange={(event) => setCalibration({ kind: "cache", jobId: event.target.value })} />
            </label>
          ) : null}
          {calibration.kind === "set" ? (
            listError ? null : readyCalibs.length === 0 && calibs ? (
              <p>
                <Link to={registerHref("calibration-sets", type, { model: modelId })}>还没有就绪的校准集</Link>
              </p>
            ) : (
              readyCalibs.map((row) => (
                <label className="inline" key={row.calibration_id}>
                  <input
                    type="radio"
                    name="calibration"
                    checked={calibration.kind === "set" && calibration.calibrationId === row.calibration_id}
                    onChange={() => setCalibration({ kind: "set", calibrationId: row.calibration_id })}
                  />
                  {row.calibration_id.slice(0, 12)}
                </label>
              ))
            )
          ) : null}
        </>
      ) : null}

      {step === 3 ? (
        <>
          {PRESETS[type].map((preset) => (
            <label className="inline" key={preset.id}>
              <input type="radio" name="preset" checked={presetId === preset.id} onChange={() => setPresetId(preset.id)} />
              {preset.label}
            </label>
          ))}
          {type === "tensorrt_build" && presetId === "int8" ? <p>{TRT_INT8_NOTE}</p> : null}
          <AdvancedEditor type={type} value={advanced} onChange={setAdvanced} />
        </>
      ) : null}

      {step === 4 ? (
        <dl>
          <dt>任务</dt>
          <dd>
            {JOB_TYPE_LABEL[type]}
            <br />
            <span className="secondary">{type}</span>
          </dd>
          <dt>模型</dt>
          <dd>
            {modelName} {modelId}
          </dd>
          <dt>校准</dt>
          <dd>
            {calibration.kind === "skip" ? "不使用" : calibration.kind === "cache" ? calibration.jobId.trim() : calibration.calibrationId}
          </dd>
          <dt>预设</dt>
          <dd>{presetById(type, presetId).label}</dd>
          <dt>options</dt>
          <dd>
            <pre className="log">{JSON.stringify(body.options, null, 2)}</pre>
            <p>其余使用服务默认</p>
          </dd>
        </dl>
      ) : null}

      <div className="actions">
        <button type="button" onClick={goBack}>
          上一步
        </button>
        {step < 4 ? (
          <button type="button" disabled={!canNext} onClick={goNext}>
            下一步
          </button>
        ) : (
          <button type="button" disabled={!canNext} onClick={() => void submit()}>
            {submitting ? "正在提交" : "提交"}
          </button>
        )}
      </div>
    </Shell>
  );
}
