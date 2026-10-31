import {
  ADVANCED_FIELDS,
  CALIBRATION_MODE,
  type AdvancedInput,
  type FieldSpec,
  type JobType,
  presetById,
} from "./copy";
import { parseNumberList, parseShapeJson, shapeTrioError } from "./shapes";

export type { AdvancedInput };
export { emptyAdvanced } from "./copy";

export type CalibrationChoice =
  | { kind: "set"; calibrationId: string }
  | { kind: "skip" }
  | { kind: "cache"; jobId: string };

function shown(field: FieldSpec, advanced: AdvancedInput): boolean {
  return !field.when || field.when(advanced);
}

export function calibrationReady(type: JobType, calibration: CalibrationChoice): boolean {
  const mode = CALIBRATION_MODE[type];
  if (calibration.kind === "skip") return mode === "optional";
  if (calibration.kind === "cache") return mode === "cache-or-set" && calibration.jobId.trim() !== "";
  return calibration.calibrationId.trim() !== "";
}

export function validateAdvanced(type: JobType, advanced: AdvancedInput): string | null {
  const fields = ADVANCED_FIELDS[type].filter((field) => shown(field, advanced));
  for (const field of fields) {
    if (field.kind !== "shape") continue;
    const parsed = parseShapeJson(advanced[field.key]);
    if (!parsed.ok) return parsed.error;
  }
  if (type === "tensorrt_build" || type === "tensorrt_ptq") {
    const trio = shapeTrioError(advanced.min_shape, advanced.opt_shape, advanced.max_shape);
    if (trio) return trio;
  }
  for (const field of fields) {
    if (field.kind !== "numbers") continue;
    const parsed = parseNumberList(advanced[field.key]);
    if (!parsed.ok) return parsed.error;
  }
  for (const field of fields) {
    if (field.kind !== "number") continue;
    const raw = advanced[field.key].trim();
    if (raw !== "" && !Number.isFinite(Number(raw))) return `${field.label}需要是数字`;
  }
  return null;
}

export function buildJobOptions(
  type: JobType,
  presetId: string,
  advanced: AdvancedInput,
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...presetById(type, presetId).options };
  const preprocess: Record<string, string> = {};
  for (const field of ADVANCED_FIELDS[type]) {
    if (!shown(field, advanced)) continue;
    if (field.kind === "enum" || field.kind === "preprocess") {
      const raw = advanced[field.key].trim();
      if (raw === "" || raw === field.defaultValue) continue;
      if (field.kind === "preprocess") preprocess[field.key] = raw;
      else out[field.key] = raw;
    } else if (field.kind === "text") {
      const raw = advanced[field.key].trim();
      if (raw) out[field.key] = raw;
    } else if (field.kind === "number") {
      const raw = advanced[field.key].trim();
      if (!raw) continue;
      const num = Number(raw);
      if (!Number.isFinite(num)) continue;
      if (field.defaultNumber !== null && num === field.defaultNumber) continue;
      out[field.key] = num;
    } else if (field.kind === "bool") {
      if (advanced[field.key] !== field.defaultValue) out[field.key] = advanced[field.key];
    } else if (field.kind === "shape") {
      const parsed = parseShapeJson(advanced[field.key]);
      if (parsed.ok && parsed.value !== undefined) out[field.key] = parsed.value;
    } else if (field.kind === "numbers") {
      const parsed = parseNumberList(advanced[field.key]);
      if (parsed.ok && parsed.value !== undefined) out[field.key] = parsed.value;
    }
  }
  if (Object.keys(preprocess).length > 0) out.preprocess = preprocess;
  if (type === "tensorrt_ptq") {
    const cache = advanced.calibration_cache_job_id.trim();
    if (cache) out.calibration_cache_job_id = cache;
  }
  return out;
}

export function buildJobBody(input: {
  type: JobType;
  modelId: string;
  calibration: CalibrationChoice;
  presetId: string;
  advanced: AdvancedInput;
}): { type: JobType; model_id: string; calibration_id?: string; options: Record<string, unknown> } {
  const advanced: AdvancedInput = { ...input.advanced };
  if (input.calibration.kind === "cache") {
    advanced.calibration_cache_job_id = input.calibration.jobId.trim();
  } else if (input.type === "tensorrt_ptq") {
    advanced.calibration_cache_job_id = "";
  }
  const body: {
    type: JobType;
    model_id: string;
    calibration_id?: string;
    options: Record<string, unknown>;
  } = {
    type: input.type,
    model_id: input.modelId,
    options: buildJobOptions(input.type, input.presetId, advanced),
  };
  if (input.calibration.kind === "set") body.calibration_id = input.calibration.calibrationId;
  return body;
}
