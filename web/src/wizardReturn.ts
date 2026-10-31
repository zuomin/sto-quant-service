import { JOB_TYPES, type JobType } from "./copy";

export function isSafeWizardReturn(path: string): boolean {
  return JOB_TYPES.some((type) => path === `/jobs/new/${type}`);
}

export function wizardReturnTarget(
  returnPath: string,
  ids: { model?: string | null; calibration?: string | null },
): string | null {
  if (!isSafeWizardReturn(returnPath)) return null;
  const params = new URLSearchParams();
  if (ids.model) params.set("model", ids.model);
  if (ids.calibration) params.set("calibration", ids.calibration);
  const query = params.toString();
  return query ? `${returnPath}?${query}` : returnPath;
}

export function registerHref(
  resource: "models" | "calibration-sets",
  type: JobType,
  ids: { model?: string | null; calibration?: string | null },
): string {
  const params = new URLSearchParams();
  params.set("return", `/jobs/new/${type}`);
  if (resource === "models" && ids.calibration) params.set("calibration", ids.calibration);
  if (resource === "calibration-sets" && ids.model) params.set("model", ids.model);
  return `/${resource}?${params.toString()}`;
}
