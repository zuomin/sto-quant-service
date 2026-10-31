import { expect, it } from "vitest";
import { isSafeWizardReturn, registerHref, wizardReturnTarget } from "./wizardReturn";

const TYPES = [
  "onnx_qdq_ptq",
  "tensorrt_build",
  "tensorrt_ptq",
  "openvino_convert",
  "openvino_ptq",
] as const;

it("accepts only the five wizard paths", () => {
  for (const type of TYPES) {
    expect(isSafeWizardReturn(`/jobs/new/${type}`)).toBe(true);
  }
});

it("rejects open redirects and extra path or query", () => {
  const bad = [
    "",
    "/jobs/new/fake",
    "/jobs/new/onnx_qdq_ptq/",
    "/jobs/new/onnx_qdq_ptq?x=1",
    "/jobs/new/onnx_qdq_ptq/extra",
    "//jobs/new/onnx_qdq_ptq",
    "https://evil.example/jobs/new/onnx_qdq_ptq",
    "/jobs/new/ONNX_QDQ_PTQ",
    "/models",
  ];
  for (const path of bad) expect(isSafeWizardReturn(path)).toBe(false);
});

it("builds a return target only for a safe path", () => {
  expect(wizardReturnTarget("/jobs/new/onnx_qdq_ptq", {})).toBe("/jobs/new/onnx_qdq_ptq");
  expect(
    wizardReturnTarget("/jobs/new/onnx_qdq_ptq", { model: "abc", calibration: "def" }),
  ).toBe("/jobs/new/onnx_qdq_ptq?model=abc&calibration=def");
  expect(wizardReturnTarget("/jobs/new/onnx_qdq_ptq", { model: "", calibration: null })).toBe(
    "/jobs/new/onnx_qdq_ptq",
  );
  expect(wizardReturnTarget("https://evil.example", { model: "abc" })).toBeNull();
  expect(wizardReturnTarget("/jobs/new/onnx_qdq_ptq?x=1", { model: "abc" })).toBeNull();
});

it("puts return on the register link and only the already chosen other id", () => {
  expect(registerHref("models", "tensorrt_build", { calibration: "cal-1" })).toBe(
    "/models?return=%2Fjobs%2Fnew%2Ftensorrt_build&calibration=cal-1",
  );
  expect(registerHref("calibration-sets", "openvino_ptq", { model: "sha" })).toBe(
    "/calibration-sets?return=%2Fjobs%2Fnew%2Fopenvino_ptq&model=sha",
  );
  expect(registerHref("models", "onnx_qdq_ptq", {})).toBe(
    "/models?return=%2Fjobs%2Fnew%2Fonnx_qdq_ptq",
  );
});
