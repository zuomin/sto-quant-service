import { expect, it } from "vitest";
import {
  buildJobBody,
  buildJobOptions,
  calibrationReady,
  emptyAdvanced,
  validateAdvanced,
} from "./jobOptions";

const FORBIDDEN = [
  "activation_type",
  "weight_type",
  "symmetric_activation",
  "symmetric_weight",
  "per_channel",
  "quantize_bias",
  "op_types_to_quantize",
  "nodes_to_exclude",
  "exclude_regex",
  "shuffle_seed",
  "skip_preprocess_optimization",
  "parity_images",
  "layer_report",
  "int8_mode",
  "builder_optimization_level",
  "precision_constraints",
  "sparsity",
  "export_layer_info",
  "verbose",
  "extra_trtexec_args",
  "timing_cache",
  "ignored_scope",
  "compress_weights_fp16",
  "benchmark_runs",
  "max_total_bytes",
  "server_path",
  "legacy",
];

it("always sends the preset and omits untouched advanced fields", () => {
  expect(buildJobOptions("onnx_qdq_ptq", "tensorrt", emptyAdvanced())).toEqual({
    target: "tensorrt",
  });
  expect(buildJobOptions("tensorrt_build", "fp16", emptyAdvanced())).toEqual({ precision: "fp16" });
  expect(buildJobOptions("tensorrt_build", "int8", emptyAdvanced())).toEqual({ precision: "int8" });
  expect(buildJobOptions("tensorrt_ptq", "entropy2", emptyAdvanced())).toEqual({
    calibration_algorithm: "entropy2",
  });
  expect(buildJobOptions("openvino_convert", "fp32", emptyAdvanced())).toEqual({ precision: "fp32" });
  expect(buildJobOptions("openvino_ptq", "performance", emptyAdvanced())).toEqual({
    preset: "performance",
  });
});

it("omits values that equal the server default and drops a hidden percentile", () => {
  const base = emptyAdvanced();
  expect(
    buildJobOptions("onnx_qdq_ptq", "openvino", {
      ...base,
      calibrate_method: "entropy",
      percentile: "99",
      max_images: "200",
      exclude_output_producers: true,
      resize: "stretch",
    }),
  ).toEqual({
    target: "openvino",
    calibrate_method: "entropy",
    exclude_output_producers: true,
    preprocess: { resize: "stretch" },
  });
  expect(
    buildJobOptions("onnx_qdq_ptq", "tensorrt", {
      ...base,
      calibrate_method: "percentile",
      percentile: "99.999",
    }),
  ).toEqual({ target: "tensorrt", calibrate_method: "percentile" });
  expect(
    buildJobOptions("onnx_qdq_ptq", "tensorrt", {
      ...base,
      calibrate_method: "percentile",
      percentile: "99.9",
    }),
  ).toEqual({ target: "tensorrt", calibrate_method: "percentile", percentile: 99.9 });
  expect(
    buildJobOptions("onnx_qdq_ptq", "tensorrt", { ...base, percentile: "99.9" }),
  ).toEqual({ target: "tensorrt" });
});

it("folds only changed preprocess keys and never sends closed-out fields", () => {
  const options = buildJobOptions("onnx_qdq_ptq", "generic", {
    ...emptyAdvanced(),
    calibrate_method: "minmax",
    resize: "stretch",
    color: "bgr",
    input_shape: "[1,3,8,8]",
    input_name: "images",
  });
  expect(options).toEqual({
    target: "generic",
    input_name: "images",
    input_shape: [1, 3, 8, 8],
    preprocess: { resize: "stretch", color: "bgr" },
  });
  expect(Object.keys(options.preprocess as object).sort()).toEqual(["color", "resize"]);
  for (const key of FORBIDDEN) expect(options).not.toHaveProperty(key);
});

it("omits tensorrt and openvino defaults and keeps an explicit difference", () => {
  expect(
    buildJobOptions("tensorrt_build", "fp16", {
      ...emptyAdvanced(),
      workspace_mib: "4096",
      fp16_fallback: true,
      benchmark: false,
      calibration_cache_job_id: "job-1",
    }),
  ).toEqual({ precision: "fp16", benchmark: false, calibration_cache_job_id: "job-1" });
  expect(buildJobOptions("tensorrt_build", "int8", emptyAdvanced())).not.toHaveProperty("int8_mode");
  expect(
    buildJobOptions("openvino_ptq", "mixed", {
      ...emptyAdvanced(),
      model_type: "transformer",
      target_device: "gpu",
      fast_bias_correction: false,
      subset_size: "300",
    }),
  ).toEqual({
    preset: "mixed",
    model_type: "transformer",
    target_device: "gpu",
    fast_bias_correction: false,
  });
  expect(
    buildJobOptions("openvino_ptq", "performance", { ...emptyAdvanced(), model_type: "none", target_device: "cpu" }),
  ).toEqual({ preset: "performance" });
  expect(
    buildJobOptions("openvino_convert", "fp16", {
      ...emptyAdvanced(),
      mean_values: "1, 2, 3",
      scale_values: "255",
      device_check: true,
      reshape_batch: "2",
    }),
  ).toEqual({
    precision: "fp16",
    mean_values: [1, 2, 3],
    scale_values: [255],
    reshape_batch: 2,
  });
});

it("validates shapes, the trio, number lists, and non-numeric text", () => {
  expect(validateAdvanced("onnx_qdq_ptq", emptyAdvanced())).toBeNull();
  expect(validateAdvanced("onnx_qdq_ptq", { ...emptyAdvanced(), input_shape: "1,3,8,8" })).toBe(
    "形状需要是 JSON 数组或对象",
  );
  expect(
    validateAdvanced("tensorrt_build", { ...emptyAdvanced(), min_shape: "[1]", opt_shape: "", max_shape: "" }),
  ).toBe("动态形状需要同时填写最小、最优、最大");
  expect(
    validateAdvanced("tensorrt_ptq", {
      ...emptyAdvanced(),
      min_shape: "[1]",
      opt_shape: "[1]",
      max_shape: "[1]",
    }),
  ).toBeNull();
  expect(validateAdvanced("openvino_convert", { ...emptyAdvanced(), mean_values: "1,2" })).toBe(
    "均值和缩放需要 1 个或 3 个数字",
  );
  expect(validateAdvanced("onnx_qdq_ptq", { ...emptyAdvanced(), max_images: "abc" })).toBe(
    "最多使用图片数需要是数字",
  );
  expect(
    validateAdvanced("onnx_qdq_ptq", { ...emptyAdvanced(), calibrate_method: "entropy", percentile: "nope" }),
  ).toBeNull();
});

it("gates the calibration step and builds the job body", () => {
  expect(calibrationReady("openvino_convert", { kind: "skip" })).toBe(true);
  expect(calibrationReady("onnx_qdq_ptq", { kind: "skip" })).toBe(false);
  expect(calibrationReady("onnx_qdq_ptq", { kind: "set", calibrationId: "" })).toBe(false);
  expect(calibrationReady("onnx_qdq_ptq", { kind: "set", calibrationId: "cal" })).toBe(true);
  expect(calibrationReady("openvino_convert", { kind: "set", calibrationId: "" })).toBe(false);
  expect(calibrationReady("tensorrt_ptq", { kind: "cache", jobId: "  " })).toBe(false);
  expect(calibrationReady("tensorrt_ptq", { kind: "cache", jobId: "job-9" })).toBe(true);
  expect(calibrationReady("tensorrt_build", { kind: "cache", jobId: "job-9" })).toBe(false);

  const skipped = buildJobBody({
    type: "tensorrt_build",
    modelId: "sha",
    calibration: { kind: "skip" },
    presetId: "fp16",
    advanced: emptyAdvanced(),
  });
  expect(skipped).toEqual({ type: "tensorrt_build", model_id: "sha", options: { precision: "fp16" } });
  expect(skipped).not.toHaveProperty("calibration_id");

  const cached = buildJobBody({
    type: "tensorrt_ptq",
    modelId: "sha",
    calibration: { kind: "cache", jobId: " job-9 " },
    presetId: "entropy2",
    advanced: { ...emptyAdvanced(), calibration_cache_job_id: "stale" },
  });
  expect(cached).toEqual({
    type: "tensorrt_ptq",
    model_id: "sha",
    options: { calibration_algorithm: "entropy2", calibration_cache_job_id: "job-9" },
  });
  expect(cached).not.toHaveProperty("calibration_id");

  const ptqSet = buildJobBody({
    type: "tensorrt_ptq",
    modelId: "sha",
    calibration: { kind: "set", calibrationId: "cal" },
    presetId: "minmax",
    advanced: { ...emptyAdvanced(), calibration_cache_job_id: "stale" },
  });
  expect(ptqSet).toEqual({
    type: "tensorrt_ptq",
    model_id: "sha",
    calibration_id: "cal",
    options: { calibration_algorithm: "minmax" },
  });
});
