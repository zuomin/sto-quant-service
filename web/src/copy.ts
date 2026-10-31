export const JOB_TYPES = [
  "onnx_qdq_ptq",
  "tensorrt_build",
  "tensorrt_ptq",
  "openvino_convert",
  "openvino_ptq",
] as const;

export type JobType = (typeof JOB_TYPES)[number];

export function isJobType(value: string): value is JobType {
  return (JOB_TYPES as readonly string[]).includes(value);
}

export const JOB_TYPE_LABEL: Record<JobType, string> = {
  onnx_qdq_ptq: "ONNX QDQ 量化",
  tensorrt_build: "TensorRT 构建",
  tensorrt_ptq: "TensorRT 校准",
  openvino_convert: "OpenVINO 转换",
  openvino_ptq: "OpenVINO 量化",
};

export function typeLabel(type: string): string {
  return isJobType(type) ? JOB_TYPE_LABEL[type] : type;
}

export const STATUS_LABEL: Record<string, string> = {
  queued: "排队",
  running: "进行中",
  succeeded: "完成",
  failed: "失败",
  cancelled: "已取消",
  downloading: "下载中",
  ready: "就绪",
};

export function statusLabel(status: string): string {
  return STATUS_LABEL[status] ?? status;
}

export const JOB_STATUS_FILTERS = [
  { value: "", label: "全部" },
  { value: "queued", label: "排队" },
  { value: "running", label: "进行中" },
  { value: "succeeded", label: "完成" },
  { value: "failed", label: "失败" },
  { value: "cancelled", label: "已取消" },
] as const;

export type CalibrationMode = "required" | "optional" | "cache-or-set";

export const CALIBRATION_MODE: Record<JobType, CalibrationMode> = {
  onnx_qdq_ptq: "required",
  tensorrt_build: "optional",
  tensorrt_ptq: "cache-or-set",
  openvino_convert: "optional",
  openvino_ptq: "required",
};

export type Preset = { id: string; label: string; options: Record<string, string> };

export const PRESETS: Record<JobType, readonly Preset[]> = {
  onnx_qdq_ptq: [
    { id: "tensorrt", label: "面向 TensorRT", options: { target: "tensorrt" } },
    { id: "openvino", label: "面向 OpenVINO", options: { target: "openvino" } },
    { id: "generic", label: "通用", options: { target: "generic" } },
  ],
  tensorrt_build: [
    { id: "fp16", label: "FP16", options: { precision: "fp16" } },
    { id: "fp32", label: "FP32", options: { precision: "fp32" } },
    { id: "int8", label: "INT8", options: { precision: "int8" } },
  ],
  tensorrt_ptq: [
    { id: "entropy2", label: "Entropy2", options: { calibration_algorithm: "entropy2" } },
    { id: "minmax", label: "MinMax", options: { calibration_algorithm: "minmax" } },
    { id: "entropy", label: "Entropy", options: { calibration_algorithm: "entropy" } },
  ],
  openvino_convert: [
    { id: "fp16", label: "FP16", options: { precision: "fp16" } },
    { id: "fp32", label: "FP32", options: { precision: "fp32" } },
  ],
  openvino_ptq: [
    { id: "performance", label: "性能", options: { preset: "performance" } },
    { id: "mixed", label: "混合", options: { preset: "mixed" } },
  ],
};

export function presetById(type: JobType, presetId: string): Preset {
  return PRESETS[type].find((item) => item.id === presetId) ?? PRESETS[type][0];
}

export const TRT_INT8_NOTE =
  "模型需要已经带有 Q/DQ，或者在高级选项里填写校准缓存任务。否则服务会拒绝这次构建。";

export type AdvancedInput = {
  calibrate_method: string;
  percentile: string;
  max_images: string;
  input_name: string;
  input_shape: string;
  exclude_output_producers: boolean;
  resize: string;
  color: string;
  workspace_mib: string;
  min_shape: string;
  opt_shape: string;
  max_shape: string;
  calibration_cache_job_id: string;
  fp16_fallback: boolean;
  benchmark: boolean;
  batch_size: string;
  reshape_batch: string;
  layout: string;
  mean_values: string;
  scale_values: string;
  device_check: boolean;
  subset_size: string;
  model_type: string;
  target_device: string;
  fast_bias_correction: boolean;
};

export function emptyAdvanced(): AdvancedInput {
  return {
    calibrate_method: "",
    percentile: "",
    max_images: "",
    input_name: "",
    input_shape: "",
    exclude_output_producers: false,
    resize: "",
    color: "",
    workspace_mib: "",
    min_shape: "",
    opt_shape: "",
    max_shape: "",
    calibration_cache_job_id: "",
    fp16_fallback: true,
    benchmark: true,
    batch_size: "",
    reshape_batch: "",
    layout: "",
    mean_values: "",
    scale_values: "",
    device_check: true,
    subset_size: "",
    model_type: "",
    target_device: "",
    fast_bias_correction: true,
  };
}

type Whenable = { when?: (advanced: AdvancedInput) => boolean };

export type FieldSpec = Whenable &
  (
    | {
        kind: "enum";
        key: "calibrate_method" | "model_type" | "target_device";
        label: string;
        defaultValue: string;
        options: readonly string[];
      }
    | {
        kind: "preprocess";
        key: "resize" | "color";
        label: string;
        defaultValue: string;
        options: readonly string[];
      }
    | { kind: "text"; key: "input_name" | "layout" | "calibration_cache_job_id"; label: string }
    | {
        kind: "number";
        key: "percentile" | "max_images" | "workspace_mib" | "batch_size" | "reshape_batch" | "subset_size";
        label: string;
        defaultNumber: number | null;
      }
    | {
        kind: "bool";
        key: "exclude_output_producers" | "fp16_fallback" | "benchmark" | "device_check" | "fast_bias_correction";
        label: string;
        defaultValue: boolean;
      }
    | { kind: "shape"; key: "input_shape" | "min_shape" | "opt_shape" | "max_shape"; label: string }
    | { kind: "numbers"; key: "mean_values" | "scale_values"; label: string }
  );

export const ADVANCED_FIELDS: Record<JobType, readonly FieldSpec[]> = {
  onnx_qdq_ptq: [
    { kind: "enum", key: "calibrate_method", label: "校准方法", defaultValue: "minmax", options: ["minmax", "entropy", "percentile"] },
    { kind: "number", key: "percentile", label: "百分位", defaultNumber: 99.999, when: (row) => row.calibrate_method === "percentile" },
    { kind: "number", key: "max_images", label: "最多使用图片数", defaultNumber: 200 },
    { kind: "text", key: "input_name", label: "输入名" },
    { kind: "shape", key: "input_shape", label: "输入形状" },
    { kind: "bool", key: "exclude_output_producers", label: "排除输出层", defaultValue: false },
    { kind: "preprocess", key: "resize", label: "缩放", defaultValue: "letterbox", options: ["letterbox", "stretch"] },
    { kind: "preprocess", key: "color", label: "颜色", defaultValue: "rgb", options: ["rgb", "bgr"] },
  ],
  tensorrt_build: [
    { kind: "number", key: "workspace_mib", label: "工作空间（MiB）", defaultNumber: 4096 },
    { kind: "shape", key: "min_shape", label: "最小形状" },
    { kind: "shape", key: "opt_shape", label: "最优形状" },
    { kind: "shape", key: "max_shape", label: "最大形状" },
    { kind: "text", key: "calibration_cache_job_id", label: "校准缓存任务" },
    { kind: "bool", key: "fp16_fallback", label: "允许 FP16 回退", defaultValue: true },
    { kind: "bool", key: "benchmark", label: "基准测试", defaultValue: true },
  ],
  tensorrt_ptq: [
    { kind: "number", key: "max_images", label: "最多使用图片数", defaultNumber: 500 },
    { kind: "number", key: "batch_size", label: "批大小", defaultNumber: null },
    { kind: "number", key: "workspace_mib", label: "工作空间（MiB）", defaultNumber: 4096 },
    { kind: "shape", key: "min_shape", label: "最小形状" },
    { kind: "shape", key: "opt_shape", label: "最优形状" },
    { kind: "shape", key: "max_shape", label: "最大形状" },
    { kind: "bool", key: "fp16_fallback", label: "允许 FP16 回退", defaultValue: true },
  ],
  openvino_convert: [
    { kind: "shape", key: "input_shape", label: "输入形状" },
    { kind: "text", key: "input_name", label: "输入名" },
    { kind: "number", key: "reshape_batch", label: "重设 batch", defaultNumber: null },
    { kind: "text", key: "layout", label: "布局" },
    { kind: "numbers", key: "mean_values", label: "均值" },
    { kind: "numbers", key: "scale_values", label: "缩放值" },
    { kind: "bool", key: "device_check", label: "设备检查", defaultValue: true },
  ],
  openvino_ptq: [
    { kind: "number", key: "subset_size", label: "校准子集大小", defaultNumber: 300 },
    { kind: "enum", key: "model_type", label: "模型类型", defaultValue: "none", options: ["none", "transformer"] },
    { kind: "enum", key: "target_device", label: "目标设备", defaultValue: "cpu", options: ["cpu", "gpu", "npu", "any"] },
    { kind: "bool", key: "fast_bias_correction", label: "快速 bias 校正", defaultValue: true },
    { kind: "shape", key: "input_shape", label: "输入形状" },
    { kind: "text", key: "input_name", label: "输入名" },
  ],
};
