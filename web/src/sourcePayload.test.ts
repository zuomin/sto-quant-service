import { expect, it } from "vitest";
import { buildSourceBody, emptySourceDraft } from "./sourcePayload";

it("builds a model upload and rejects the wrong suffix", () => {
  const file = new File([new Uint8Array([1])], "m.onnx");
  const built = buildSourceBody("model", { ...emptySourceDraft(), file });
  expect(built.ok).toBe(true);
  if (built.ok && built.body.kind === "form") expect(built.body.body.get("file")).toBe(file);
  const zip = buildSourceBody("model", { ...emptySourceDraft(), file: new File([new Uint8Array([1])], "c.zip") });
  expect(zip).toEqual({ ok: false, error: "请选择 .onnx 文件" });
  expect(buildSourceBody("model", emptySourceDraft())).toEqual({ ok: false, error: "请选择文件" });
});

it("builds a calibration zip upload", () => {
  const file = new File([new Uint8Array([1])], "c.ZIP");
  const built = buildSourceBody("calibration", { ...emptySourceDraft(), file });
  expect(built.ok).toBe(true);
});

it("requires an absolute local path and sends only type and path", () => {
  expect(buildSourceBody("model", { ...emptySourceDraft(), mode: "local", path: "rel.onnx" })).toEqual({
    ok: false,
    error: "path 必须是服务器上的绝对路径",
  });
  expect(buildSourceBody("model", { ...emptySourceDraft(), mode: "local", path: " /models/a.onnx " })).toEqual({
    ok: true,
    body: { kind: "json", body: { source: { type: "local", path: "/models/a.onnx" } } },
  });
});

it("omits empty OSS fields and never sends credentials or max_total_bytes", () => {
  const model = buildSourceBody("model", {
    ...emptySourceDraft(),
    mode: "oss",
    objectKey: "models/a.onnx",
    bucket: "",
    endpoint: "",
    region: " ",
    maxObjects: "3",
  });
  expect(model).toEqual({
    ok: true,
    body: { kind: "json", body: { source: { type: "oss", object: "models/a.onnx" } } },
  });
  const calib = buildSourceBody("calibration", {
    ...emptySourceDraft(),
    mode: "oss",
    objectKey: "calib/coco/",
    bucket: "my-bucket",
    endpoint: "oss-cn-shanghai.aliyuncs.com",
    maxObjects: "500",
  });
  expect(calib).toEqual({
    ok: true,
    body: {
      kind: "json",
      body: {
        source: {
          type: "oss",
          object: "calib/coco/",
          bucket: "my-bucket",
          endpoint: "oss-cn-shanghai.aliyuncs.com",
          max_objects: 500,
        },
      },
    },
  });
  if (calib.ok && calib.body.kind === "json") {
    expect(calib.body.body.source).not.toHaveProperty("max_total_bytes");
    expect(Object.keys(calib.body.body.source).sort()).toEqual([
      "bucket",
      "endpoint",
      "max_objects",
      "object",
      "type",
    ]);
  }
  expect(
    buildSourceBody("calibration", { ...emptySourceDraft(), mode: "oss", objectKey: "/secret.zip" }).ok,
  ).toBe(false);
  expect(buildSourceBody("model", { ...emptySourceDraft(), mode: "oss", objectKey: "prefix/" })).toEqual({
    ok: false,
    error: "模型的 object 不能以 / 结尾",
  });
  expect(buildSourceBody("calibration", { ...emptySourceDraft(), mode: "oss", objectKey: "images.png" })).toEqual({
    ok: false,
    error: "校准集的 object 必须是 .zip 对象，或以 / 结尾的前缀",
  });
  expect(buildSourceBody("calibration", { ...emptySourceDraft(), mode: "oss", objectKey: "a/", maxObjects: "x" })).toEqual({
    ok: false,
    error: "max_objects 需要是整数",
  });
});

it("requires an https url and sends only type and url", () => {
  expect(buildSourceBody("model", { ...emptySourceDraft(), mode: "url", url: "http://example.com/a.onnx" })).toEqual({
    ok: false,
    error: "url 必须是 https 链接",
  });
  expect(buildSourceBody("model", { ...emptySourceDraft(), mode: "url", url: " https://example.com/a.onnx " })).toEqual({
    ok: true,
    body: { kind: "json", body: { source: { type: "url", url: "https://example.com/a.onnx" } } },
  });
});
