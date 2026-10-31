import { expect, it } from "vitest";
import { parseNumberList, parseShapeJson, shapeTrioError } from "./shapes";

it("parses a blank shape as omitted", () => {
  expect(parseShapeJson("")).toEqual({ ok: true });
  expect(parseShapeJson("   ")).toEqual({ ok: true });
});

it("parses a JSON array or object", () => {
  expect(parseShapeJson("[1, 3, 8, 8]")).toEqual({ ok: true, value: [1, 3, 8, 8] });
  expect(parseShapeJson('{"images":[1,3,8,8]}')).toEqual({
    ok: true,
    value: { images: [1, 3, 8, 8] },
  });
});

it("rejects a shape that is not a JSON array or object", () => {
  for (const text of ["1,3,8,8", "{", "null", '"abc"', "[] "]) {
    if (text === "[] ") {
      expect(parseShapeJson(text)).toEqual({ ok: true, value: [] });
      continue;
    }
    expect(parseShapeJson(text)).toEqual({ ok: false, error: "形状需要是 JSON 数组或对象" });
  }
});

it("parses one or three comma-separated numbers", () => {
  expect(parseNumberList("")).toEqual({ ok: true });
  expect(parseNumberList("0.5")).toEqual({ ok: true, value: [0.5] });
  expect(parseNumberList("1, 2, 3")).toEqual({ ok: true, value: [1, 2, 3] });
  expect(parseNumberList("1,2")).toEqual({ ok: false, error: "均值和缩放需要 1 个或 3 个数字" });
  expect(parseNumberList("a")).toEqual({ ok: false, error: "均值和缩放需要 1 个或 3 个数字" });
  expect(parseNumberList("1,2,3,4")).toEqual({
    ok: false,
    error: "均值和缩放需要 1 个或 3 个数字",
  });
});

it("requires all three dynamic shapes or none", () => {
  expect(shapeTrioError("", "", "")).toBeNull();
  expect(shapeTrioError("[1]", "[1]", "[1]")).toBeNull();
  expect(shapeTrioError("[1]", "", "")).toBe("动态形状需要同时填写最小、最优、最大");
  expect(shapeTrioError("[1]", "[1]", "  ")).toBe("动态形状需要同时填写最小、最优、最大");
});
