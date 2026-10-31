export type ShapeParse =
  | { ok: true; value?: unknown }
  | { ok: false; error: "形状需要是 JSON 数组或对象" };

export function parseShapeJson(text: string): ShapeParse {
  const trimmed = text.trim();
  if (!trimmed) return { ok: true };
  if (!trimmed.startsWith("[") && !trimmed.startsWith("{")) {
    return { ok: false, error: "形状需要是 JSON 数组或对象" };
  }
  try {
    const value: unknown = JSON.parse(trimmed);
    if (Array.isArray(value) || (value !== null && typeof value === "object")) {
      return { ok: true, value };
    }
  } catch {
    /* 非法 JSON 与类型不对使用同一句文案 */
  }
  return { ok: false, error: "形状需要是 JSON 数组或对象" };
}

export type NumberListParse =
  | { ok: true; value?: number[] }
  | { ok: false; error: "均值和缩放需要 1 个或 3 个数字" };

export function parseNumberList(text: string): NumberListParse {
  const trimmed = text.trim();
  if (!trimmed) return { ok: true };
  const parts = trimmed
    .split(",")
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
  if (parts.length !== 1 && parts.length !== 3) {
    return { ok: false, error: "均值和缩放需要 1 个或 3 个数字" };
  }
  const nums = parts.map((part) => Number(part));
  if (nums.some((num) => !Number.isFinite(num))) {
    return { ok: false, error: "均值和缩放需要 1 个或 3 个数字" };
  }
  return { ok: true, value: nums };
}

export function shapeTrioError(min: string, opt: string, max: string): string | null {
  const filled = [min, opt, max].filter((item) => item.trim() !== "").length;
  if (filled === 0 || filled === 3) return null;
  return "动态形状需要同时填写最小、最优、最大";
}
