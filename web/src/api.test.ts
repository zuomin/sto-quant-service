import { expect, it } from "vitest";
import { authorizationHeader, messageFromResponse } from "./api";

it("omits Authorization when the token is empty", () => {
  expect(authorizationHeader("")).toEqual({});
  expect(authorizationHeader("dev-token")).toEqual({ Authorization: "Bearer dev-token" });
});

it("keeps a string error and adds the 401 line under it", () => {
  expect(messageFromResponse(409, JSON.stringify({ error: "模型尚未就绪（status=downloading），请等待下载完成" }))).toEqual({
    detail: "模型尚未就绪（status=downloading），请等待下载完成",
    note: null,
  });
  expect(messageFromResponse(404, JSON.stringify({ error: "任务不存在" }))).toEqual({
    detail: "任务不存在",
    note: null,
  });
  expect(messageFromResponse(401, JSON.stringify({ error: "未授权" }))).toEqual({
    detail: "未授权",
    note: "未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。",
  });
});

it("uses the unreadable sentence when error is not a string", () => {
  for (const body of ["", "<html></html>", "[]", JSON.stringify({ error: 1 }), JSON.stringify({})]) {
    expect(messageFromResponse(500, body).detail).toBe("服务没有返回可读的错误");
  }
  expect(messageFromResponse(401, "nope").note).toBe(
    "未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。",
  );
  expect(messageFromResponse(400, "nope").note).toBeNull();
});
