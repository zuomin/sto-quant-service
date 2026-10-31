# 原研哉风格统一工具入口 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在仓库内用一个同源的原研哉风格单页，让人从 `/` 走完五种任务的向导、查看任务并下载产物，并由现有 FastAPI 托管 `web/dist`。

**Architecture:** 浏览器只用 `fetch` 调用同源 `/api/v1`。中文名、预设和「与服务端默认相同则省略」由 `web/src` 里的纯函数决定；每个页面自己请求，不共享可变缓存。生产由 `create_app` 在目录里存在 `index.html` 时托管静态文件，非保留 GET 回退到同一份 `index.html`。开发时 Vite 把 `/api` 和 `/healthz` 代理到 `http://127.0.0.1:8000`，不配置 CORS。

**Tech Stack:** Vite + React + TypeScript (React≥18, Vite≥5, TS≥5), react-router-dom, fetch, single styles.css; FastAPI static hosting of web/dist

## Global Constraints

- Follow design doc verbatim for routes, copy, presets, visuals, token VITE_QS_API_TOKEN, no UI kits
- Chinese UI copy; API strings/ids/JSON/logs stay as-is
- web/dist not committed; Dockerfile COPY web/dist fails build if missing
- No CORS; same-origin only
- No backend business-logic changes beyond static hosting + test
- 版本钉死为 2026-10-31 的稳定版，且满足下限：react 19.3.1、react-dom 19.3.1、vite 8.3.5、typescript 7.0.2、react-router-dom 7.18.5、@vitejs/plugin-react 6.1.2、vitest 5.0.5、@types/react 19.3.0、@types/react-dom 19.3.0。Node 22，包管理 npm，提交 `web/package-lock.json`。
- 路由只有 `/`、`/jobs/new/:type`、`/jobs`、`/jobs/:id`、`/models`、`/calibration-sets`、`/capabilities`。`:type` 只接受 `onnx_qdq_ptq`、`tensorrt_build`、`tensorrt_ptq`、`openvino_convert`、`openvino_ptq`。`fake` 与 `fake_gpu` 不出现在首页。
- 令牌变量名是 `VITE_QS_API_TOKEN`。非空才发送 `Authorization: Bearer <值>`。空或不存在则不发送该头。不把令牌写入日志、界面、下载 URL 或错误文案，也不新增运行时下发接口。
- HTTP 401 在 `error` 原文之下再加一行：「未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。」
- 静态目录顺序：`create_app(..., static_dir=...)` 传入的路径，否则非空环境变量 `QS_STATIC_DIR`，否则进程当前工作目录下的 `web/dist`。只用目录里存在 `index.html` 时才托管。不用 `Path(__file__)`。
- 保留路径绝不返回 `index.html`：`/api/`、`/docs`、`/redoc`、`/openapi.json`、`/healthz`。`/assets` 按文件返回。
- 颜色只使用 `#f7f6f4`、`#111111`、`#6e6e6e`、`#e4e2de`。列宽最大 40rem，上边距 4rem，左右 1.25rem。字重只用 400 和 500。不加载网络字体。`<html lang="zh-CN">`。
- 预设字段始终出现在 `options` 里。高级项与服务端默认相同则不出现。不发送 `null`，不发送空字符串。设计里写明「不放进 v1 表单」的字段永远不由界面发送。
- 不用 Ant Design、MUI、Tailwind、axios、CSS-in-JS、组件库、全局状态库、WebSocket、SSE、深色主题、图表、国际化框架、移动端专用布局、登录或 RBAC。
- 界面不删除已结束任务、已就绪模型、已就绪校准集。不提供 `oss://`、裸 URL 字符串或 `server_path` 简写输入。不提供 `max_total_bytes` 和任何 OSS 凭证输入。
- 开发服务器端口 5173。只代理 `/api` 与 `/healthz` 到 `http://127.0.0.1:8000`。
- 依据设计：`docs/superpowers/specs/2026-10-31-kenya-hara-ui-design.md`。后端现况：`create_app` 在 `app/main.py`，测试夹具在 `tests/conftest.py` 的 `make_settings`，命令是 `.venv/bin/pytest` 与 `.venv/bin/ruff check .`。

---

## File map

设计建议的页面文件按原职责创建，不再拆成更细的页面。为了让纯函数能先红后绿，另外增加下面几个 `web/src/*.ts`。它们不发请求。

**Create**

- `web/package.json` — 依赖钉死、脚本 `dev` / `build` / `test`
- `web/package-lock.json` — `npm install` 生成后提交
- `web/vite.config.ts` — 端口 5173、代理、vitest
- `web/tsconfig.json` — `strict`，`jsx: react-jsx`，`noEmit`
- `web/index.html` — `lang="zh-CN"`，挂载 `#root`
- `web/.env.example` — 空的 `VITE_QS_API_TOKEN=` 和两行注释
- `web/src/vite-env.d.ts` — `ImportMetaEnv`
- `web/src/main.tsx` — `createRoot` + `BrowserRouter`
- `web/src/App.tsx` — 路由表
- `web/src/styles.css` — 全部样式
- `web/src/copy.ts` — 五个类型的中文名、状态词、预设、高级字段表、INT8 说明
- `web/src/shapes.ts` — `parseShapeJson`、`parseNumberList`、`shapeTrioError`
- `web/src/shapes.test.ts`
- `web/src/wizardReturn.ts` — `isSafeWizardReturn`、`wizardReturnTarget`、`registerHref`
- `web/src/wizardReturn.test.ts`
- `web/src/jobOptions.ts` — `emptyAdvanced`、`buildJobOptions`、`validateAdvanced`、`buildJobBody`、`calibrationReady`
- `web/src/jobOptions.test.ts`
- `web/src/api.ts` — Bearer、错误解析、GET/POST JSON、multipart、DELETE、产物 blob
- `web/src/api.test.ts`
- `web/src/sourcePayload.ts` — `buildSourceBody`
- `web/src/sourcePayload.test.ts`
- `web/src/pages/Shell.tsx` — 每页相同的页眉；首页页脚四个文字链
- `web/src/pages/Home.tsx`
- `web/src/pages/Jobs.tsx`
- `web/src/pages/JobDetail.tsx`
- `web/src/pages/SourceFields.tsx`
- `web/src/pages/Models.tsx`
- `web/src/pages/CalibrationSets.tsx`
- `web/src/pages/Wizard.tsx`
- `web/src/pages/Capabilities.tsx`
- `tests/test_static_hosting.py`

**Modify**

- `.gitignore` — `node_modules/`、`web/.env*.local`、`web/dist/`
- `app/main.py:1-12` — 增加 `os`、`Path`、`StaticFiles`
- `app/main.py:85-87` — `create_app` 增加 `static_dir`
- `app/main.py:435-436` — `include_router` 之后调用 `mount_static`
- `Dockerfile:24-26` — 在 `COPY scripts` 之后增加 `COPY web/dist ./web/dist`
- `README.md:302` — 配置表增加 `QS_STATIC_DIR`
- `README.md:321` 之后 — 简短「界面」小节（两个终端 + 构建后再 docker build）

**不改**

- `app/cli.py`：`create_app(settings)` 不传 `static_dir`，因此走 `QS_STATIC_DIR` 或 cwd 下的 `web/dist`。容器工作目录已是 `/opt/sto-quant-service`。
- `.dockerignore`：当前没有排除 `web/dist`。不要把 `dist` 或 `web` 加进去，否则镜像里的 `COPY web/dist` 会拿不到已构建的文件。
- 量化、转换、存储、鉴权、任务状态机、CORS。

---

### Task 1: 脚手架 web/

**Files:**

- Create: `web/package.json`
- Create: `web/package-lock.json`（命令生成）
- Create: `web/vite.config.ts`
- Create: `web/tsconfig.json`
- Create: `web/index.html`
- Create: `web/.env.example`
- Create: `web/src/vite-env.d.ts`
- Create: `web/src/main.tsx`
- Create: `web/src/App.tsx`
- Create: `web/src/styles.css`（本任务只放会被 Task 2 整文件替换的最小规则）
- Modify: `.gitignore`

**Interfaces:**

- Consumes: 无
- Produces:
  - `npm --prefix web run dev` 监听 5173，并把 `/api`、`/healthz` 代理到 `http://127.0.0.1:8000`
  - `npm --prefix web run build` 输出 gitignore 的 `web/dist`
  - `npm --prefix web test` 运行 `web/src/**/*.test.ts`，没有测试文件时退出码 0
  - `export function App(): JSX.Element`（Task 5 会整文件替换）

- [ ] **Step 1: 写配置与入口**

`web/package.json`

```json
{
  "name": "sto-quant-web",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "engines": {
    "node": ">=22"
  },
  "scripts": {
    "dev": "vite",
    "build": "tsc --noEmit && vite build",
    "test": "vitest run"
  },
  "dependencies": {
    "react": "19.3.1",
    "react-dom": "19.3.1",
    "react-router-dom": "7.18.5"
  },
  "devDependencies": {
    "@types/react": "19.3.0",
    "@types/react-dom": "19.3.0",
    "@vitejs/plugin-react": "6.1.2",
    "typescript": "7.0.2",
    "vite": "8.3.5",
    "vitest": "5.0.5"
  }
}
```

`web/vite.config.ts`

```ts
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000" },
      "/healthz": { target: "http://127.0.0.1:8000" },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
    passWithNoTests: true,
  },
});
```

`web/tsconfig.json`

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "useDefineForClassFields": true,
    "lib": ["ES2022", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "isolatedModules": true,
    "moduleDetection": "force",
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true,
    "verbatimModuleSyntax": true
  },
  "include": ["src"]
}
```

`web/index.html`

```html
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>sto-quant-service</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

`web/.env.example` 正好两行注释加一个空赋值：

```text
# 复制为本目录的 .env.local。该文件已 gitignore。dev 与 build 都会读取它。
# 令牌会写进构建产物。不要提交真实令牌。本地免鉴权时留空，并在 API 侧设置 QS_ALLOW_NO_AUTH=1。
VITE_QS_API_TOKEN=
```

`web/src/vite-env.d.ts`

```ts
/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_QS_API_TOKEN?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
```

`web/src/main.tsx`

```tsx
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { App } from "./App";
import "./styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("missing #root");

createRoot(root).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
```

`web/src/App.tsx`

```tsx
export function App() {
  return <p>sto-quant-service</p>;
}
```

`web/src/styles.css`

```css
body {
  margin: 0;
  background: #f7f6f4;
  color: #111111;
}
```

在仓库根 `.gitignore` 末尾追加（保留已有的 `dist/`）：

```text
node_modules/
web/node_modules/
web/.env*.local
web/dist/
```

- [ ] **Step 2: 安装并确认构建**

Run: `npm --prefix web install`

Expected: 退出码 0，生成 `web/package-lock.json` 和 `web/node_modules/`。

Run: `npm --prefix web test`

Expected: PASS，输出含 `No test files found` 一类说明，退出码 0。

Run: `npm --prefix web run build`

Expected: PASS。存在 `web/dist/index.html`。`git status --short` 不出现 `web/dist` 或 `web/node_modules`。

- [ ] **Step 3: Commit**

```bash
git add web/package.json web/package-lock.json web/vite.config.ts web/tsconfig.json web/index.html web/.env.example web/src/vite-env.d.ts web/src/main.tsx web/src/App.tsx web/src/styles.css .gitignore
git commit -m "build: 添加 web 脚手架与 Vite 代理"
```

---

### Task 2: 文案、样式与纯函数

**Files:**

- Create: `web/src/copy.ts`
- Create: `web/src/shapes.ts`
- Create: `web/src/shapes.test.ts`
- Create: `web/src/wizardReturn.ts`
- Create: `web/src/wizardReturn.test.ts`
- Create: `web/src/jobOptions.ts`
- Create: `web/src/jobOptions.test.ts`
- Modify: `web/src/styles.css`（整文件替换）

**Interfaces:**

- Consumes: Task 1 的 vitest
- Produces（后续任务按这些签名 import，不要改名）:
  - `export const JOB_TYPES`
  - `export type JobType`
  - `export function isJobType(value: string): value is JobType`
  - `export const JOB_TYPE_LABEL: Record<JobType, string>`
  - `export function typeLabel(type: string): string`
  - `export const STATUS_LABEL: Record<string, string>`
  - `export function statusLabel(status: string): string`
  - `export const JOB_STATUS_FILTERS: readonly { value: string; label: string }[]`
  - `export type CalibrationMode = "required" | "optional" | "cache-or-set"`
  - `export const CALIBRATION_MODE: Record<JobType, CalibrationMode>`
  - `export type Preset = { id: string; label: string; options: Record<string, string> }`
  - `export const PRESETS: Record<JobType, readonly Preset[]>`
  - `export function presetById(type: JobType, presetId: string): Preset`
  - `export const TRT_INT8_NOTE: string`
  - `export type AdvancedInput` 与 `export function emptyAdvanced(): AdvancedInput`
  - `export type FieldSpec` 与 `export const ADVANCED_FIELDS: Record<JobType, readonly FieldSpec[]>`
  - `export function isSafeWizardReturn(path: string): boolean`
  - `export function wizardReturnTarget(returnPath: string, ids: { model?: string | null; calibration?: string | null }): string | null`
  - `export function registerHref(resource: "models" | "calibration-sets", type: JobType, ids: { model?: string | null; calibration?: string | null }): string`
  - `export function parseShapeJson(text: string): ShapeParse`
  - `export function parseNumberList(text: string): NumberListParse`
  - `export function shapeTrioError(min: string, opt: string, max: string): string | null`
  - `export type CalibrationChoice = { kind: "set"; calibrationId: string } | { kind: "skip" } | { kind: "cache"; jobId: string }`
  - `export function calibrationReady(type: JobType, calibration: CalibrationChoice): boolean`
  - `export function buildJobOptions(type: JobType, presetId: string, advanced: AdvancedInput): Record<string, unknown>`
  - `export function validateAdvanced(type: JobType, advanced: AdvancedInput): string | null`
  - `export function buildJobBody(input: { type: JobType; modelId: string; calibration: CalibrationChoice; presetId: string; advanced: AdvancedInput }): { type: JobType; model_id: string; calibration_id?: string; options: Record<string, unknown> }`

- [ ] **Step 1: 写会失败的测试**

`web/src/shapes.test.ts`

```ts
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
```

`web/src/wizardReturn.test.ts`

```ts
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
```

`web/src/jobOptions.test.ts`

```ts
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
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm --prefix web test`

Expected: FAIL。输出含 `Cannot find module` 或 `Failed to resolve import`（`./shapes`、`./wizardReturn` 或 `./jobOptions`）。

- [ ] **Step 3: 写最小实现**

`web/src/shapes.ts`

```ts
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
```

`web/src/copy.ts`

```ts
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
```

`tensorrt_ptq` 的 `calibration_cache_job_id` 不在 `ADVANCED_FIELDS` 里。它只来自向导第二步，由 `buildJobBody` 写入 `advanced` 后再交给 `buildJobOptions`。

`web/src/wizardReturn.ts`

```ts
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
```

`web/src/jobOptions.ts`

```ts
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
```

把 `web/src/styles.css` 整文件替换为：

```css
:root {
  color: #111111;
  background: #f7f6f4;
  font-family: "PingFang SC", "Noto Sans SC", "Source Han Sans SC", "Microsoft YaHei", sans-serif;
  font-size: 1rem;
  font-weight: 400;
  line-height: 1.75;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: #f7f6f4;
  color: #111111;
}

.column {
  max-width: 40rem;
  margin: 4rem auto;
  padding: 0 1.25rem;
}

h1, h2 {
  font-size: 1.25rem;
  font-weight: 500;
  line-height: 1.4;
  margin: 0 0 1rem;
}

p { margin: 0 0 0.75rem; }

a { color: #111111; }

button,
input:not([type="checkbox"]):not([type="radio"]):not([type="file"]),
select,
textarea {
  font: inherit;
  color: inherit;
  background: transparent;
  border: 1px solid #111111;
  border-radius: 0;
  box-shadow: none;
  padding: 0.35rem 0.6rem;
}

input[type="file"] {
  border: 0;
  padding: 0;
  background: transparent;
}

button:hover,
a:hover { text-decoration: underline; }

button { font-weight: 500; }

button:hover {
  background: transparent;
  color: inherit;
}

button:disabled,
button:disabled:hover { text-decoration: none; }

:focus-visible {
  outline: 1px solid #111111;
  outline-offset: 2px;
}

.note, .status { color: #6e6e6e; font-size: 0.875rem; }
.secondary { color: #6e6e6e; font-size: 1rem; }

header { margin-bottom: 1.5rem; }
header .brand { font-weight: 500; }
nav, footer { display: flex; gap: 1rem; margin-top: 0.75rem; }
nav a, footer a { font-weight: 400; }
nav a.current { font-weight: 500; }

.entries { list-style: none; padding: 0; margin: 0; }
.entry {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.75rem 0;
  border-bottom: 1px solid #e4e2de;
  color: #111111;
  text-decoration: none;
}
.row {
  display: grid;
  grid-template-columns: 1.4fr 1fr 0.6fr 0.8fr auto;
  gap: 0.75rem;
  align-items: baseline;
  padding: 0.6rem 0;
  border-bottom: 1px solid #e4e2de;
  color: #111111;
  text-decoration: none;
}
.actions {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  margin-top: 1.5rem;
}
.field, .inline { display: block; margin: 0.75rem 0; }
.inline { display: flex; gap: 0.5rem; align-items: baseline; }
.text-button {
  border: 0;
  background: transparent;
  padding: 0;
  margin-right: 1rem;
  font-weight: 400;
}
.text-button.current { font-weight: 500; }
select, .field input { width: 100%; }
.filters { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
hr { border: 0; border-top: 1px solid #e4e2de; margin: 1.25rem 0; }
pre.log {
  max-height: 24rem;
  overflow: auto;
  white-space: pre-wrap;
  border: 1px solid #e4e2de;
  padding: 0.75rem;
  margin: 0 0 0.75rem;
  font: inherit;
}
dl { margin: 0; }
dt { color: #6e6e6e; font-size: 0.875rem; }
dd { margin: 0 0 0.75rem; }
summary { font-weight: 400; }
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm --prefix web test`

Expected: PASS。三个测试文件全部通过。

Run: `npm --prefix web run build`

Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add web/src/copy.ts web/src/shapes.ts web/src/shapes.test.ts web/src/wizardReturn.ts web/src/wizardReturn.test.ts web/src/jobOptions.ts web/src/jobOptions.test.ts web/src/styles.css
git commit -m "feat: 添加界面文案、样式与向导纯函数"
```

---

### Task 3: api.ts

**Files:**

- Create: `web/src/api.ts`
- Create: `web/src/api.test.ts`

**Interfaces:**

- Consumes: 无（不 import 页面）
- Produces:
  - `export function authorizationHeader(token: string): Record<string, string>`
  - `export function messageFromResponse(status: number, bodyText: string): { detail: string; note: string | null }`
  - `export class ApiError extends Error`，字段 `status: number`、`detail: string`、`note: string | null`
  - `export function errorLines(error: unknown): string[]` — `AbortError` 返回 `[]`
  - `export type ApiResult<T> = { status: number; data: T }`
  - `export function apiGet<T>(path: string, signal?: AbortSignal): Promise<T>`
  - `export function apiPostJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<ApiResult<T>>`
  - `export function apiPostForm<T>(path: string, form: FormData, signal?: AbortSignal): Promise<ApiResult<T>>`
  - `export function apiDelete<T>(path: string, signal?: AbortSignal): Promise<ApiResult<T>>`
  - `export function downloadArtifact(jobId: string, name: string, signal?: AbortSignal): Promise<void>`
  - `export type ModelRecord`、`CalibrationRecord`、`JobRecord`、`ArtifactRecord`、`CapabilitiesRecord`

- [ ] **Step 1: 写会失败的测试**

`web/src/api.test.ts`

```ts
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
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm --prefix web test -- src/api.test.ts`

Expected: FAIL。找不到 `./api`。

- [ ] **Step 3: 写 api.ts**

`web/src/api.ts`

```ts
export type ModelRecord = {
  id: string;
  model_id?: string;
  status: string;
  original_name?: string | null;
  size?: number | null;
  error?: string | null;
  duplicate?: boolean;
};

export type CalibrationRecord = {
  id: string;
  calibration_id: string;
  status: string;
  images?: number | null;
  bytes?: number | null;
  error?: string | null;
};

export type JobRecord = {
  id: string;
  type: string;
  model_id: string;
  calibration_id?: string | null;
  options: Record<string, unknown>;
  status: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
  error_reason?: string | null;
};

export type ArtifactRecord = { name: string; size: number; sha256: string };

export type CapabilitiesRecord = {
  job_types: string[];
  environment: {
    onnxruntime: Record<string, unknown> | null;
    tensorrt: Record<string, unknown> | null;
    openvino: Record<string, unknown> | null;
    gpu: Array<Record<string, string>> | null;
  };
  backends: Record<string, { job_types: string[]; requires_gpu: boolean }>;
  limits: {
    max_upload_mb?: number | null;
    max_concurrent_jobs?: number | null;
    max_gpu_jobs?: number | null;
    job_timeout_seconds?: number | null;
  };
};

export function authorizationHeader(token: string): Record<string, string> {
  if (!token) return {};
  return { Authorization: `Bearer ${token}` };
}

function currentToken(): string {
  const value = import.meta.env.VITE_QS_API_TOKEN;
  return typeof value === "string" ? value : "";
}

export function messageFromResponse(
  status: number,
  bodyText: string,
): { detail: string; note: string | null } {
  let detail = "服务没有返回可读的错误";
  try {
    const parsed: unknown = JSON.parse(bodyText);
    if (parsed !== null && typeof parsed === "object" && "error" in parsed) {
      const error = (parsed as { error: unknown }).error;
      if (typeof error === "string") detail = error;
    }
  } catch {
    /* 非 JSON */
  }
  const note =
    status === 401
      ? "未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。"
      : null;
  return { detail, note };
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly note: string | null;

  constructor(status: number, detail: string, note: string | null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.note = note;
  }
}

export function errorLines(error: unknown): string[] {
  if (error instanceof DOMException && error.name === "AbortError") return [];
  if (error instanceof ApiError) return error.note ? [error.detail, error.note] : [error.detail];
  return [];
}

export type ApiResult<T> = { status: number; data: T };

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

async function apiFetch(path: string, init: RequestInit, signal?: AbortSignal): Promise<Response> {
  const headers = new Headers(authorizationHeader(currentToken()));
  if (init.headers) new Headers(init.headers).forEach((value, key) => headers.set(key, value));
  try {
    const response = await fetch(path, { ...init, headers, signal });
    if (!response.ok) {
      const parsed = messageFromResponse(response.status, await response.text());
      throw new ApiError(response.status, parsed.detail, parsed.note);
    }
    return response;
  } catch (error) {
    if (error instanceof ApiError || isAbort(error)) throw error;
    throw new ApiError(0, "无法连接服务", null);
  }
}

async function readBody<T>(response: Response): Promise<T> {
  if (response.status === 204) return undefined as T;
  const type = response.headers.get("content-type") ?? "";
  if (type.includes("text/plain")) return (await response.text()) as T;
  return (await response.json()) as T;
}

export async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await apiFetch(path, { method: "GET" }, signal);
  return readBody<T>(response);
}

export async function apiPostJson<T>(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<ApiResult<T>> {
  const response = await apiFetch(
    path,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
    signal,
  );
  return { status: response.status, data: await readBody<T>(response) };
}

export async function apiPostForm<T>(
  path: string,
  form: FormData,
  signal?: AbortSignal,
): Promise<ApiResult<T>> {
  const response = await apiFetch(path, { method: "POST", body: form }, signal);
  return { status: response.status, data: await readBody<T>(response) };
}

export async function apiDelete<T>(path: string, signal?: AbortSignal): Promise<ApiResult<T>> {
  const response = await apiFetch(path, { method: "DELETE" }, signal);
  return { status: response.status, data: await readBody<T>(response) };
}

export async function downloadArtifact(jobId: string, name: string, signal?: AbortSignal): Promise<void> {
  const response = await apiFetch(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(name)}`,
    { method: "GET" },
    signal,
  );
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
```

`apiPostForm` 不设置 `Content-Type`，让浏览器自己带 multipart boundary。下载 URL 里没有令牌。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm --prefix web test`

Expected: PASS。此前的纯函数测试仍然通过。

Run: `npm --prefix web run build`

Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add web/src/api.ts web/src/api.test.ts
git commit -m "feat: 添加带令牌的 fetch 包装"
```

---

### Task 4: FastAPI 静态托管

**Files:**

- Modify: `app/main.py:1-12`
- Modify: `app/main.py:85-87`
- Modify: `app/main.py:435-436`
- Test: `tests/test_static_hosting.py`

**Interfaces:**

- Consumes: 现有 `create_app(settings, registry)` 的两位调用方（`app/cli.py`、`tests/conftest.py`）必须继续能不传第三参
- Produces:
  - `create_app(settings=None, registry=None, static_dir=None)`
  - 有 `index.html` 时：`GET /` 与 `GET /jobs/abc` 返回该文件、状态 200；`GET /assets/<file>` 返回文件
  - 没有 `index.html` 时：不挂载，`GET /` 仍是 `{"error":"资源不存在"}`
  - `GET /api/v1/capabilities`、`GET /healthz`、`GET /docs`、`GET /redoc`、`GET /openapi.json` 不是这份 `index.html`

- [ ] **Step 1: 写会失败的测试**

`tests/test_static_hosting.py`

```python
from starlette.testclient import TestClient

from app.backends.registry import BackendRegistry
from app.main import create_app
from tests.conftest import AUTH


HTML = "<!doctype html><html lang=\"zh-CN\"><body>spa-marker</body></html>"


def test_spa_fallback_and_reserved_paths(tmp_path, make_settings):
    (tmp_path / "index.html").write_text(HTML, encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "app.js").write_text("console.log(1)", encoding="utf-8")
    settings = make_settings()
    with TestClient(
        create_app(settings, BackendRegistry(), static_dir=tmp_path),
        headers=AUTH,
        raise_server_exceptions=False,
    ) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.text == HTML
        assert root.headers["content-type"].startswith("text/html")
        deep = client.get("/jobs/abc")
        assert deep.status_code == 200 and deep.text == HTML
        script = client.get("/assets/app.js")
        assert script.status_code == 200 and script.text == "console.log(1)"
        missing = client.get("/assets/nope.js")
        assert missing.status_code == 404 and "spa-marker" not in missing.text
        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        assert caps.headers["content-type"].startswith("application/json")
        assert "job_types" in caps.json()
        assert "spa-marker" not in caps.text
        unknown_api = client.get("/api/v1/does-not-exist")
        assert unknown_api.status_code == 404
        assert unknown_api.headers["content-type"].startswith("application/json")
        assert "spa-marker" not in unknown_api.text
        assert client.get("/healthz").json() == {"status": "ok"}
        docs = client.get("/docs")
        assert docs.status_code == 200 and "spa-marker" not in docs.text
        redoc = client.get("/redoc")
        assert redoc.status_code == 200 and "spa-marker" not in redoc.text
        spec = client.get("/openapi.json")
        assert spec.status_code == 200
        assert spec.headers["content-type"].startswith("application/json")
        assert "openapi" in spec.json()
        anon = TestClient(client.app)
        denied = anon.get("/api/v1/capabilities")
        assert denied.status_code == 401 and denied.json()["error"] == "未授权"
        assert "spa-marker" not in denied.text
        posted = client.post("/jobs/abc")
        assert posted.status_code == 405
        assert "spa-marker" not in posted.text


def test_missing_index_does_not_mount(tmp_path, make_settings):
    empty = tmp_path / "empty"
    empty.mkdir()
    settings = make_settings()
    with TestClient(create_app(settings, BackendRegistry(), static_dir=empty)) as client:
        response = client.get("/")
        assert response.status_code == 404
        assert response.json() == {"error": "资源不存在"}
        assert client.get("/healthz").json() == {"status": "ok"}


def test_static_dir_kwarg_wins_over_env(tmp_path, make_settings, monkeypatch):
    env_dir = tmp_path / "env"
    kw_dir = tmp_path / "kw"
    env_dir.mkdir()
    kw_dir.mkdir()
    (env_dir / "index.html").write_text("from-env", encoding="utf-8")
    (kw_dir / "index.html").write_text("from-kw", encoding="utf-8")
    monkeypatch.setenv("QS_STATIC_DIR", str(env_dir))
    settings = make_settings()
    with TestClient(create_app(settings, BackendRegistry(), static_dir=kw_dir)) as client:
        assert client.get("/jobs/abc").text == "from-kw"


def test_qs_static_dir_and_cwd_default(tmp_path, make_settings, monkeypatch):
    monkeypatch.delenv("QS_STATIC_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = make_settings()
    with TestClient(create_app(settings, BackendRegistry())) as client:
        assert client.get("/").status_code == 404
        assert client.get("/").json() == {"error": "资源不存在"}
    dist = tmp_path / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("cwd-spa", encoding="utf-8")
    with TestClient(create_app(settings, BackendRegistry())) as client:
        assert client.get("/models").text == "cwd-spa"
    other = tmp_path / "other"
    other.mkdir()
    (other / "index.html").write_text("from-env", encoding="utf-8")
    monkeypatch.setenv("QS_STATIC_DIR", str(other))
    with TestClient(create_app(settings, BackendRegistry())) as client:
        assert client.get("/").text == "from-env"
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `.venv/bin/pytest tests/test_static_hosting.py::test_spa_fallback_and_reserved_paths -v`

Expected: FAIL。`TypeError: create_app() got an unexpected keyword argument 'static_dir'`。

- [ ] **Step 3: 只增加静态托管**

在 `app/main.py` 顶部补 import（保持 ruff isort：标准库、空行、第三方）：

```python
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
```

在 `UPLOAD_PATHS` 之后增加：

```python
_RESERVED_EXACT = frozenset({"/docs", "/redoc", "/openapi.json", "/healthz"})


def resolve_static_dir(static_dir: str | Path | None) -> Path | None:
    """传入路径优先，其次 QS_STATIC_DIR，否则 cwd/web/dist。没有 index.html 则不托管。"""
    if static_dir is not None:
        root = Path(static_dir)
    else:
        env = os.environ.get("QS_STATIC_DIR", "").strip()
        root = Path(env) if env else Path.cwd() / "web" / "dist"
    if not (root / "index.html").is_file():
        return None
    return root


def _is_reserved_path(path: str) -> bool:
    if path in _RESERVED_EXACT:
        return True
    if path == "/api" or path.startswith("/api/"):
        return True
    if path.startswith("/docs/") or path.startswith("/redoc/"):
        return True
    return False


def mount_static(app: FastAPI, static_dir: str | Path | None) -> None:
    root = resolve_static_dir(static_dir)
    if root is None:
        return
    assets = root / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")
    index = root / "index.html"

    def spa_file(path: str) -> FileResponse:
        if _is_reserved_path(path):
            raise StarletteHTTPException(status_code=404)
        return FileResponse(index, media_type="text/html")

    @app.get("/", include_in_schema=False)
    def spa_root() -> FileResponse:
        return spa_file("/")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> FileResponse:
        return spa_file("/" + full_path)
```

把签名改成：

```python
def create_app(
    settings: Settings | None = None,
    registry: BackendRegistry | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
```

在函数末尾，`app.include_router(api)` 之后、`return app` 之前加一行：

```python
    app.include_router(api)
    mount_static(app, static_dir)
    return app
```

不要改任何 `/api/v1` 路由、鉴权、上传限制或异常处理器的文案。`mount_static` 必须在这些路由之后注册，这样先注册的 `/healthz`、`/docs` 和 API 优先匹配。

- [ ] **Step 4: 跑测试，确认通过**

Run: `.venv/bin/pytest tests/test_static_hosting.py -v`

Expected: PASS。四个测试都通过。

Run: `.venv/bin/pytest -q`

Expected: PASS。原有测试不因第三参默认 `None` 而失败。

Run: `.venv/bin/ruff check app/main.py tests/test_static_hosting.py`

Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add app/main.py tests/test_static_hosting.py
git commit -m "feat: 由 create_app 托管前端静态文件"
```

---

### Task 5: 路由与首页

**Files:**

- Create: `web/src/pages/Shell.tsx`
- Create: `web/src/pages/Home.tsx`
- Modify: `web/src/App.tsx`（整文件替换）

**Interfaces:**

- Consumes: `JOB_TYPES`、`JOB_TYPE_LABEL`、`apiGet`、`errorLines`、`CapabilitiesRecord`
- Produces:
  - `export const NAV`
  - `export function Shell({ showNav, children }: { showNav: boolean; children: ReactNode })`
  - `export function NavLinks()`
  - 本任务的 `App` 只注册 `/`（`Home`）和 `*`（「页面不存在」+「回到首页」）。`/jobs`、`/jobs/new/:type`、`/jobs/:id`、`/models`、`/calibration-sets`、`/capabilities` 由 Task 6 到 Task 11 各自往 `App.tsx` 加一条路由。不要 import 还没创建的页面。

- [ ] **Step 1: 写 Shell、Home、App**

`web/src/pages/Shell.tsx`

```tsx
import type { ReactNode } from "react";
import { Link, NavLink } from "react-router-dom";

export const NAV = [
  { to: "/jobs", label: "任务" },
  { to: "/models", label: "模型" },
  { to: "/calibration-sets", label: "校准集" },
  { to: "/capabilities", label: "环境" },
] as const;

export function NavLinks() {
  return (
    <nav>
      {NAV.map((item) => (
        <NavLink key={item.to} to={item.to} className={({ isActive }) => (isActive ? "current" : undefined)}>
          {item.label}
        </NavLink>
      ))}
    </nav>
  );
}

export function Shell({ showNav, children }: { showNav: boolean; children: ReactNode }) {
  return (
    <div className="column">
      <header>
        <Link to="/" className="brand">
          sto-quant-service
        </Link>
        {showNav ? <NavLinks /> : null}
      </header>
      {children}
    </div>
  );
}
```

`web/src/pages/Home.tsx`

```tsx
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiGet, errorLines, type CapabilitiesRecord } from "../api";
import { JOB_TYPE_LABEL, JOB_TYPES } from "../copy";
import { NavLinks, Shell } from "./Shell";

export function Home() {
  const [registered, setRegistered] = useState<Set<string> | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    apiGet<CapabilitiesRecord>("/api/v1/capabilities", ac.signal)
      .then((data) => setRegistered(new Set(data.job_types)))
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason);
      });
    return () => ac.abort();
  }, []);

  const failed = error != null;
  return (
    <Shell showNav={false}>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <ul className="entries">
        {JOB_TYPES.map((type) => {
          const known = registered?.has(type) === true;
          if (failed || known) {
            return (
              <li key={type}>
                <Link className="entry" to={`/jobs/new/${type}`}>
                  {JOB_TYPE_LABEL[type]}
                </Link>
              </li>
            );
          }
          return (
            <li key={type} className="entry">
              <span>{JOB_TYPE_LABEL[type]}</span>
              {registered ? <span className="note">当前环境未注册</span> : null}
            </li>
          );
        })}
      </ul>
      <footer>
        <NavLinks />
      </footer>
    </Shell>
  );
}
```

能力请求还没返回时，五个中文名不是链接，也不写「当前环境未注册」。请求失败时页顶是 `errorLines`，五个类型都可进入向导。`fake` 不在 `JOB_TYPES` 里。

`web/src/App.tsx`

```tsx
import { Link, Route, Routes } from "react-router-dom";
import { Home } from "./pages/Home";
import { Shell } from "./pages/Shell";

function Missing() {
  return (
    <Shell showNav>
      <p>页面不存在</p>
      <p>
        <Link to="/">回到首页</Link>
      </p>
    </Shell>
  );
}

export function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="*" element={<Missing />} />
    </Routes>
  );
}
```

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。

- [ ] **Step 3: 手工核对首页文案**

API 未启动时执行 `npm --prefix web run dev`，打开 `http://127.0.0.1:5173/`。

Expected:

- 页眉只有 `sto-quant-service`，没有「任务 / 模型 / 校准集 / 环境」。
- 页顶有「无法连接服务」。
- 五个链接文字依次是「ONNX QDQ 量化」「TensorRT 构建」「TensorRT 校准」「OpenVINO 转换」「OpenVINO 量化」。页面上看不到 `fake`。
- 页脚有这四个链接。
- 背景是 `#f7f6f4`，条目之间是 1px 分割线，没有卡片阴影。

然后停掉 dev server。不要把 `web/dist` 提交进去。

- [ ] **Step 4: Commit**

```bash
git add web/src/App.tsx web/src/pages/Shell.tsx web/src/pages/Home.tsx
git commit -m "feat: 添加首页与页眉"
```

---

### Task 6: 任务列表

**Files:**

- Create: `web/src/pages/Jobs.tsx`
- Modify: `web/src/App.tsx`

**Interfaces:**

- Consumes: `apiGet`、`errorLines`、`JobRecord`、`JOB_STATUS_FILTERS`、`typeLabel`、`statusLabel`、`JOB_TYPES`、`JOB_TYPE_LABEL`、`Shell`
- Produces: `export function Jobs()`。`GET /api/v1/jobs?limit=50`，可选 `status` 与 `type`。有 `queued` 或 `running` 时，该次请求结束后再等 3 秒，用当时的筛选再请求。离开页面 abort。

- [ ] **Step 1: 写页面并接上路由**

`web/src/pages/Jobs.tsx`

```tsx
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiGet, errorLines, type JobRecord } from "../api";
import { JOB_STATUS_FILTERS, JOB_TYPE_LABEL, JOB_TYPES, statusLabel, typeLabel } from "../copy";
import { Shell } from "./Shell";

function isActive(status: string): boolean {
  return status === "queued" || status === "running";
}

export function Jobs() {
  const [status, setStatus] = useState("");
  const [type, setType] = useState("");
  const [jobs, setJobs] = useState<JobRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;

    const run = async () => {
      const params = new URLSearchParams({ limit: "50" });
      if (status) params.set("status", status);
      if (type) params.set("type", type);
      try {
        const data = await apiGet<{ jobs: JobRecord[] }>(`/api/v1/jobs?${params.toString()}`, ac.signal);
        if (stopped) return;
        setJobs(data.jobs);
        setError(null);
        if (data.jobs.some((job) => isActive(job.status))) {
          timer = window.setTimeout(() => void run(), 3000);
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };

    void run();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [status, type]);

  return (
    <Shell showNav>
      <h1>任务</h1>
      <p className="note">最近 50 条</p>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <div className="filters">
        <label className="field">
          状态
          <select value={status} onChange={(event) => setStatus(event.target.value)}>
            {JOB_STATUS_FILTERS.map((item) => (
              <option key={item.value || "all"} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          类型
          <select value={type} onChange={(event) => setType(event.target.value)}>
            <option value="">全部</option>
            {JOB_TYPES.map((item) => (
              <option key={item} value={item}>
                {JOB_TYPE_LABEL[item]}
              </option>
            ))}
          </select>
        </label>
      </div>
      {jobs && jobs.length === 0 ? <p>还没有任务</p> : null}
      <div>
        {jobs?.map((job) => (
          <Link key={job.id} className="row" to={`/jobs/${job.id}`}>
            <span>{job.created_at}</span>
            <span>{typeLabel(job.type)}</span>
            <span className="status">{statusLabel(job.status)}</span>
            <span>{job.model_id.slice(0, 12)}</span>
          </Link>
        ))}
      </div>
    </Shell>
  );
}
```

筛选只留在 `useState`，不要 `setSearchParams`。列表上没有删除按钮。

把 `web/src/App.tsx` 换成：

```tsx
import { Link, Route, Routes } from "react-router-dom";
import { Home } from "./pages/Home";
import { Jobs } from "./pages/Jobs";
import { Shell } from "./pages/Shell";

function Missing() {
  return (
    <Shell showNav>
      <p>页面不存在</p>
      <p>
        <Link to="/">回到首页</Link>
      </p>
    </Shell>
  );
}

export function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/jobs" element={<Jobs />} />
      <Route path="*" element={<Missing />} />
    </Routes>
  );
}
```

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。

- [ ] **Step 3: 手工核对**

`npm --prefix web run dev`，打开 `http://127.0.0.1:5173/jobs`（API 仍未启动）。

Expected: 页眉有四个导航，当前「任务」字重比其余更重。页顶「无法连接服务」。有两个 `<select>`，第一项都是「全部」。地址栏仍是 `/jobs`，没有 `?status=`。页面上没有「删除」。

停掉 dev server。

- [ ] **Step 4: Commit**

```bash
git add web/src/pages/Jobs.tsx web/src/App.tsx
git commit -m "feat: 添加任务列表"
```

---

### Task 7: 任务详情

**Files:**

- Create: `web/src/pages/JobDetail.tsx`
- Modify: `web/src/App.tsx` — 增加 `import { JobDetail } from "./pages/JobDetail"` 和 `<Route path="/jobs/:id" element={<JobDetail />} />`，放在 `/jobs` 之后。

**Interfaces:**

- Consumes: `apiGet`、`apiPostJson`、`downloadArtifact`、`errorLines`、`JobRecord`、`ArtifactRecord`、`statusLabel`、`typeLabel`、`Shell`
- Produces: `export function JobDetail()`。`queued`/`running` 时详情与 `logs?tail=200` 都结束后再等 2 秒。进入终态（含第一次打开已经结束）再各请求一次日志和产物，然后停止。取消没有 `window.confirm`。

- [ ] **Step 1: 写详情页**

`web/src/pages/JobDetail.tsx`

```tsx
import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import {
  apiGet,
  apiPostJson,
  downloadArtifact,
  errorLines,
  type ArtifactRecord,
  type JobRecord,
} from "../api";
import { statusLabel, typeLabel } from "../copy";
import { Shell } from "./Shell";

function ended(status: string): boolean {
  return status === "succeeded" || status === "failed" || status === "cancelled";
}

export function JobDetail() {
  const { id = "" } = useParams();
  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [logs, setLogs] = useState("");
  const [logError, setLogError] = useState<unknown>(null);
  const [artifacts, setArtifacts] = useState<ArtifactRecord[]>([]);
  const [artifactError, setArtifactError] = useState<unknown>(null);
  const [downloadError, setDownloadError] = useState<unknown>(null);
  const [cancelLocked, setCancelLocked] = useState(false);
  const [cancelError, setCancelError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;

    const loadLogs = async () => {
      try {
        const text = await apiGet<string>(`/api/v1/jobs/${encodeURIComponent(id)}/logs?tail=200`, ac.signal);
        if (!stopped) {
          setLogs(text);
          setLogError(null);
        }
      } catch (reason: unknown) {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        if (!stopped) setLogError(reason);
      }
    };

    const loadArtifacts = async () => {
      try {
        const data = await apiGet<{ artifacts: ArtifactRecord[] }>(
          `/api/v1/jobs/${encodeURIComponent(id)}/artifacts`,
          ac.signal,
        );
        if (!stopped) {
          setArtifacts(data.artifacts);
          setArtifactError(null);
        }
      } catch (reason: unknown) {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        if (!stopped) setArtifactError(reason);
      }
    };

    const tick = async () => {
      try {
        const next = await apiGet<JobRecord>(`/api/v1/jobs/${encodeURIComponent(id)}`, ac.signal);
        if (stopped) return;
        setJob(next);
        setError(null);
        if (next.status === "queued" || next.status === "running") {
          await loadLogs();
          if (stopped) return;
          timer = window.setTimeout(() => void tick(), 2000);
          return;
        }
        if (ended(next.status)) {
          await loadLogs();
          await loadArtifacts();
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };

    void tick();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [id]);

  async function onCancel() {
    setCancelLocked(true);
    setCancelError(null);
    try {
      await apiPostJson<JobRecord>(`/api/v1/jobs/${encodeURIComponent(id)}/cancel`, {});
    } catch (reason: unknown) {
      setCancelLocked(false);
      setCancelError(reason);
    }
  }

  async function onDownload(name: string) {
    setDownloadError(null);
    try {
      await downloadArtifact(id, name);
    } catch (reason: unknown) {
      setDownloadError(reason);
    }
  }

  const active = job?.status === "queued" || job?.status === "running";
  return (
    <Shell showNav>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {job ? (
        <>
          <h1>
            {typeLabel(job.type)} <span className="status">{statusLabel(job.status)}</span>
          </h1>
          <p className="note">时间是 UTC</p>
          <p>created_at {job.created_at}</p>
          {job.started_at ? <p>started_at {job.started_at}</p> : null}
          {job.finished_at ? <p>finished_at {job.finished_at}</p> : null}
          {job.error ? <p>{job.error}</p> : null}
          {job.error_reason ? <p className="note">{job.error_reason}</p> : null}
          {job.result != null ? (
            <details>
              <summary>结果</summary>
              <pre className="log">{JSON.stringify(job.result, null, 2)}</pre>
            </details>
          ) : null}
          <h2>日志</h2>
          <pre className="log">{logs.trim() ? logs : "暂无日志"}</pre>
          {errorLines(logError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          <h2>产物</h2>
          {errorLines(artifactError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          {errorLines(downloadError).map((line) => (
            <p key={line}>{line}</p>
          ))}
          {!artifactError && (!ended(job.status) || artifacts.length === 0) ? <p>还没有产物</p> : null}
          {!artifactError && artifacts.length > 0 ? (
            <ul className="entries">
              {artifacts.map((item) => (
                <li key={item.name} className="entry">
                  <span>
                    {item.name} {item.size}
                  </span>
                  <button type="button" onClick={() => void onDownload(item.name)}>
                    下载
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
          {active ? (
            <p>
              <button type="button" disabled={cancelLocked} onClick={() => void onCancel()}>
                {cancelLocked ? "正在取消" : "取消任务"}
              </button>
            </p>
          ) : null}
          {errorLines(cancelError).map((line) => (
            <p key={line}>{line}</p>
          ))}
        </>
      ) : null}
    </Shell>
  );
}
```

日志是 `<pre>`，不是 `<textarea>`，没有 `contentEditable`。取消成功后不把轮询停掉；按钮保持禁用，直到状态不再是 `queued`/`running` 从而不再渲染。终态没有取消按钮。不要加「删除任务」。

`App.tsx` 在 Task 6 的文件上增加 JobDetail 的 import 和这一条路由：

```tsx
<Route path="/jobs/:id" element={<JobDetail />} />
```

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。

- [ ] **Step 3: 手工核对未知任务**

dev server 打开 `http://127.0.0.1:5173/jobs/does-not-exist`。

Expected: 页顶是「无法连接服务」（API 没开）或接口原文「任务不存在」（API 开着且令牌正确）。页面没有「取消任务」，没有可编辑的日志框。

- [ ] **Step 4: Commit**

```bash
git add web/src/pages/JobDetail.tsx web/src/App.tsx
git commit -m "feat: 添加任务详情、日志尾与产物下载"
```

---

### Task 8: 来源字段与模型页

**Files:**

- Create: `web/src/sourcePayload.ts`
- Create: `web/src/sourcePayload.test.ts`
- Create: `web/src/pages/SourceFields.tsx`
- Create: `web/src/pages/Models.tsx`
- Modify: `web/src/App.tsx` — `import { Models } from "./pages/Models"` 与 `<Route path="/models" element={<Models />} />`

**Interfaces:**

- Consumes: `isSafeWizardReturn` 已由 `wizardReturnTarget` 使用；`apiGet`、`apiPostJson`、`apiPostForm`、`apiDelete`、`errorLines`、`ModelRecord`
- Produces:
  - `export type SourceMode = "upload" | "local" | "oss" | "url"`
  - `export type SourceDraft`
  - `export function emptySourceDraft(): SourceDraft`
  - `export type SourceBody = { kind: "form"; body: FormData } | { kind: "json"; body: { source: Record<string, unknown> } }`
  - `export function buildSourceBody(resource: "model" | "calibration", draft: SourceDraft): { ok: true; body: SourceBody } | { ok: false; error: string }`
  - `export function SourceFields(props: { resource: "model" | "calibration"; busy: boolean; onSubmit: (body: SourceBody) => void })`
  - `export function Models()`

- [ ] **Step 1: 写会失败的来源测试**

`web/src/sourcePayload.test.ts`

```ts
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
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm --prefix web test -- src/sourcePayload.test.ts`

Expected: FAIL。找不到 `./sourcePayload`。

- [ ] **Step 3: 写 sourcePayload、SourceFields、Models**

`web/src/sourcePayload.ts`

```ts
export type SourceMode = "upload" | "local" | "oss" | "url";

export type SourceDraft = {
  mode: SourceMode;
  file: File | null;
  path: string;
  objectKey: string;
  bucket: string;
  endpoint: string;
  region: string;
  maxObjects: string;
  url: string;
};

export function emptySourceDraft(): SourceDraft {
  return {
    mode: "upload",
    file: null,
    path: "",
    objectKey: "",
    bucket: "",
    endpoint: "",
    region: "",
    maxObjects: "",
    url: "",
  };
}

export type SourceBody =
  | { kind: "form"; body: FormData }
  | { kind: "json"; body: { source: Record<string, unknown> } };

export function buildSourceBody(
  resource: "model" | "calibration",
  draft: SourceDraft,
): { ok: true; body: SourceBody } | { ok: false; error: string } {
  if (draft.mode === "upload") {
    if (!draft.file) return { ok: false, error: "请选择文件" };
    const name = draft.file.name.toLowerCase();
    if (resource === "model" && !name.endsWith(".onnx")) return { ok: false, error: "请选择 .onnx 文件" };
    if (resource === "calibration" && !name.endsWith(".zip")) return { ok: false, error: "请选择 .zip 文件" };
    const body = new FormData();
    body.append("file", draft.file);
    return { ok: true, body: { kind: "form", body } };
  }
  if (draft.mode === "local") {
    const path = draft.path.trim();
    if (!path.startsWith("/")) return { ok: false, error: "path 必须是服务器上的绝对路径" };
    return { ok: true, body: { kind: "json", body: { source: { type: "local", path } } } };
  }
  if (draft.mode === "oss") {
    const objectKey = draft.objectKey.trim();
    if (!objectKey) return { ok: false, error: "请填写 object" };
    if (objectKey.startsWith("/")) return { ok: false, error: "object 不合法（不能以 / 开头）" };
    if (resource === "model" && objectKey.endsWith("/")) {
      return { ok: false, error: "模型的 object 不能以 / 结尾" };
    }
    if (
      resource === "calibration" &&
      !objectKey.endsWith("/") &&
      !objectKey.toLowerCase().endsWith(".zip")
    ) {
      return { ok: false, error: "校准集的 object 必须是 .zip 对象，或以 / 结尾的前缀" };
    }
    const source: Record<string, unknown> = { type: "oss", object: objectKey };
    if (draft.bucket.trim()) source.bucket = draft.bucket.trim();
    if (draft.endpoint.trim()) source.endpoint = draft.endpoint.trim();
    if (draft.region.trim()) source.region = draft.region.trim();
    if (resource === "calibration" && draft.maxObjects.trim()) {
      const max = Number(draft.maxObjects.trim());
      if (!Number.isInteger(max)) return { ok: false, error: "max_objects 需要是整数" };
      source.max_objects = max;
    }
    return { ok: true, body: { kind: "json", body: { source } } };
  }
  const url = draft.url.trim();
  if (!url.startsWith("https://")) return { ok: false, error: "url 必须是 https 链接" };
  return { ok: true, body: { kind: "json", body: { source: { type: "url", url } } } };
}
```

`web/src/pages/SourceFields.tsx`

```tsx
import { useState } from "react";
import { buildSourceBody, emptySourceDraft, type SourceBody, type SourceMode } from "../sourcePayload";

const MODES: { id: SourceMode; label: string }[] = [
  { id: "upload", label: "上传" },
  { id: "local", label: "本地路径" },
  { id: "oss", label: "OSS" },
  { id: "url", label: "直链" },
];

export function SourceFields({
  resource,
  busy,
  onSubmit,
}: {
  resource: "model" | "calibration";
  busy: boolean;
  onSubmit: (body: SourceBody) => void;
}) {
  const [draft, setDraft] = useState(emptySourceDraft);
  const [error, setError] = useState<string | null>(null);
  const patch = (partial: Partial<typeof draft>) => setDraft((prev) => ({ ...prev, ...partial }));

  function submit() {
    const built = buildSourceBody(resource, draft);
    if (!built.ok) {
      setError(built.error);
      return;
    }
    setError(null);
    onSubmit(built.body);
  }

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <div>
        {MODES.map((mode) => (
          <button
            key={mode.id}
            type="button"
            className={draft.mode === mode.id ? "text-button current" : "text-button"}
            onClick={() => patch({ mode: mode.id })}
          >
            {mode.label}
          </button>
        ))}
      </div>
      {draft.mode === "upload" ? (
        <label className="field">
          文件
          <input
            type="file"
            accept={resource === "model" ? ".onnx" : ".zip"}
            onChange={(event) => patch({ file: event.target.files?.[0] ?? null })}
          />
        </label>
      ) : null}
      {draft.mode === "local" ? (
        <>
          <label className="field">
            路径
            <input value={draft.path} onChange={(event) => patch({ path: event.target.value })} />
          </label>
          <p className="note">服务器上的绝对路径，且必须在允许的目录内。</p>
          {resource === "calibration" ? <p className="note">校准集可以是图片目录或 zip。</p> : null}
        </>
      ) : null}
      {draft.mode === "oss" ? (
        <>
          <p className="note">凭证只在服务器上配置。不要把密钥贴到这里。</p>
          <label className="field">
            object
            <input value={draft.objectKey} onChange={(event) => patch({ objectKey: event.target.value })} />
          </label>
          {resource === "calibration" ? (
            <p className="note">以 / 结尾表示图片前缀，否则必须是 .zip。object 不能以 / 开头。</p>
          ) : null}
          <label className="field">
            bucket
            <input value={draft.bucket} onChange={(event) => patch({ bucket: event.target.value })} />
          </label>
          {resource === "calibration" ? (
            <label className="field">
              max_objects
              <input value={draft.maxObjects} onChange={(event) => patch({ maxObjects: event.target.value })} />
            </label>
          ) : null}
          <details>
            <summary>高级选项</summary>
            <label className="field">
              endpoint
              <input value={draft.endpoint} onChange={(event) => patch({ endpoint: event.target.value })} />
            </label>
            <label className="field">
              region
              <input value={draft.region} onChange={(event) => patch({ region: event.target.value })} />
            </label>
          </details>
        </>
      ) : null}
      {draft.mode === "url" ? (
        <>
          <label className="field">
            URL
            <input value={draft.url} onChange={(event) => patch({ url: event.target.value })} />
          </label>
          <p className="note">使用 https。签名留在链接里即可，服务不会把链接原文返回来。</p>
        </>
      ) : null}
      {error ? <p>{error}</p> : null}
      <button type="submit" disabled={busy}>
        {busy ? (draft.mode === "upload" ? "正在上传" : "正在提交") : "登记"}
      </button>
    </form>
  );
}
```

表单里没有 access key、secret、STS 输入，也没有 `server_path` 或 `max_total_bytes`。

`web/src/pages/Models.tsx`

```tsx
import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  apiDelete,
  apiGet,
  apiPostForm,
  apiPostJson,
  errorLines,
  type ModelRecord,
} from "../api";
import type { SourceBody } from "../sourcePayload";
import { statusLabel } from "../copy";
import { wizardReturnTarget } from "../wizardReturn";
import { Shell } from "./Shell";
import { SourceFields } from "./SourceFields";

function modelName(row: ModelRecord): string {
  if (row.original_name) return row.original_name;
  return (row.model_id || row.id).slice(0, 12);
}

export function Models() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const returnPath = params.get("return") ?? "";
  const passthroughModel = params.get("model");
  const passthroughCal = params.get("calibration");
  const back = wizardReturnTarget(returnPath, { model: passthroughModel, calibration: passthroughCal });
  const [rows, setRows] = useState<ModelRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [acting, setActing] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;
    const run = async () => {
      try {
        const data = await apiGet<{ models: ModelRecord[] }>("/api/v1/models", ac.signal);
        if (stopped) return;
        setRows(data.models);
        setError(null);
        if (data.models.some((row) => row.status === "downloading")) {
          timer = window.setTimeout(() => void run(), 2000);
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };
    void run();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [formKey, acting]);

  async function onSubmit(body: SourceBody) {
    setBusy(true);
    setNotice(null);
    setError(null);
    try {
      const result =
        body.kind === "form"
          ? await apiPostForm<ModelRecord>("/api/v1/models", body.body)
          : await apiPostJson<ModelRecord>("/api/v1/models", body.body);
      const ready = result.status !== 202 && result.data.status === "ready" && result.data.model_id;
      if (ready && result.data.model_id) {
        const target = wizardReturnTarget(returnPath, {
          model: result.data.model_id,
          calibration: passthroughCal,
        });
        if (result.status === 200) {
          if (target) {
            navigate(target, { state: { notice: "已有相同内容，使用已有模型" } });
            return;
          }
          setNotice("已有相同内容，使用已有模型");
        } else if (target) {
          navigate(target);
          return;
        }
      }
      setFormKey((value) => value + 1);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }

  async function onAct(id: string) {
    setActing(id);
    setError(null);
    try {
      await apiDelete(`/api/v1/models/${encodeURIComponent(id)}`);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setActing(null);
    }
  }

  return (
    <Shell showNav>
      <h1>模型</h1>
      {back ? (
        <p>
          <Link to={back}>返回向导</Link>
        </p>
      ) : null}
      {notice ? <p>{notice}</p> : null}
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {rows && rows.length === 0 ? <p>还没有模型</p> : null}
      <div>
        {rows?.map((row) => (
          <div key={row.id} className="row">
            <span>{modelName(row)}</span>
            <span className="status">{statusLabel(row.status)}</span>
            <span>{row.size == null ? "无" : String(row.size)}</span>
            <span>{(row.status === "failed" || row.status === "downloading") && row.error ? row.error : ""}</span>
            {row.status === "downloading" ? (
              <button type="button" disabled={acting === row.id} onClick={() => void onAct(row.id)}>
                {acting === row.id ? "正在取消" : "取消下载"}
              </button>
            ) : null}
            {row.status === "failed" ? (
              <button type="button" disabled={acting === row.id} onClick={() => void onAct(row.id)}>
                {acting === row.id ? "正在提交" : "删除记录"}
              </button>
            ) : null}
          </div>
        ))}
      </div>
      <hr />
      <SourceFields key={formKey} resource="model" busy={busy} onSubmit={(body) => void onSubmit(body)} />
    </Shell>
  );
}
```

`return` 不合法时 `wizardReturnTarget` 返回 `null`：不显示「返回向导」，登记成功后留在本页。202 不把新的下载 id 放进返回链接。`model` / `calibration` 查询参数不预选、不滚动。`ready` 行没有删除按钮。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。`sourcePayload.test.ts` 通过。

- [ ] **Step 5: 手工核对开放重定向**

dev server 打开 `http://127.0.0.1:5173/models?return=https://evil.example`。

Expected: 页面没有「返回向导」。再打开 `http://127.0.0.1:5173/models?return=/jobs/new/onnx_qdq_ptq&calibration=cal-1`。Expected: 有「返回向导」，它指向 `/jobs/new/onnx_qdq_ptq?calibration=cal-1`。表单方式文字是「上传」「本地路径」「OSS」「直链」。OSS 一段能看到「凭证只在服务器上配置。不要把密钥贴到这里。」页面上没有密钥输入框。

停掉 dev server。

- [ ] **Step 6: Commit**

```bash
git add web/src/sourcePayload.ts web/src/sourcePayload.test.ts web/src/pages/SourceFields.tsx web/src/pages/Models.tsx web/src/App.tsx
git commit -m "feat: 添加模型登记页"
```

---

### Task 9: 校准集页

**Files:**

- Create: `web/src/pages/CalibrationSets.tsx`
- Modify: `web/src/App.tsx` — `import { CalibrationSets } from "./pages/CalibrationSets"` 与 `<Route path="/calibration-sets" element={<CalibrationSets />} />`

**Interfaces:**

- Consumes: `SourceFields`、`wizardReturnTarget`、`apiGet`、`apiPostJson`、`apiPostForm`、`apiDelete`、`errorLines`、`CalibrationRecord`、`statusLabel`、`Shell`
- Produces: `export function CalibrationSets()`。成功且就绪时 push 到 `return`，查询参数里这次的 `calibration` 覆盖进入页面时的同名参数，`model` 原样放回。不显示「已有相同内容，使用已有模型」。

- [ ] **Step 1: 写校准集页**

`web/src/pages/CalibrationSets.tsx`

```tsx
import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  apiDelete,
  apiGet,
  apiPostForm,
  apiPostJson,
  errorLines,
  type CalibrationRecord,
} from "../api";
import { statusLabel } from "../copy";
import type { SourceBody } from "../sourcePayload";
import { wizardReturnTarget } from "../wizardReturn";
import { Shell } from "./Shell";
import { SourceFields } from "./SourceFields";

export function CalibrationSets() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const returnPath = params.get("return") ?? "";
  const passthroughModel = params.get("model");
  const passthroughCal = params.get("calibration");
  const back = wizardReturnTarget(returnPath, { model: passthroughModel, calibration: passthroughCal });
  const [rows, setRows] = useState<CalibrationRecord[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [acting, setActing] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    let timer = 0;
    let stopped = false;
    const run = async () => {
      try {
        const data = await apiGet<{ calibration_sets: CalibrationRecord[] }>(
          "/api/v1/calibration-sets",
          ac.signal,
        );
        if (stopped) return;
        setRows(data.calibration_sets);
        setError(null);
        if (data.calibration_sets.some((row) => row.status === "downloading")) {
          timer = window.setTimeout(() => void run(), 2000);
        }
      } catch (reason: unknown) {
        if (stopped || (reason instanceof DOMException && reason.name === "AbortError")) return;
        setError(reason);
      }
    };
    void run();
    return () => {
      stopped = true;
      ac.abort();
      window.clearTimeout(timer);
    };
  }, [formKey, acting]);

  async function onSubmit(body: SourceBody) {
    setBusy(true);
    setError(null);
    try {
      const result =
        body.kind === "form"
          ? await apiPostForm<CalibrationRecord>("/api/v1/calibration-sets", body.body)
          : await apiPostJson<CalibrationRecord>("/api/v1/calibration-sets", body.body);
      const ready = result.status !== 202 && result.data.status === "ready" && result.data.calibration_id;
      if (ready) {
        const target = wizardReturnTarget(returnPath, {
          model: passthroughModel,
          calibration: result.data.calibration_id,
        });
        if (target) {
          navigate(target);
          return;
        }
      }
      setFormKey((value) => value + 1);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }

  async function onAct(id: string) {
    setActing(id);
    setError(null);
    try {
      await apiDelete(`/api/v1/calibration-sets/${encodeURIComponent(id)}`);
    } catch (reason: unknown) {
      setError(reason);
    } finally {
      setActing(null);
    }
  }

  return (
    <Shell showNav>
      <h1>校准集</h1>
      {back ? (
        <p>
          <Link to={back}>返回向导</Link>
        </p>
      ) : null}
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {rows && rows.length === 0 ? <p>还没有校准集</p> : null}
      <div>
        {rows?.map((row) => (
          <div key={row.calibration_id} className="row">
            <span>{row.calibration_id.slice(0, 12)}</span>
            <span className="status">{statusLabel(row.status)}</span>
            <span>{row.images == null ? "无" : String(row.images)}</span>
            <span>{(row.status === "failed" || row.status === "downloading") && row.error ? row.error : ""}</span>
            {row.status === "downloading" ? (
              <button type="button" disabled={acting === row.calibration_id} onClick={() => void onAct(row.calibration_id)}>
                {acting === row.calibration_id ? "正在取消" : "取消下载"}
              </button>
            ) : null}
            {row.status === "failed" ? (
              <button type="button" disabled={acting === row.calibration_id} onClick={() => void onAct(row.calibration_id)}>
                {acting === row.calibration_id ? "正在提交" : "删除记录"}
              </button>
            ) : null}
          </div>
        ))}
      </div>
      <hr />
      <SourceFields key={formKey} resource="calibration" busy={busy} onSubmit={(body) => void onSubmit(body)} />
    </Shell>
  );
}
```

`ready` 行没有删除。名称用 `calibration_id` 前 12 位。数量用 `images`。

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。

- [ ] **Step 3: 手工核对**

dev server 打开 `http://127.0.0.1:5173/calibration-sets?return=/jobs/new/tensorrt_ptq&model=sha-1`。

Expected: 标题「校准集」。有「返回向导」。空列表或连接失败时能看到「还没有校准集」或「无法连接服务」。上传控件的 accept 是 `.zip`。本地路径下有「校准集可以是图片目录或 zip。」OSS 的 object 下有「以 / 结尾表示图片前缀，否则必须是 .zip。object 不能以 / 开头。」并且有 `max_objects`。直链下有「使用 https。签名留在链接里即可，服务不会把链接原文返回来。」

停掉 dev server。

- [ ] **Step 4: Commit**

```bash
git add web/src/pages/CalibrationSets.tsx web/src/App.tsx
git commit -m "feat: 添加校准集登记页"
```

---

### Task 10: 四步向导

**Files:**

- Create: `web/src/pages/Wizard.tsx`
- Modify: `web/src/App.tsx` — `import { Wizard } from "./pages/Wizard"` 与 `<Route path="/jobs/new/:type" element={<Wizard />} />`，放在 `/jobs/:id` 之前，避免被更宽的路径抢走（`/jobs/new/:type` 与 `/jobs/:id` 不冲突，顺序不影响，仍把 new 放在 `:id` 前面）。

**Interfaces:**

- Consumes: `isJobType`、`JOB_TYPE_LABEL`、`CALIBRATION_MODE`、`PRESETS`、`ADVANCED_FIELDS`、`TRT_INT8_NOTE`、`presetById`、`emptyAdvanced`、`AdvancedInput`、`calibrationReady`、`validateAdvanced`、`buildJobBody`、`CalibrationChoice`、`registerHref`、`apiGet`、`apiPostJson`、`errorLines`、`ModelRecord`、`CalibrationRecord`、`Shell`
- Produces: `export function Wizard()`。未知 type 不发请求。提交 202 后 `navigate(\`/jobs/${id}\`, { replace: true })`。

- [ ] **Step 1: 写向导**

`web/src/pages/Wizard.tsx`

```tsx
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
```

预选 GET 的 404、未就绪和缺参都不写入 `listError`。向导列表只渲染 `status === "ready"`。`downloading` 与 `failed` 不出现。提交进行中按钮禁用。4xx/5xx 留在确认步，展示 `errorLines`。第一步「上一步」去 `/`。

`Wizard` 在未知类型时提前 return。这是条件调用组件而不是条件调用 hook：`WizardForm` 自己持有 hooks。保持这个拆分，不要把 `useState` 移回 `Wizard` 的条件 return 后面。

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。不要放宽 `tsconfig`，也不要关掉 `verbatimModuleSyntax`。

- [ ] **Step 3: 手工核对五种类型与未知类型**

dev server：

1. 打开 `/jobs/new/nope`。Expected: 「未知任务类型」和「回到首页」。网络面板没有 `/api` 请求。
2. 打开 `/jobs/new/onnx_qdq_ptq`。Expected: `1 / 4　模型`。没选模型时「下一步」禁用。
3. 打开 `/jobs/new/tensorrt_build`，若能进入第三步。Expected: 预设第一项是「FP16」。选「INT8」后出现 TRT_INT8_NOTE 那一整句，并且「下一步」仍可用。
4. 打开 `/jobs/new/tensorrt_ptq` 的第二步。Expected: 默认是「使用校准集」，另一项是「复用校准缓存」。两项都空时「下一步」禁用。
5. 打开 `/jobs/new/openvino_convert` 的第二步。Expected: 默认「不使用校准集」，此时「下一步」可用。
6. 打开 `/jobs/new/openvino_ptq`。Expected: 校准步没有「不使用校准集」。

停掉 dev server。

- [ ] **Step 4: Commit**

```bash
git add web/src/pages/Wizard.tsx web/src/App.tsx
git commit -m "feat: 添加四步任务向导"
```

---

### Task 11: 环境页

**Files:**

- Create: `web/src/pages/Capabilities.tsx`
- Modify: `web/src/App.tsx` — `import { Capabilities } from "./pages/Capabilities"` 与 `<Route path="/capabilities" element={<Capabilities />} />`

**Interfaces:**

- Consumes: `apiGet`、`errorLines`、`CapabilitiesRecord`、`isJobType`、`JOB_TYPE_LABEL`、`Shell`
- Produces: `export function Capabilities()`。只请求一次，不轮询，没有按钮。

- [ ] **Step 1: 写环境页**

`web/src/pages/Capabilities.tsx`

```tsx
import { useEffect, useState } from "react";
import { apiGet, errorLines, type CapabilitiesRecord } from "../api";
import { isJobType, JOB_TYPE_LABEL } from "../copy";
import { Shell } from "./Shell";

const LIMITS = [
  ["max_upload_mb", "单次上传上限（MB）"],
  ["max_concurrent_jobs", "同时运行的任务"],
  ["max_gpu_jobs", "同时占用 GPU 的任务"],
  ["job_timeout_seconds", "单任务超时（秒）"],
] as const;

function leaf(value: unknown): string {
  if (value === null || value === undefined || value === "") return "无";
  if (typeof value === "boolean") return value ? "是" : "否";
  if (typeof value === "string" || typeof value === "number") return String(value);
  if (Array.isArray(value)) {
    if (value.length === 0) return "无";
    return value.map((item) => (item !== null && typeof item === "object" ? JSON.stringify(item) : leaf(item))).join("、");
  }
  return JSON.stringify(value);
}

function KeyLines({ value }: { value: Record<string, unknown> | null }) {
  if (!value) return <p>无</p>;
  const entries = Object.entries(value);
  if (entries.length === 0) return <p>无</p>;
  return (
    <>
      {entries.map(([key, item]) => (
        <p key={key}>
          {key} {leaf(item)}
        </p>
      ))}
    </>
  );
}

export function Capabilities() {
  const [data, setData] = useState<CapabilitiesRecord | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    apiGet<CapabilitiesRecord>("/api/v1/capabilities", ac.signal)
      .then((row) => setData(row))
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason);
      });
    return () => ac.abort();
  }, []);

  const gpu = data?.environment.gpu;
  const gpuEmpty = gpu == null || gpu.length === 0;
  return (
    <Shell showNav>
      <h1>环境</h1>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {data ? (
        <>
          <h2>已注册任务类型</h2>
          {data.job_types.map((type) => (
            <p key={type}>{isJobType(type) ? `${type}　${JOB_TYPE_LABEL[type]}` : type}</p>
          ))}
          <hr />
          <h2>限制</h2>
          {LIMITS.map(([key, label]) => (
            <p key={key}>
              {label} {leaf(data.limits[key])}
            </p>
          ))}
          <hr />
          <h2>环境</h2>
          <h2>onnxruntime</h2>
          <KeyLines value={data.environment.onnxruntime} />
          <h2>tensorrt</h2>
          <KeyLines value={data.environment.tensorrt} />
          <h2>openvino</h2>
          <KeyLines value={data.environment.openvino} />
          <h2>gpu</h2>
          {gpuEmpty ? <p>未检测到 GPU</p> : gpu?.map((item, index) => <KeyLines key={index} value={item} />)}
          <hr />
          <h2>后端</h2>
          {Object.entries(data.backends).map(([name, backend]) => (
            <p key={name}>
              {name} {backend.job_types.join("、")} {backend.requires_gpu ? "需要 GPU" : "不需要 GPU"}
            </p>
          ))}
        </>
      ) : null}
    </Shell>
  );
}
```

环境键名保持 `onnxruntime`、`tensorrt`、`openvino`、`gpu`。正式类型旁边写中文名；`fake` 这类只显示原字符串。不要把 `report` 画成图。页面上没有 `<button>`。

- [ ] **Step 2: 构建**

Run: `npm --prefix web test && npm --prefix web run build`

Expected: PASS。

- [ ] **Step 3: 手工核对**

dev server 打开 `http://127.0.0.1:5173/capabilities`。

Expected: 四个区块标题是「已注册任务类型」「限制」「环境」「后端」。限制标签依次含「单次上传上限（MB）」「同时运行的任务」「同时占用 GPU 的任务」「单任务超时（秒）」。没有按钮。API 未启动时只显示「无法连接服务」，不另外写一句探测失败。

停掉 dev server。

- [ ] **Step 4: Commit**

```bash
git add web/src/pages/Capabilities.tsx web/src/App.tsx
git commit -m "feat: 添加环境能力页"
```

此时 `App.tsx` 必须同时包含这七条业务路由加 `*`：`/`、`/jobs/new/:type`、`/jobs`、`/jobs/:id`、`/models`、`/calibration-sets`、`/capabilities`。缺任何一条就在本任务补上再提交。

---

### Task 12: Dockerfile 与 README

**Files:**

- Modify: `Dockerfile:24-26`
- Modify: `README.md` 配置表（约 302 行附近的 `QS_HOST` 行之后）与「快速开始」之后（约 321 行之后）

**Interfaces:**

- Consumes: Task 4 的 cwd `web/dist` 规则。容器 `WORKDIR` 是 `/opt/sto-quant-service`。
- Produces: 镜像构建在源码树没有 `web/dist` 时失败。README 写出两个终端和「先构建再 docker build」。

- [ ] **Step 1: 改 Dockerfile**

在 `COPY scripts ./scripts` 下一行、`RUN python3 -m pip install` 之前插入：

```dockerfile
COPY web/dist ./web/dist
```

不要在镜像里安装 Node。不要改 `USER`、`EXPOSE`、`HEALTHCHECK`、`ENTRYPOINT` 或 Python 依赖。不要修改 `.dockerignore`。

- [ ] **Step 2: 改 README**

在配置表 `QS_HOST` / `QS_PORT` / `QS_LOG_LEVEL` 那一行后面加一行：

```markdown
| `QS_STATIC_DIR` | 空 | 非空时作为前端静态目录；空则用当前工作目录下的 `web/dist`。目录中没有 `index.html` 时不托管页面 |
```

在「开发：`.venv/bin/pytest -q`，`.venv/bin/ruff check .`。」这段和「## 验证状态」之间插入：

````markdown
## 界面

本地开两个终端。API 在仓库根目录启动。前端开发服务器把 `/api` 和 `/healthz` 代理到 `127.0.0.1:8000`。把令牌写进 `web/.env.local`（从 `web/.env.example` 复制），不要提交。

```bash
# API
export QS_API_TOKEN=dev-token QS_DATA_DIR=./data
.venv/bin/sto-quant-serve

# web/.env.local
# VITE_QS_API_TOKEN=dev-token
npm --prefix web run dev
```

上面注释行是 `web/.env.local` 的内容，不是 shell 导出。生产构建先执行 `npm --prefix web ci && npm --prefix web run build`（生成 gitignore 的 `web/dist`），再 `docker build`。镜像构建不安装 Node。没有 `web/dist` 时 `COPY web/dist` 会使镜像构建失败。
````

- [ ] **Step 3: 核对差异**

Run: `git diff -- Dockerfile README.md`

Expected: Dockerfile 新增且仅新增 `COPY web/dist ./web/dist`。README 有 `QS_STATIC_DIR` 和「界面」两段。`git diff -- .dockerignore` 为空。

不要在本环境执行 `docker build`。README 已说明私有基础镜像在这里拉不下来；没有 `web/dist` 时构建失败是 Dockerfile 的 `COPY` 语义，不需要一次失败的构建来证明。

Run: `npm --prefix web test && .venv/bin/pytest tests/test_static_hosting.py -q`

Expected: PASS。

- [ ] **Step 4: Commit**

```bash
git add Dockerfile README.md
git commit -m "docs: 说明界面的本地启动与镜像复制 web/dist"
```

---

### Task 13: 手工走通

**Files:**

- 无。只有走不通时才改前面任务里的文件。

**Interfaces:**

- Consumes: 全部页面、`create_app` 静态托管、`web/dist`
- Produces: 无新导出。走通即 v1 界面按设计的成功标准完成。不要加设计里没有的页面。

- [ ] **Step 1: 准备令牌、构建、夹具**

写 `web/.env.local`（不要 `git add`）：

```text
VITE_QS_API_TOKEN=dev-token
```

Run:

```bash
npm --prefix web ci && npm --prefix web run build
.venv/bin/python -c "from pathlib import Path; from tests.conftest import build_onnx_bytes, make_zip, png_bytes; root = Path('/tmp/qs-ui'); root.mkdir(exist_ok=True); (root / 'm.onnx').write_bytes(build_onnx_bytes()); (root / 'c.zip').write_bytes(make_zip({'a.png': png_bytes()}))"
```

Expected: `web/dist/index.html` 存在。`/tmp/qs-ui/m.onnx` 与 `/tmp/qs-ui/c.zip` 存在。`git status --short` 不出现 `web/dist` 或 `web/.env.local`。

- [ ] **Step 2: 起 API 并核对保留路径**

在仓库根：

```bash
export QS_API_TOKEN=dev-token QS_DATA_DIR=./data
.venv/bin/sto-quant-serve
```

另开终端：

```bash
curl -s localhost:8000/healthz
curl -s -H "Authorization: Bearer dev-token" localhost:8000/api/v1/capabilities
curl -s -o /dev/null -w "%{content_type}\n" localhost:8000/docs
curl -s localhost:8000/ | head -c 200
curl -s localhost:8000/jobs/abc | head -c 200
```

Expected:

- `/healthz` 正文是 `{"status":"ok"}`。
- `/api/v1/capabilities` 的正文以 `{` 开头，并且含 `job_types`，不是首页 HTML。
- `/docs` 的 content-type 含 `text/html`，正文不是 `web/dist/index.html` 的 `<div id="root">` 应用壳（Swagger 页面）。
- `/` 与 `/jobs/abc` 的正文都含 `id="root"`，状态码 200。

- [ ] **Step 3: 浏览器走通一条成功或失败都算数的路径**

打开 `http://127.0.0.1:8000/`。按这个顺序点：

1. 页脚「模型」。登记方式保持「上传」，选择 `/tmp/qs-ui/m.onnx`，点「登记」。Expected: 按钮在请求期间是「正在上传」且不可用。成功后列表出现一行，状态是「就绪」。若内容重复，页面或回到向导后能看到「已有相同内容，使用已有模型」。
2. 导航「校准集」。上传 `/tmp/qs-ui/c.zip`，点「登记」。Expected: 列表出现一行，状态「就绪」，名称是 id 前 12 位。`ready` 行没有「删除记录」。
3. 品牌文字 `sto-quant-service` 回到 `/`。点「ONNX QDQ 量化」。
4. 第 1 步只出现就绪模型。选中它。点「下一步」。Expected: `2 / 4　校准`。没有「不使用校准集」。选中就绪校准集。点「下一步」。
5. 第 3 步默认预设「面向 TensorRT」。不要改高级项。点「下一步」。Expected: 确认页中文名下有一行次要色的 `onnx_qdq_ptq`。`options` 的 JSON 是 `{"target":"tensorrt"}`。下面有「其余使用服务默认」。
6. 点「提交」。Expected: 按钮变为「正在提交」且不可用。随后地址变为 `/jobs/<id>`，并且后退不会回到确认页（`replace`）。
7. 详情页等到状态变成「完成」或「失败」。Expected: 日志在 `<pre>` 里，不能编辑；空日志时是「暂无日志」。失败时屏幕上的句子与接口 `error` 相同。完成后产物区有 `name` 和字节数；点「下载」。在开发者工具里该请求的 URL 不含 `dev-token`，请求头含 `Authorization: Bearer dev-token`。
8. 若在变成终态之前仍看到「取消任务」，点它。Expected: 没有确认框，文案变成「正在取消」，按钮不可用，轮询继续，直到状态是「完成」「失败」或「已取消」。终态后按钮消失。

再打开 `/jobs/new/tensorrt_build`，进入预设步，选「INT8」。Expected: 看到「模型需要已经带有 Q/DQ，或者在高级选项里填写校准缓存任务。否则服务会拒绝这次构建。」这一行不阻止到确认页。

打开 `/capabilities`。Expected: 四段文字，没有按钮。若 `job_types` 含五个正式类型，每个旁边有中文名。

- [ ] **Step 4: 没有 dist 时 API 仍是 API**

停掉服务。把当前目录临时切走再看默认行为已由 pytest 覆盖。再跑一次：

Run: `.venv/bin/pytest -q && .venv/bin/ruff check . && npm --prefix web test`

Expected: 全部 PASS。

若本任务为了走通而改了代码，用说明原因的 `fix:` 提交那些文件。不要提交 `web/dist`、`web/.env.local`、`web/node_modules` 或 `/tmp/qs-ui`。没有改动就不做空提交。

---

## 设计对照

实现时用这一张表核对，不要再加页面：

| 设计 | 任务 |
| --- | --- |
| 路由、页眉、页脚、未知类型、未注册类型 | Task 5、10 |
| 预设、高级项省略默认、形状、均值缩放、封闭字段表 | Task 2、10 |
| `return` 必须等于 `/jobs/new/<五个类型之一>` | Task 2、8、9、10 |
| 错误原文、401 第二行、中止不提示、无法连接 | Task 3 |
| 静态托管、保留路径、没有 index.html 时与今天相同 | Task 4、12 |
| 任务列表 3 秒、详情 2 秒、日志尾 200、取消、blob 下载 | Task 6、7 |
| 模型与校准集四种来源、202 留在页内、200/201 回到向导 | Task 8、9 |
| 环境四段、不轮询 | Task 11 |
| 视觉与中文状态词 | Task 2 的 `styles.css` 与 `STATUS_LABEL` |
| 镜像 `COPY web/dist`、两个终端 | Task 12 |
| 成功标准里的手工走通 | Task 13 |
