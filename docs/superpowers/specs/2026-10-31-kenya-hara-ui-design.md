# sto-quant-service 原研哉风格统一工具入口 — 设计说明

日期：2026-10-31
状态：已按产品讨论定稿。本文只定义 v1 界面。本文不包含实现。

## 背景

sto-quant-service 是内网使用的 FastAPI 量化与转换服务。已有能力：

- `onnx_qdq_ptq`：ONNX Runtime 静态 QDQ
- `tensorrt_build`：trtexec 构建引擎
- `tensorrt_ptq`：TensorRT Python API 隐式 INT8 校准并构建
- `openvino_convert`：ONNX 转 OpenVINO IR
- `openvino_ptq`：NNCF INT8

今天只有 HTTP API。前缀 `/api/v1`，除 `/healthz` 外需要 `Authorization: Bearer <QS_API_TOKEN>`。交互文档在 `/docs`。模型、校准集、任务、能力和错误体以仓库 `README.md` 为准。本文不改变这些契约。

使用的人是 Min 和少数内部同事，用来每天提交任务、看结果、下载产物。不是对外产品，不需要注册、多账号或品牌宣传页。

视觉参照原研哉：纸一样的底、克制的字、把步骤藏进一条安静的路径。复杂选项还在，只是默认看不见。

## 目标

- 打开站点根路径就能选任务类型并跑完，日常成功路径不再依赖 curl。
- 向导以预设为主。高级项折叠，不填就沿用服务端默认。
- 覆盖模型、校准集、任务（列表、详情、日志尾、产物下载、取消）和环境能力。
- 页面与 API 同源。生产构建把固定 Bearer 令牌写进前端包，供受信任的内网使用。

## 非目标（v1）

- 多用户登录、会话、RBAC、按人审计。
- 深色主题、主题切换、用户自定义配色。
- 图表、报表看板、逐层可视化、把 `report.json` 画成图。
- 修改量化、转换、存储、鉴权、任务状态机。后端只增加静态页面托管。
- 单独的前端仓库、设计系统包、组件库。
- 移动端专用布局、国际化框架、实时推送（WebSocket / SSE）。
- 在界面里删除已结束任务、删除已就绪模型或已就绪校准集。这些删除仍只走现有 API。
- 字符串简写来源（`oss://`、裸 `https://`、`server_path`）。界面只提交结构化 `source`。

## 信息架构

浏览器路径由前端路由处理。服务端对它们返回同一份 `index.html`。

| 路径 | 作用 |
| --- | --- |
| `/` | 五种任务类型条目。页脚文字链：任务、模型、校准集、环境 |
| `/jobs/new/:type` | 该类型的向导。`:type` 只接受下表五个值 |
| `/jobs` | 最近任务 |
| `/jobs/:id` | 状态、错误、日志尾、产物、取消 |
| `/models` | 登记与列表。向导可深链到此页创建 |
| `/calibration-sets` | 登记与列表。向导可深链到此页创建 |
| `/capabilities` | 只读环境能力 |

五个类型与中文名。首页条目只显示中文名。向导确认页在中文名下用次要色再写一行类型字符串，字体与正文相同，便于对照 API：

| type | 中文名 | 一句话 | 校准 |
| --- | --- | --- | --- |
| `onnx_qdq_ptq` | ONNX QDQ 量化 | 插入 Q/DQ，得到量化 ONNX | 必须 |
| `tensorrt_build` | TensorRT 构建 | 用 trtexec 构建引擎 | 可选，用于对比 |
| `tensorrt_ptq` | TensorRT 校准 | 用校准图做 INT8 并构建引擎 | 校准集或已有校准缓存，二选一 |
| `openvino_convert` | OpenVINO 转换 | 把 ONNX 转成 IR | 可选，用于对比 |
| `openvino_ptq` | OpenVINO 量化 | 用 NNCF 做 INT8 | 必须 |

`GET /api/v1/capabilities` 的 `job_types` 里没有的类型，首页条目仍显示，但不是链接，旁边写「当前环境未注册」。`fake` 与 `fake_gpu` 不出现在首页。这次请求失败时，页顶显示错误，五个类型仍可进入向导；提交时由任务接口拒绝未注册类型。

未知的 `/jobs/new/:type` 显示「未知任务类型」，并给出回到首页的文字链。不发请求。

页眉在每一页相同：文字 `sto-quant-service` 链到 `/`。内页在页眉下加一行文字导航：任务、模型、校准集、环境。当前项字重 500，其余 400。首页不在页眉重复这四项，只在页脚放同样的四个链接。

## 向导

一次只显示一步。步骤文字是「1 / 4　模型」这种一行字，没有进度条。按钮是「上一步」「下一步」。第一步的「上一步」回到 `/`。最后一步的主按钮是「提交」。

### 步骤是否出现

四步始终保留，避免同一种任务的步数变来变去。

1. 模型。五种类型都必填。没选中就绪模型时，「下一步」不可用。
2. 校准。按上表决定是必选、可跳过，还是「校准集 / 校准缓存」二选一。必选时，没选中就绪校准集就不能进入下一步。可跳过且保持「不使用校准集」时，可以进入下一步。
3. 预设。高级选项收在 `<details>`，摘要文字是「高级选项」。
4. 确认。只读复述将要提交的内容，然后 `POST /api/v1/jobs`。

可跳过的校准步默认是「不使用校准集」。用户要点一下「使用校准集」才出现列表。跳过时请求体不带 `calibration_id`。

`tensorrt_ptq` 的第二步默认「使用校准集」。另一项是「复用校准缓存」，一个文本框填写已有任务 id，提交时写入 `options.calibration_cache_job_id`，并且不带 `calibration_id`。两项互斥，必须完成一项。「下一步」在两项都空着时不可用。

`tensorrt_build` 选了「INT8」预设时，第三步预设下方有一行说明：「模型需要已经带有 Q/DQ，或者在高级选项里填写校准缓存任务。否则服务会拒绝这次构建。」这行字不阻止提交。服务端仍按现有规则校验。

### 模型与校准的选择

列表只来自 `GET /api/v1/models` 与 `GET /api/v1/calibration-sets`。向导里只能选 `status=ready` 的记录。`downloading` 与 `failed` 不出现在向导的选择列表里。没有就绪记录时，这一步写「还没有就绪的模型」或「还没有就绪的校准集」，并链到登记页。

提交使用模型记录上的 `model_id`（就绪后的 sha256）。不使用下载完成前的临时 `id`。校准使用 `calibration_id`。

从向导到登记页的地址只有这两种：

- 建模型：`/models?return=/jobs/new/<type>`。已经选了就绪校准集时，再加上 `&calibration=<calibration_id>`。
- 建校准集：`/calibration-sets?return=/jobs/new/<type>`。已经选了就绪模型时，再加上 `&model=<model_id>`。

`return` 必须完全等于 `/jobs/new/` 加上五个类型之一，不能带查询串或其它路径。不符合时，登记页忽略它：页面仍可登记，成功后留在本页，也不显示「返回向导」。这是为了避免开放重定向。

`model` 与 `calibration` 在登记页只作透传，不预选、不滚动、不打开某条记录。

登记结果：

- HTTP 200 或 201，且记录已就绪：用 push 进入 `return`。模型写入 `model=<model_id>`，校准集写入 `calibration=<calibration_id>`。进入本页时带来的另一个 id 原样放回。同名参数以这次新建的 id 为准。模型因内容相同返回 200 时，界面写「已有相同内容，使用已有模型」，仍算成功并带回该 `model_id`。
- HTTP 202：留在登记页，展示这条记录的状态。不自动返回向导。合法 `return` 时页顶保留「返回向导」，目标是 `return` 加上进入本页时已有的 `model`、`calibration`，不附带这次仍在下载的新 id。用户回到向导后，在列表里选择已经就绪的记录。

向导读取查询参数。`model` 与 `calibration` 先各发一次 GET，只有 `status=ready` 才预选。缺参、404、未就绪都忽略，不显示成错误。

### 预设与高级选项

预设决定请求体里始终出现的那几个字段。高级项与服务端默认相同则不出现在 JSON 里。确认页对未发送的高级项写「其余使用服务默认」，不把默认值再抄一遍。

下拉的第一项是「服务默认」，选中时不发送该字段。数字框和文本框空白则不发送。不发送 `null`，也不发送空字符串。布尔值与服务端默认相同时不发送；勾选框的初始状态等于该默认，改成不同才发送，改回默认则再次省略。

`input_shape`、`min_shape`、`opt_shape`、`max_shape` 是单行文本。空白则省略。有内容时必须是 JSON 数组或对象（以 `[` 或 `{` 开头）。解析失败时停在当前步，文案是「形状需要是 JSON 数组或对象」。TensorRT 的 min、opt、max 要么三个都空，要么三个都有；否则文案是「动态形状需要同时填写最小、最优、最大」，不能进入确认步。

`mean_values` 与 `scale_values` 是逗号分隔的数字。空白则省略。有内容时必须是 1 个或 3 个数字，否则文案是「均值和缩放需要 1 个或 3 个数字」。

#### `onnx_qdq_ptq`

预设（始终发送 `target`）：

| 预设 | 发送 |
| --- | --- |
| 面向 TensorRT（默认） | `{"target":"tensorrt"}` |
| 面向 OpenVINO | `{"target":"openvino"}` |
| 通用 | `{"target":"generic"}` |

高级：`calibrate_method`（`minmax` / `entropy` / `percentile`）、`percentile`（仅当方法选了 percentile 时出现；隐藏时不发送）、`max_images`、`input_name`、`input_shape`、`exclude_output_producers`（勾选，服务端默认关）、预处理里的 `resize`（`letterbox` / `stretch`）和 `color`（`rgb` / `bgr`）。预处理只有改了才发送，形如 `{"preprocess":{"resize":"letterbox","color":"rgb"}}`，只含改过的键。

不放进 v1 表单、因此永不由界面发送：`activation_type`、`weight_type`、对称与逐通道开关、`quantize_bias`、`op_types_to_quantize`、`nodes_to_exclude`、`exclude_regex`、`shuffle_seed`、`skip_preprocess_optimization`、`parity_images`、`layer_report` 及其相关项，以及 `preprocess` 的 `scale`、`mean`、`std`、`pad_value`、`dtype`。要改这些，继续用 API。

#### `tensorrt_build`

| 预设 | 发送 |
| --- | --- |
| FP16（默认） | `{"precision":"fp16"}` |
| FP32 | `{"precision":"fp32"}` |
| INT8 | `{"precision":"int8"}` |

`int8_mode` 不发送，沿用服务端 `auto`。

高级：`workspace_mib`、`min_shape`、`opt_shape`、`max_shape`、`calibration_cache_job_id`、`fp16_fallback`、`benchmark`。后两个是勾选，服务端默认都是开。

不放进表单：`int8_mode`、`builder_optimization_level`、`precision_constraints`、逐层精度、`sparsity`、`export_layer_info`、`verbose`、`extra_trtexec_args`、基准的次数与时长、`parity_images`、`preprocess`、`input_name`、`timing_cache`。

#### `tensorrt_ptq`

| 预设 | 发送 |
| --- | --- |
| Entropy2（默认） | `{"calibration_algorithm":"entropy2"}` |
| MinMax | `{"calibration_algorithm":"minmax"}` |
| Entropy | `{"calibration_algorithm":"entropy"}` |

`legacy` 不在预设里，v1 界面不能选。

高级：`max_images`、`batch_size`、`workspace_mib`、形状三件套、`fp16_fallback`（勾选，服务端默认开）。复用缓存时，`calibration_cache_job_id` 来自第二步，不在高级里再填一次。

不放进表单：`shuffle_seed`、`timing_cache`、`builder_optimization_level`、`export_layer_info`、`verbose`、基准参数、`parity_images`、`preprocess`、`input_name`。

#### `openvino_convert`

| 预设 | 发送 |
| --- | --- |
| FP16（默认） | `{"precision":"fp16"}` |
| FP32 | `{"precision":"fp32"}` |

高级：`input_shape`、`input_name`、`reshape_batch`、`layout`、`mean_values`、`scale_values`、`device_check`。`device_check` 是勾选，服务端默认开。

不放进表单：`parity_images`、`preprocess`、`shuffle_seed`。

#### `openvino_ptq`

| 预设 | 发送 |
| --- | --- |
| 性能（默认） | `{"preset":"performance"}` |
| 混合 | `{"preset":"mixed"}` |

高级：`subset_size`、`model_type`（`none` / `transformer`）、`target_device`（`cpu` / `gpu` / `npu` / `any`）、`fast_bias_correction`、`input_shape`、`input_name`。`model_type` 的服务端默认是 `none`，`target_device` 是 `cpu`，`fast_bias_correction` 是开。三者都用上面的「与默认相同则不发送」规则。

不放进表单：`ignored_scope`、`compress_weights_fp16`、`benchmark_runs`、`preprocess`、`shuffle_seed`、`parity_images`。

### 确认与离开

确认页用定义列表写出：任务中文名、模型名与 `model_id`、校准（id、或「不使用」、或缓存任务 id）、预设名、将要 POST 的 `options`。主按钮「提交」。

`POST /api/v1/jobs` 返回 202 后，用响应里的 `id` 进入 `/jobs/<id>`。详情页开始短轮询。提交进行中按钮不可用，避免连点两次。

4xx/5xx 留在确认页，展示响应里的 `error`。不自动改选项。用户可以回到前面的步骤。

## 各页行为

### 任务列表 `/jobs`

`GET /api/v1/jobs?limit=50`，按接口既有顺序显示（新的在前）。页上写「最近 50 条」。没有任务时写「还没有任务」。

每行：创建时间原文、中文类型名、状态、模型 id 的前 12 个字符、链到详情。整行可点。

两个原生 `<select>` 做筛选：状态（全部、排队、进行中、完成、失败、已取消）和类型（全部加五个中文名）。对应查询参数 `status` 与 `type`。筛选条件只留在页面状态里，不写进地址栏。改变筛选时立刻按新条件请求。

若最近一次结果里有 `queued` 或 `running`，这次请求结束后再等 3 秒，用当时的筛选条件再请求。不重叠。结果里没有这两种状态就停止。离开页面时中止未完成请求。

v1 不提供删除任务。

### 任务详情 `/jobs/:id`

进入时请求 `GET /api/v1/jobs/:id`。状态若是 `queued` 或 `running`，同时请求 `GET /api/v1/jobs/:id/logs?tail=200`；这两次都结束后再等 2 秒，然后重复。状态若是 `succeeded`、`failed` 或 `cancelled`——包括第一次打开已经结束，以及轮询中刚刚结束——再请求一次日志尾和一次产物列表，然后停止，不再重复。日志失败只显示在日志区，不打断任务轮询。产物失败只显示在产物区。

页面区块，自上而下：

- 中文类型名与状态文字。
- 时间：`created_at`、`started_at`、`finished_at`，有值才显示，原文展示，标注「时间是 UTC」。
- `error` 非空时整段展示，原文，不改写。`error_reason` 有值时放在下一行小字。
- `result` 非空时放在折叠块「结果」里，格式化 JSON。不解释字段，不画图。
- 日志：只读 `<pre>`，保留换行，最高 24rem，超出滚动。空内容写「暂无日志」。不提供下载全部日志的另一条路径；任务若把 `build.log` 放进产物，它出现在产物列表里。
- 产物：`GET /api/v1/jobs/:id/artifacts` 的 `name`、`size`（字节数原文）、下载。未结束或列表为空时写「还没有产物」。
- 取消：仅 `queued` 与 `running` 显示按钮「取消任务」。点击即 `POST /api/v1/jobs/:id/cancel`，没有确认对话框。请求期间按钮文案为「正在取消」，并不可用。运行中的任务在取消接口返回时可能仍是 `running`，要等工作进程把状态写成已取消。所以取消请求成功后不停止轮询，按钮保持不可用，直到详情状态变成 `succeeded`、`failed` 或 `cancelled`。排队中的取消通常会立刻变成 `cancelled`，同一条规则覆盖。取消请求失败时恢复按钮，并显示 `error`。任务已经结束时接口返回 409，同样按原文显示。

产物下载不能用普通链接，因为浏览器不会带上 Bearer。用 `fetch` 带上与其它请求相同的头，成功则把 blob 存成接口返回的 `name`。失败则解析 `error` 并显示。不把令牌放进 URL、查询串或 `window.open`。

### 模型 `/models` 与校准集 `/calibration-sets`

两页结构相同，文案按资源替换。列表在上，登记表单在下。空列表写「还没有模型」或「还没有校准集」。

列表列：名称（模型用 `original_name`，没有则用 id 前 12 位；校准集用 id 前 12 位）、状态、大小或图片数、错误原文（仅 `failed` 或下载中的 `error`）。最近一次列表里有 `downloading` 时，这次请求结束后再等 2 秒刷新。不重叠。没有 `downloading` 就停止。离开页面时中止未完成请求。

行内动作只有两种，对应现有 DELETE 语义：

- `downloading`：「取消下载」
- `failed`：「删除记录」

`ready` 不显示删除。接口若仍返回 409，展示 `error` 原文。

登记表单四个互斥方式，用一行文字切换，不用标签式色块：上传、本地路径、OSS、直链。

| 方式 | 请求 | 字段 |
| --- | --- | --- |
| 上传 | `multipart/form-data`，字段名 `file` | 模型接受 `.onnx`；校准集接受 `.zip` |
| 本地路径 | JSON `{"source":{"type":"local","path":"..."}}` | 一个路径框。说明：服务器上的绝对路径，且必须在允许的目录内。校准集可以是图片目录或 zip |
| OSS | JSON `{"source":{"type":"oss", ...}}` | `object` 必填。`bucket` 可空，空则不发送，由服务端默认桶决定。折叠区内是 `endpoint`、`region`，空则不发送。校准集另外有 `max_objects`，空则不发送 |
| 直链 | JSON `{"source":{"type":"url","url":"..."}}` | 一个 URL 框 |

OSS 校准集的 `object` 下方写明：以 `/` 结尾表示图片前缀，否则必须是 `.zip`。`object` 不能以 `/` 开头。

表单不出现访问密钥、Secret、STS 或任何凭证输入。OSS 一段的说明是：「凭证只在服务器上配置。不要把密钥贴到这里。」直链一段的说明是：「使用 https。签名留在链接里即可，服务不会把链接原文返回来。」

不发送 `max_total_bytes`。不提供字符串简写输入框。

登记按钮在请求期间不可用。成功后表单清空，列表出现新记录。错误停在表单旁，展示 `error`。

### 环境 `/capabilities`

一次 `GET /api/v1/capabilities`。只读，没有按钮。四段，全是文字和细分割线：

1. 已注册任务类型：`job_types`，每个旁边写中文名。五个正式类型之外的名字（例如测试用的 `fake`）按原字符串显示。
2. 限制：`max_upload_mb`、`max_concurrent_jobs`、`max_gpu_jobs`、`job_timeout_seconds`，标签依次为「单次上传上限（MB）」「同时运行的任务」「同时占用 GPU 的任务」「单任务超时（秒）」。
3. 环境：`environment.onnxruntime`、`tensorrt`、`openvino`、`gpu`。版本、路径、是否可执行、设备列表按键展示。`gpu` 为 `null` 或空时写「未检测到 GPU」。
4. 后端：`backends` 里每个名字一行，写出 `job_types` 和是否需要 GPU（`requires_gpu`）。

缺失的标量写「无」。探测失败时接口自己会给出内容，界面不另造错误。本页不轮询。

## 视觉

一页一列。列宽最大 40rem，上边距 4rem，左右 1.25rem。首页的五个类型是纵向文字条目，条目之间一条 1px 分割线，不是带阴影的卡片。向导、列表、详情同一列宽。

| 用途 | 值 |
| --- | --- |
| 页面背景 | `#f7f6f4` |
| 正文 | `#111111` |
| 次要说明、状态 | `#6e6e6e` |
| 分割线、输入框描边 | `#e4e2de` |
| 字号 | 正文 1rem，标题 1.25rem，次要 0.875rem |
| 字重 | 正文 400，标题与按钮 500 |
| 行高 | 正文 1.75，标题 1.4 |
| 字体 | `"PingFang SC", "Noto Sans SC", "Source Han Sans SC", "Microsoft YaHei", sans-serif`。不加载网络字体 |

字重只用 400 和 500，对应正文与标题。不引入衬线字体、图标字体或自定义字体文件。

控件：

- 按钮与文本输入：透明底、1px `#111111` 描边、无圆角、无阴影。悬停只给文字加下划线，不填充、不变色。
- 主按钮与次按钮外观相同。区别只在文案和位置：一步里向前的动作放在右侧，向后的放在左侧。
- 链接：`#111111`，有下划线。
- 焦点：`outline: 1px solid #111111`，`outline-offset: 2px`。
- 状态不是彩色徽章，也没有底色块。状态就是 `#6e6e6e` 的一个词。
- 不用图标字体、插画、动效、骨架屏。等待时禁用该按钮，文案换成「正在提交」「正在上传」或「正在取消」。

状态用词，全站一致：

| 值 | 界面 |
| --- | --- |
| `queued` | 排队 |
| `running` | 进行中 |
| `succeeded` | 完成 |
| `failed` | 失败 |
| `cancelled` | 已取消 |
| `downloading` | 下载中 |
| `ready` | 就绪 |

界面文案用中文。类型的 API 字符串、id、JSON、日志保持原文。`<html lang="zh-CN">`。

## 技术

代码放在仓库内的 `web/`，不新建仓库。

- Vite、React、TypeScript。实现时采用当时的稳定版，且不低于 React 18、Vite 5、TypeScript 5。具体版本写进 `web/package.json`，并提交 `package-lock.json`。
- 路由用 `react-router-dom`。这是路由库，不是界面套件。
- 样式只有 `web/src/styles.css`。不用 CSS 框架、CSS-in-JS、组件库。
- 数据请求用 `fetch`。不用 axios，不用全局状态库。向导状态放在向导页面组件里。
- 开发与构建用 Node 22。包管理用 npm。

建议的文件（实现时按此拆，不再细分）：

| 文件 | 职责 |
| --- | --- |
| `web/src/main.tsx` | 挂载、`BrowserRouter` |
| `web/src/App.tsx` | 路由表 |
| `web/src/styles.css` | 全部样式 |
| `web/src/api.ts` | `fetch` 包装、令牌头、错误解析、上传、产物下载 |
| `web/src/copy.ts` | 类型中文名、状态中文、预设定义 |
| `web/src/pages/Home.tsx` | 首页 |
| `web/src/pages/Wizard.tsx` | 四步向导 |
| `web/src/pages/Jobs.tsx` | 列表 |
| `web/src/pages/JobDetail.tsx` | 详情、轮询、取消、下载 |
| `web/src/pages/Models.tsx` | 模型列表与登记 |
| `web/src/pages/CalibrationSets.tsx` | 校准集列表与登记 |
| `web/src/pages/Capabilities.tsx` | 环境 |
| `web/src/pages/SourceFields.tsx` | 上传 / 本地 / OSS / 直链字段，两页共用 |

`SourceFields.tsx` 只负责字段和拼出 `FormData` 或 JSON。谁发请求、成功后怎么跳转，由模型页和校准集页决定。

### 与 API 同源

开发：Vite 端口 5173。`vite.config.ts` 把 `/api` 和 `/healthz` 代理到 `http://127.0.0.1:8000`。其它路径由 Vite 返回前端的 `index.html`。不配置 CORS，后端也不新增 CORS 中间件。

生产：在运行 FastAPI 的同一台机器上先构建前端，再由 FastAPI 托管 `web/dist`。

静态目录按下面的顺序决定，不用 `Path(__file__)`。`pip install` 之后包在 site-packages 里，按源码位置找 `web/dist` 会找错。

- `create_app(..., static_dir=...)` 传入了路径：用传入的路径。测试用临时目录。
- 否则环境变量 `QS_STATIC_DIR` 非空：用该路径。
- 否则用进程当前工作目录下的 `web/dist`。本地在仓库根启动、容器的工作目录是 `/opt/sto-quant-service` 时，这就是要托管的目录。从其它目录启动而又要界面时，设置 `QS_STATIC_DIR`。

仅当该目录里有 `index.html` 时才托管。没有时应用与今天相同：只有 API、`/healthz`、`/docs`。

托管方式：`/assets` 下的构建产物按文件返回。其余 GET 在不是保留路径时返回 `index.html`，状态 200。这样直接打开 `/jobs/某id` 也能进前端路由。保留路径绝不返回 `index.html`：`/api/`、`/docs`、`/redoc`、`/openapi.json`、`/healthz`。`web/dist` 不提交进 git。

镜像：Dockerfile 不安装 Node。构建镜像的人先在含令牌的环境执行 `npm ci && npm run build`，然后 `docker build`。Dockerfile 增加 `COPY web/dist ./web/dist`。工作目录仍是 `/opt/sto-quant-service`，入口进程的当前目录就是它，因此默认静态路径指向复制进来的 `web/dist`。没有 `web/dist` 时镜像构建失败，这是故意的，避免做出一个没有界面的镜像还让人以为有。Python 依赖、用户、端口、健康检查不因界面改动而改变。

### 令牌

环境变量名是 `VITE_QS_API_TOKEN`。

- 构建时由 Vite 写入包内。运行中的页面不能再改它。FastAPI 的 `QS_API_TOKEN` 不会自动传给浏览器。
- 值非空：每个 `/api` 请求加上 `Authorization: Bearer <值>`。
- 值为空或不存在：不发送 `Authorization`。这只用于本地 `QS_ALLOW_NO_AUTH=1`。
- 仓库提交 `web/.env.example`，内容是空的 `VITE_QS_API_TOKEN=` 和两行注释，说明要复制为 `web/.env.local`（该文件 gitignore）以及令牌会出现在构建产物里。
- 不把令牌写入日志、界面、下载 URL 或错误文案。401 的固定说明见下一节。

信任边界：任何能打开页面的人都能从 JS 里读到这个令牌。v1 接受这一点，因为服务本来就是一个共享 Bearer，并且只放在受信任的内网。不要为了藏令牌再做一个运行时下发接口。

本地两个终端：

```bash
# API
export QS_API_TOKEN=dev-token QS_DATA_DIR=./data
.venv/bin/sto-quant-serve

# web/.env.local
# VITE_QS_API_TOKEN=dev-token
npm --prefix web run dev
```

## 错误与边界

`api.ts` 对所有非 2xx：

- 体是 JSON 且 `error` 为字符串：原样显示。
- 否则显示「服务没有返回可读的错误」。
- 网络失败、请求被中止以外的失败：显示「无法连接服务」。离开页面导致的中止不提示。
- HTTP 401：在 `error` 原文之下再加一行：「未授权。确认构建时写了 VITE_QS_API_TOKEN；本地免鉴权则设置 QS_ALLOW_NO_AUTH=1，并留空令牌。」API 现有 401 文案是「未授权」，两行一起看就够了。

向导在客户端就禁止选择或提交未就绪的模型与校准集。若仍收到 409（列表过期、下载失败），停在确认页展示 `error`，不跳转。

日志只读，只显示尾部 200 行。界面不提供写日志、不提供清空。

取消只针对未结束任务。已结束任务没有取消按钮。

上传超过限制时，展示接口的 `error`（现为「请求体超过大小上限」）。不在前端再算一次限额来拦截；环境页已经能看到 `max_upload_mb`。

直接访问不存在的任务、模型、校准集：展示接口 404 的 `error`（「任务不存在」「模型不存在」「校准集不存在」）。

## 架构、组件与数据流

```
浏览器
  |  GET /、/jobs、/models...          -> index.html（生产由 FastAPI；开发由 Vite）
  |  GET /assets/*                     -> 构建产物
  |  /api/v1/*  Bearer（构建时写入）   -> 现有路由，契约不变
  |  /healthz /docs /openapi.json      -> 与今天相同

web/src/pages/*  --调用-->  web/src/api.ts  --fetch-->  /api/v1
web/src/copy.ts  提供中文名与预设，不发请求
FastAPI create_app(static_dir) 只在 index.html 存在时多托管静态文件
```

页面不共享可变缓存。每次进入页面自己请求。向导里从登记页带回来的 id，再 `GET` 一次确认 `ready`，然后才预选。

提交任务的数据流：

1. 确认页组装 `{type, model_id, calibration_id?, options}`。可跳过校准且用户跳过时，没有 `calibration_id` 键。`tensorrt_ptq` 复用缓存时，没有 `calibration_id`，`options.calibration_cache_job_id` 有值。
2. `POST /api/v1/jobs`。
3. 202：`history` 替换到 `/jobs/<id>`（用 replace，避免后退再次停在确认页把人诱导向再提交一次；表单状态已经不在了）。
4. 详情页轮询，直到状态不属于 `queued` 与 `running`。
5. 结束后列出产物。用户点击下载，`fetch` 带令牌取回文件。

登记资源的数据流：选一种来源，按上表 POST `/api/v1/models` 或 `/api/v1/calibration-sets`。同步就绪且带有合法 `return` 则回到向导；异步则留在列表里轮询到 `ready` 或 `failed`。

组件之间没有事件总线。`SourceFields` 通过 `onSubmit` 把已经组好的 body 交给页面。页面负责 `api.ts`、错误和跳转。

## 以后实现时怎样算做完

下面全部成立，才算 v1 界面做完。在此之前不要加本文没有写的页面。

- 团队打开 `/`，不用 curl，能选一种类型、走完向导、在详情里看到完成或失败。
- 失败时屏幕上的句子与接口 `error` 一致。
- 成功后能下载该任务的产物，且下载请求带有 Bearer。
- 进行中的任务可以取消；日志区域只有尾部文本，不能编辑。
- 未就绪的模型或校准集在向导里选不中；硬提交得到的 409 原样显示。
- `/api/v1/capabilities`、`/healthz`、`/docs` 在托管静态文件之后仍然是原来的 JSON 或 OpenAPI，而不是 `index.html`。
- 没有 `web/dist` 时，现有 pytest 与只启动 API 的用法保持不变。
- 实现阶段补一个后端测试：给 `create_app(static_dir=临时目录)` 放入一份小的 `index.html`，断言 `GET /` 与 `GET /jobs/abc` 返回这份 HTML，断言 `GET /api/v1/capabilities` 仍是 JSON，断言 `GET /healthz` 仍是 `{"status":"ok"}`。前端不以这一个测试代替手工走通向导。

## 明确不做的实现选择

这些选择已经定了，实现时不要再开一版方案：

- 不用 Ant Design、MUI、Tailwind 或其它界面套件。
- 不把高级选项自动生成成「API 里有的字段全部上屏」。上文字段表是闭合的。
- 不在界面里编辑已提交任务的选项，也不做「用相同选项再跑一次」。再跑就回首页重开一个向导。
- 不新增删除已结束任务的按钮。
- 不把 `report.json` 解析成指标墙。需要看报告的人下载该产物。
