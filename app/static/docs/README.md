# 离线 API 文档静态资源

本目录由 `app/api_docs.py` 挂载到 `/static/docs`，供本服务自带的 Swagger UI（`/docs`）与 ReDoc（`/redoc`）使用，**不依赖外网 CDN**（`validatorUrl` 亦已关闭）。

用 `QS_DOCS_ENABLED=0` 可关闭 `/docs`、`/redoc`、`/openapi.json` 与本目录挂载。

## 文件

| 文件 | 用途 |
|------|------|
| `swagger-ui-bundle.js` / `swagger-ui.css` | Swagger UI（来自 [swagger-ui-dist](https://github.com/swagger-api/swagger-ui)，Apache-2.0） |
| `redoc.standalone.js` | ReDoc standalone（[Redocly/redoc](https://github.com/Redocly/redoc) **2.5.4**，MIT） |
| `favicon-32x32.png` | `/docs`、`/redoc` 页签图标 |
| `licenses/` | 上游 LICENSE / NOTICE，随包分发时保留 |

打包时由 `pyproject.toml` 的 `[tool.setuptools.package-data]` 收入 wheel（`app/static/docs/*` 与 `licenses/*`）。

## 如何更新

1. 从 npm 包取出产物，例如：
   ```bash
   npm pack swagger-ui-dist@<version>
   npm pack redoc@2.5.4   # 或所需版本；standalone 在包内 dist/
   ```
2. 替换本目录中对应的 `.js` / `.css`（及 bundle 旁带的 `*.LICENSE.txt`）。
3. 同步更新 `licenses/` 下的 LICENSE / NOTICE。
4. 跑 `pytest tests/test_api_docs.py`，确认 `/docs`、`/redoc` 仍能加载本地资源。

不要改成指向 `cdn.jsdelivr.net` 等外链：内网 / 离线部署是本目录存在的原因。
