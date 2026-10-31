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
        css = client.get("/static/docs/swagger-ui.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]
        assert "spa-marker" not in css.text
        bundle = client.get("/static/docs/swagger-ui-bundle.js")
        assert bundle.status_code == 200
        assert "javascript" in bundle.headers["content-type"]
        anon = TestClient(client.app)
        denied = anon.get("/api/v1/capabilities")
        assert denied.status_code == 401
        assert denied.json()["error"] == "未授权：缺少或错误的 Bearer 令牌"
        assert "spa-marker" not in denied.text
        posted = client.post("/jobs/abc")
        assert posted.status_code == 405
        assert "spa-marker" not in posted.text


def test_docs_disabled_stays_json_when_spa_mounted(tmp_path, make_settings):
    (tmp_path / "index.html").write_text(HTML, encoding="utf-8")
    settings = make_settings(docs_enabled=False)
    with TestClient(create_app(settings, BackendRegistry(), static_dir=tmp_path)) as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/static/docs/swagger-ui.css"):
            response = client.get(path)
            assert response.status_code == 404, path
            assert response.json() == {"error": "资源不存在"}
            assert "spa-marker" not in response.text
        assert client.get("/").text == HTML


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
