"""测试用本地 HTTP 服务（仅回环）。"""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAYLOAD = b"0123456789" * 100


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    hits: list[str] = []

    def log_message(self, *a):  # 静音
        pass

    def do_GET(self):
        path, _, _q = self.path.partition("?")
        Handler.hits.append(self.path)
        routes = self.server.routes  # type: ignore[attr-defined]
        if path in routes:
            return routes[path](self)
        self.send_response(404)
        self.end_headers()

    # 常用响应
    def ok(self, body=PAYLOAD, headers=None, with_len=True):
        self.send_response(200)
        if with_len:
            self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


def serve(routes):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.routes = routes  # type: ignore[attr-defined]
    Handler.hits = []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def slow(h: Handler):
    time.sleep(2)
    h.ok()


def drip(h: Handler):
    h.send_response(200)
    h.end_headers()
    for _ in range(50):
        try:
            h.wfile.write(b"x" * 10)
            h.wfile.flush()
        except OSError:
            return
        time.sleep(0.05)
