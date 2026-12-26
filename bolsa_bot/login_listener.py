"""Local OAuth callback listener (127.0.0.1:8765). Exchanges the code and exits."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import auth

ROOT = Path(__file__).resolve().parent.parent
RESULT_FILE = ROOT / "state" / "login_result.json"
PID_FILE = ROOT / "state" / "login_listener.pid"
MAX_LIFETIME_S = 3600


def _result(ok: bool, message: str) -> None:
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text(json.dumps({"ok": ok, "message": message, "at": time.time()}))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # never log query strings (they contain the code)
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/callback":
            self.send_response(404)
            self.end_headers()
            return
        try:
            auth.exchange_code(self.path)
            ok, msg = True, "Login complete. You can close this tab."
        except Exception as exc:  # message never contains tokens
            ok, msg = False, f"Login failed: {exc}"
        _result(ok, msg)
        self.send_response(200 if ok else 400)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(f"<html><body><h3>{msg}</h3></body></html>".encode())
        self.server.done = True  # type: ignore[attr-defined]


def serve() -> None:
    PID_FILE.parent.mkdir(exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    srv = HTTPServer((auth.CALLBACK_HOST, auth.CALLBACK_PORT), Handler)
    srv.timeout = 5
    srv.done = False  # type: ignore[attr-defined]
    deadline = time.time() + MAX_LIFETIME_S
    try:
        while not srv.done and time.time() < deadline:  # type: ignore[attr-defined]
            srv.handle_request()
    finally:
        srv.server_close()
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    serve()
