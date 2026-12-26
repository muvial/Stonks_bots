"""Local mock of the La Bolsa OAuth + MCP HTTP endpoints for tests."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List


class MockServer:
    def __init__(self):
        self.calls: List[Dict[str, Any]] = []
        self.tool_handlers: Dict[str, Any] = {}
        self.valid_tokens = {"access-1"}
        self.issued = 1
        self.refresh_count = 0
        self.token_requests: List[Dict[str, str]] = []
        self.register_requests: List[Dict[str, Any]] = []
        self.register_count = 0
        self.sse = False
        self.rate_limit = 0
        self.retry_after = None
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, obj, headers=None):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(n).decode()
                if self.path == "/api/oauth/register":
                    payload = json.loads(raw) if raw.strip() else {}
                    outer.register_requests.append(payload)
                    outer.register_count += 1
                    return self._json(200, {
                        "client_id": f"test-client-{outer.register_count}",
                        "client_name": payload.get("client_name", "Stonks Bots"),
                        "redirect_uris": payload.get("redirect_uris", []),
                        "token_endpoint_auth_method": "none",
                    })
                if self.path == "/api/oauth/token":
                    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
                    outer.token_requests.append(form)
                    if form.get("grant_type") == "refresh_token":
                        outer.refresh_count += 1
                    outer.issued += 1
                    tok = f"access-{outer.issued}"
                    outer.valid_tokens.add(tok)
                    return self._json(200, {"access_token": tok, "refresh_token": "refresh-x",
                                            "token_type": "Bearer", "expires_in": 3600})
                if self.path == "/api/mcp" and outer.rate_limit > 0:
                    outer.rate_limit -= 1
                    self.send_response(429)
                    if outer.retry_after:
                        self.send_header("Retry-After", outer.retry_after)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/api/mcp":
                    authz = self.headers.get("Authorization", "")
                    tok = authz.replace("Bearer ", "")
                    if tok not in outer.valid_tokens:
                        return self._json(401, {"error": "invalid_token"})
                    msg = json.loads(raw)
                    outer.calls.append({"msg": msg, "headers": dict(self.headers)})
                    if "id" not in msg:
                        self.send_response(202)
                        self.end_headers()
                        return
                    if msg["method"] == "initialize":
                        res = {"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}
                        return self._json(200, res, {"Mcp-Session-Id": "sess-1"})
                    if msg["method"] == "tools/call":
                        name = msg["params"]["name"]
                        args = msg["params"].get("arguments", {})
                        handler = outer.tool_handlers.get(name)
                        try:
                            out = handler(args) if handler else {}
                        except Exception as exc:
                            res = {"jsonrpc": "2.0", "id": msg["id"], "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]}}
                            return self._json(200, res)
                        result = {"content": [{"type": "text", "text": "Result:\n" + json.dumps(out)}]}
                        res = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
                        if outer.sse:
                            body = ("event: message\ndata: " + json.dumps(res) + "\n\n").encode()
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        return self._json(200, res)
                    return self._json(200, {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "nope"}})
                return self._json(404, {})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def tool_calls(self, name):
        return [c for c in self.calls if c["msg"].get("method") == "tools/call" and c["msg"]["params"]["name"] == name]
