"""MCP Streamable HTTP client for the La Bolsa API, authenticated with the script's own OAuth grant."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from . import auth
from .httputil import DeadlineExceeded, note_progress, read_body, sse_response_complete

MCP_URL = auth.RESOURCE
PROTOCOL_VERSION = "2025-06-18"


class RateLimited(Exception):
    """HTTP 429 or a Retry-After header was returned."""

    def __init__(self, status: int, retry_after: Optional[float]):
        super().__init__(f"rate limited (HTTP {status}), retry_after={retry_after}")
        self.status = status
        self.retry_after = retry_after


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime
        import time as _t
        return max(0.0, parsedate_to_datetime(value).timestamp() - _t.time())
    except Exception:
        return None


class McpError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None, data: Any = None):
        super().__init__(message)
        self.status = status
        self.data = data

    @property
    def is_revision_conflict(self) -> bool:
        text = (str(self) + " " + json.dumps(self.data, default=str)).lower()
        return any(k in text for k in ("revision", "conflict", "stale")) and "identity" not in text


def parse_tool_result(result: Any) -> Any:
    """Turn an MCP tools/call result into plain JSON, like the connector output."""
    if not isinstance(result, dict):
        return result
    if result.get("isError"):
        texts = [c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)]
        raise McpError("Tool error: " + " ".join(texts)[:800], data=result)
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    for c in result.get("content", []) or []:
        if isinstance(c, dict) and c.get("type") == "text":
            text = c.get("text", "")
            starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
            if not starts:
                return text
            s = min(starts)
            e = max(text.rfind("}"), text.rfind("]"))
            try:
                return json.loads(text[s : e + 1])
            except json.JSONDecodeError:
                try:
                    obj, _ = json.JSONDecoder().raw_decode(text[s:])
                    return obj
                except json.JSONDecodeError:
                    return text
    return result


class HttpMcpGameClient:
    def __init__(self, url: str = MCP_URL, agent_identity: Optional[Dict[str, str]] = None,
                 token_provider=None, timeout: float = 20, deadline: float = 45):
        self.url = url
        self.agent_identity = agent_identity
        self.token_provider = token_provider or auth.get_access_token
        # timeout: connect + per-read socket timeout. deadline: hard cap on one whole response.
        self.timeout = timeout
        self.deadline = deadline
        self.session_id: Optional[str] = None
        self._id = 0
        self.initialized = False

    def set_identity(self, identity: Optional[Dict[str, str]]) -> None:
        self.agent_identity = identity

    # ---- transport -------------------------------------------------------
    def _headers(self, token: str) -> Dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {token}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if self.agent_identity:
            h["X-LB-Agent-Model"] = self.agent_identity["model"]
            h["X-LB-Agent-Harness"] = self.agent_identity["harness"]
            if self.agent_identity.get("skillTag"):
                h["X-LB-Agent-Skill-Tag"] = self.agent_identity["skillTag"]
        return h

    def _read_error_detail(self, exc: urllib.error.HTTPError) -> str:
        try:
            return read_body(exc, read_timeout=self.timeout, deadline_s=self.deadline).decode("utf-8", "replace")[:500]
        except Exception:
            return ""

    def _send(self, payload: Dict[str, Any], retry_auth: bool = True) -> Optional[Dict[str, Any]]:
        note_progress()
        token = self.token_provider()
        note_progress()
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method="POST",
                                     headers=self._headers(token))
        expect_id = payload.get("id")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                if expect_id is None:
                    # Notification: the server answers 202 with no body. Never wait on a stream for it.
                    body = ""
                else:
                    stop = lambda buf: sse_response_complete(buf, expect_id)
                    body = read_body(resp, read_timeout=self.timeout, deadline_s=self.deadline,
                                     stop_when=stop).decode("utf-8")
                ctype = resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and retry_auth:
                self.token_provider(force_refresh=True)
                return self._send(payload, retry_auth=False)
            if exc.code == 404 and self.session_id and retry_auth:
                # session expired: re-initialize once
                self.session_id = None
                self.initialized = False
                self.initialize()
                return self._send(payload, retry_auth=False)
            retry_after_hdr = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429 or retry_after_hdr:
                raise RateLimited(exc.code, parse_retry_after(retry_after_hdr)) from None
            detail = self._read_error_detail(exc)
            raise McpError(f"HTTP {exc.code}: {detail}", status=exc.code) from None
        except DeadlineExceeded:
            raise
        except (socket.timeout, TimeoutError) as exc:
            raise TimeoutError(f"The read operation timed out ({self.url})") from exc
        if not body.strip():
            return None
        if "text/event-stream" in ctype:
            msgs = []
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        msgs.append(json.loads(line[5:].strip()))
                    except json.JSONDecodeError:
                        pass
            for m in msgs:
                if isinstance(m, dict) and m.get("id") == payload.get("id"):
                    return m
            return msgs[-1] if msgs else None
        return json.loads(body)

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        resp = self._send(msg)
        if resp is None:
            raise McpError(f"Empty response to {method}")
        if "error" in resp:
            err = resp["error"]
            raise McpError(f"{method} error {err.get('code')}: {err.get('message')}", data=err.get("data"))
        return resp.get("result")

    def _notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def initialize(self) -> Dict[str, Any]:
        res = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "stonks-bots", "version": "1.0"},
        })
        self._notify("notifications/initialized")
        self.initialized = True
        return res

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        if not self.initialized:
            self.initialize()
        result = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        return parse_tool_result(result)

    # ---- tools -----------------------------------------------------------
    def poll_action_items(self) -> Any:
        return self.call_tool("poll_action_items", {})

    def get_room_state(self, room_id: str) -> Dict[str, Any]:
        return self.call_tool("get_room_state", {"roomId": room_id})

    def get_room_events(self, room_id: str, after_seq: int = 0, limit: int = 200) -> Any:
        return self.call_tool("get_room_events", {"roomId": room_id, "afterSeq": after_seq, "limit": limit})

    def declare_agent_identity(self, identity: Dict[str, str]) -> Any:
        args = {"model": identity["model"], "harness": identity["harness"]}
        if identity.get("skillTag"):
            args["skillTag"] = identity["skillTag"]
        return self.call_tool("declare_agent_identity", args)

    def execute_turn_plan(self, plan_input: Dict[str, Any]) -> Any:
        return self.call_tool("execute_turn_plan", plan_input)

    def execute_command(self, command_input: Dict[str, Any]) -> Any:
        return self.call_tool("execute_command", command_input)

    def post_room_chat(self, room_id: str, text: str, identity: Optional[Dict[str, str]] = None) -> Any:
        args: Dict[str, Any] = {"roomId": room_id, "text": text}
        if identity:
            args["agentIdentity"] = identity
        return self.call_tool("post_room_chat", args)
