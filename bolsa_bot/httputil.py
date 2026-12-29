"""Bounded HTTP reads: every response body read has a per-read socket timeout and a total deadline.

urllib's `timeout` only bounds a single socket operation. A server (or proxy) that keeps an
SSE stream open and trickles bytes, or dribbles a chunked body, resets that timeout on every
byte and `resp.read()` can block forever. `read_body` reads incrementally and aborts once the
total deadline passes, and for SSE it returns as soon as the JSON-RPC response we are waiting
for has arrived, instead of waiting for the server to close the stream.
"""
from __future__ import annotations

import json
import socket
import time
from typing import Any, Callable, Optional

# Monotonic time of the last HTTP progress (request started or response bytes/response finished).
# The poller watchdog uses it so a long cycle made of many slow-but-progressing calls is not
# mistaken for a hang, while a single stuck call still trips the stall limit.
_last_progress = time.monotonic()


def note_progress() -> None:
    global _last_progress
    _last_progress = time.monotonic()


def last_progress() -> float:
    return _last_progress


class DeadlineExceeded(TimeoutError):
    """The whole response did not arrive within the total deadline."""


def _set_sock_timeout(resp: Any, value: float) -> None:
    for getter in (lambda: resp.fp.raw._sock, lambda: resp.fp._sock, lambda: resp.raw._sock):
        try:
            sock = getter()
        except Exception:
            continue
        if sock is not None:
            try:
                sock.settimeout(max(0.05, value))
            except Exception:
                pass
            return


def _read_some(resp: Any, n: int) -> bytes:
    read1 = getattr(resp, "read1", None)
    if callable(read1):
        return read1(n)
    fp = getattr(resp, "fp", None)
    if fp is not None and hasattr(fp, "read1"):
        return fp.read1(n)
    return resp.read(n)


def sse_response_complete(buf: bytes, expect_id: Any) -> bool:
    """True once an SSE buffer contains the JSON-RPC response for expect_id (complete event)."""
    text = buf.decode("utf-8", "replace").replace("\r\n", "\n")
    # Only consider finished events (terminated by a blank line).
    end = text.rfind("\n\n")
    if end < 0:
        return False
    for block in text[:end].split("\n\n"):
        data = "\n".join(l[5:].lstrip() for l in block.split("\n") if l.startswith("data:"))
        if not data:
            continue
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            if isinstance(m, dict) and "id" in m and (expect_id is None or m.get("id") == expect_id) \
                    and ("result" in m or "error" in m):
                return True
    return False


def read_body(resp: Any, *, read_timeout: float, deadline_s: float,
              stop_when: Optional[Callable[[bytes], bool]] = None, chunk: int = 65536) -> bytes:
    """Read a response body with a per-read timeout and a hard total deadline.

    stop_when(buf) -> bool lets streaming responses finish early (e.g. SSE once the reply arrived).
    """
    note_progress()
    deadline = time.monotonic() + deadline_s
    buf = bytearray()
    headers = getattr(resp, "headers", None)
    ctype = ""
    try:
        ctype = (headers.get("Content-Type", "") if headers is not None else "") or ""
    except Exception:
        ctype = ""
    is_sse = "text/event-stream" in ctype
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExceeded(f"The read operation timed out (total deadline of {deadline_s:g}s exceeded)")
        _set_sock_timeout(resp, min(read_timeout, remaining))
        try:
            part = _read_some(resp, chunk)
        except socket.timeout as exc:
            if time.monotonic() >= deadline:
                raise DeadlineExceeded(
                    f"The read operation timed out (total deadline of {deadline_s:g}s exceeded)") from exc
            raise
        if not part:
            break
        note_progress()
        buf.extend(part)
        if stop_when is not None and is_sse and stop_when(bytes(buf)):
            break
    return bytes(buf)
