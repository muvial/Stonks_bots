"""OAuth 2.1 (authorization code + PKCE S256, public client) for the La Bolsa MCP API.

Token values are never printed or logged. Everything secret lives in secrets/ (chmod 600).
On first login the client registers itself with /api/oauth/register and stores the
resulting client_id in secrets/token.json.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets as pysecrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
SECRETS_DIR = ROOT / "secrets"
TOKEN_FILE = SECRETS_DIR / "token.json"
PENDING_FILE = SECRETS_DIR / "pending_login.json"

ISSUER = "https://bolsa.robot-agachado.com"
AUTHORIZE_URL = ISSUER + "/oauth/authorize"
TOKEN_URL = ISSUER + "/api/oauth/token"
REGISTER_URL = ISSUER + "/api/oauth/register"
REVOKE_URL = ISSUER + "/api/oauth/revoke"
RESOURCE = ISSUER + "/api/mcp"

CLIENT_NAME = os.environ.get("STONKS_BOTS_CLIENT_NAME", "Stonks Bots")
CALLBACK_HOST = "127.0.0.1"
CALLBACK_PORT = 8765
REDIRECT_URI = f"http://{CALLBACK_HOST}:{CALLBACK_PORT}/callback"
SCOPES = "rooms:read game:read game:write chat:write rooms:write"


class AuthError(RuntimeError):
    pass


class NotLoggedIn(AuthError):
    pass


def _write_secret(path: Path, data: Dict[str, Any]) -> None:
    SECRETS_DIR.mkdir(mode=0o700, exist_ok=True)
    os.chmod(SECRETS_DIR, 0o700)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8") or "{}")


def _post(url: str, *, data: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None, timeout: float = 15,
          deadline: float = 30) -> Dict[str, Any]:
    from .httputil import note_progress, read_body
    note_progress()
    req = urllib.request.Request(url, data=data, method="POST", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = read_body(resp, read_timeout=timeout, deadline_s=deadline).decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            detail = read_body(exc, read_timeout=timeout, deadline_s=deadline).decode("utf-8", "replace")[:500]
        except Exception:
            detail = ""
        raise AuthError(f"HTTP {exc.code} from {url}: {detail}") from None
    return json.loads(body) if body.strip() else {}


def register_client(redirect_uri: str = REDIRECT_URI) -> Dict[str, Any]:
    payload = {
        "client_name": CLIENT_NAME,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": SCOPES,
    }
    return _post(REGISTER_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})


def _client_file() -> Path:
    return SECRETS_DIR / "client.json"


def stored_client_id() -> Optional[str]:
    for path in (TOKEN_FILE, PENDING_FILE, _client_file()):
        cid = _read_json(path).get("client_id")
        if cid:
            return str(cid)
    return None


def persist_client_id(client_id: str) -> None:
    tok = _read_json(TOKEN_FILE)
    tok["client_id"] = client_id
    _write_secret(TOKEN_FILE, tok)
    _write_secret(_client_file(), {"client_id": client_id})


def get_client_id() -> Optional[str]:
    return stored_client_id()


def ensure_client_id(force_new: bool = False) -> str:
    """Return a public OAuth client_id, registering one on first use."""
    if not force_new:
        existing = stored_client_id()
        if existing:
            persist_client_id(existing)
            return existing
    registered = register_client()
    client_id = registered.get("client_id")
    if not client_id:
        raise AuthError("OAuth registration did not return a client_id.")
    persist_client_id(str(client_id))
    return str(client_id)


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def start_login(client_id: Optional[str] = None) -> Dict[str, str]:
    """Create PKCE + state, persist them, and return the authorize URL."""
    cid = client_id or ensure_client_id()
    persist_client_id(cid)
    verifier = _b64url(pysecrets.token_bytes(48))
    challenge = _b64url(hashlib.sha256(verifier.encode()).digest())
    state = _b64url(pysecrets.token_bytes(24))
    _write_secret(PENDING_FILE, {
        "client_id": cid,
        "code_verifier": verifier,
        "state": state,
        "redirect_uri": REDIRECT_URI,
        "created_at": time.time(),
    })
    params = {
        "response_type": "code",
        "client_id": cid,
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "resource": RESOURCE,
    }
    return {"authorize_url": AUTHORIZE_URL + "?" + urllib.parse.urlencode(params), "client_id": cid, "state": state}


def parse_code_input(value: str) -> Dict[str, Optional[str]]:
    value = value.strip()
    if value.startswith("http://") or value.startswith("https://") or "?" in value:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(value).query)
        if "error" in q:
            raise AuthError("Authorization failed: " + q["error"][0] + " " + q.get("error_description", [""])[0])
        return {"code": (q.get("code") or [None])[0], "state": (q.get("state") or [None])[0]}
    return {"code": value, "state": None}


def _store_tokens(client_id: str, tok: Dict[str, Any], previous: Optional[Dict[str, Any]] = None) -> None:
    prev = previous or {}
    now = time.time()
    data = {
        "client_id": client_id,
        "access_token": tok["access_token"],
        "refresh_token": tok.get("refresh_token") or prev.get("refresh_token"),
        "token_type": tok.get("token_type", "Bearer"),
        "scope": tok.get("scope", prev.get("scope", SCOPES)),
        "expires_at": now + float(tok["expires_in"]) if tok.get("expires_in") is not None else None,
        "obtained_at": now,
    }
    _write_secret(TOKEN_FILE, data)


def exchange_code(code_or_url: str) -> Dict[str, Any]:
    pend = _read_json(PENDING_FILE)
    if not pend.get("code_verifier"):
        raise AuthError("No pending login. Run login first.")
    parsed = parse_code_input(code_or_url)
    if not parsed["code"]:
        raise AuthError("No authorization code found in input.")
    if parsed["state"] is not None and parsed["state"] != pend.get("state"):
        raise AuthError("State mismatch; refusing to exchange code.")
    form = {
        "grant_type": "authorization_code",
        "code": parsed["code"],
        "redirect_uri": pend["redirect_uri"],
        "client_id": pend["client_id"],
        "code_verifier": pend["code_verifier"],
        "resource": RESOURCE,
    }
    tok = _post(TOKEN_URL, data=urllib.parse.urlencode(form).encode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"})
    if "access_token" not in tok:
        raise AuthError("Token endpoint did not return an access_token.")
    _store_tokens(pend["client_id"], tok)
    PENDING_FILE.unlink(missing_ok=True)
    return status()


def refresh() -> Dict[str, Any]:
    tok = _read_json(TOKEN_FILE)
    if not tok.get("refresh_token"):
        raise NotLoggedIn("No refresh token stored; log in again.")
    form = {
        "grant_type": "refresh_token",
        "refresh_token": tok["refresh_token"],
        "client_id": tok["client_id"],
        "resource": RESOURCE,
    }
    new = _post(TOKEN_URL, data=urllib.parse.urlencode(form).encode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"})
    if "access_token" not in new:
        raise AuthError("Refresh failed: no access_token in response.")
    _store_tokens(tok["client_id"], new, previous=tok)
    return _read_json(TOKEN_FILE)


def get_access_token(force_refresh: bool = False, skew: float = 60) -> str:
    tok = _read_json(TOKEN_FILE)
    if not tok.get("access_token"):
        raise NotLoggedIn("Not logged in. Run: python3 run_bot.py login  (approve it in the browser).")
    exp = tok.get("expires_at")
    if force_refresh or (exp is not None and time.time() >= float(exp) - skew):
        if tok.get("refresh_token"):
            tok = refresh()
        elif force_refresh:
            raise NotLoggedIn("Access token rejected and no refresh token available.")
    return tok["access_token"]


def is_logged_in() -> bool:
    tok = _read_json(TOKEN_FILE)
    return bool(tok.get("access_token") or tok.get("refresh_token"))


def status() -> Dict[str, Any]:
    tok = _read_json(TOKEN_FILE)
    exp = tok.get("expires_at")
    return {
        "logged_in": is_logged_in(),
        "client_id": tok.get("client_id") or get_client_id(),
        "scope": tok.get("scope"),
        "has_refresh_token": bool(tok.get("refresh_token")),
        "access_expires_in_s": int(float(exp) - time.time()) if exp else None,
        "pending_login": PENDING_FILE.exists(),
    }
