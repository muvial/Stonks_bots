"""Tests for OAuth helpers, the MCP HTTP client and the poller, against a local mock server."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
import unittest
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mock_server import MockServer  # noqa: E402

from bolsa_bot import auth  # noqa: E402
from bolsa_bot.mcp_http import HttpMcpGameClient, McpError  # noqa: E402
from bolsa_bot import poller as poller_mod  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
VIEWER = "player-bot"
ROOM = "sample-room-active"


def bot_turn_state(revision=12):
    s = json.loads((DATA / "sample_active_state.json").read_text())
    g = s["snapshot"]["game"]
    s["snapshot"]["status"] = "active"
    s["snapshot"]["revision"] = revision
    g["activePlayerId"] = VIEWER
    for p in g["players"]:
        if p["id"] == VIEWER:
            p.update(eliminated=False, handSize=7, cash="0")
            p["holdings"]["slot-c"] = "23"
    g["prices"] = {"slot-a": 1300, "slot-b": 1300, "slot-c": 200, "slot-d": 700}
    g["hand"] = [{"id": c, "companyId": c.split(":")[0], "kind": c.split(":")[1]} for c in
                 ["slot-a:A:1", "slot-a:C:3", "slot-c:C:2", "slot-c:E:2", "slot-c:D:4", "slot-c:D:3", "slot-b:D:2"]]
    return s


class AuthTmpMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.saved = (auth.SECRETS_DIR, auth.TOKEN_FILE, auth.PENDING_FILE, auth.TOKEN_URL, auth.REGISTER_URL)
        auth.SECRETS_DIR = d / "secrets"
        auth.TOKEN_FILE = auth.SECRETS_DIR / "token.json"
        auth.PENDING_FILE = auth.SECRETS_DIR / "pending_login.json"
        self.mock = MockServer()
        self.mock.start()
        auth.TOKEN_URL = self.mock.base + "/api/oauth/token"
        auth.REGISTER_URL = self.mock.base + "/api/oauth/register"

    def tearDown(self):
        self.mock.stop()
        auth.SECRETS_DIR, auth.TOKEN_FILE, auth.PENDING_FILE, auth.TOKEN_URL, auth.REGISTER_URL = self.saved
        self.tmp.cleanup()


class TestAuth(AuthTmpMixin, unittest.TestCase):
    def test_pkce_url_and_code_exchange(self):
        import base64, hashlib
        info = auth.start_login()
        q = urllib.parse.parse_qs(urllib.parse.urlparse(info["authorize_url"]).query)
        self.assertEqual(q["code_challenge_method"], ["S256"])
        self.assertEqual(q["redirect_uri"], ["http://127.0.0.1:8765/callback"])
        self.assertEqual(q["scope"], ["rooms:read game:read game:write chat:write rooms:write"])
        pend = json.loads(auth.PENDING_FILE.read_text())
        chal = base64.urlsafe_b64encode(hashlib.sha256(pend["code_verifier"].encode()).digest()).rstrip(b"=").decode()
        self.assertEqual(q["code_challenge"], [chal])
        self.assertEqual(stat.S_IMODE(auth.PENDING_FILE.stat().st_mode), 0o600)

        with self.assertRaises(auth.AuthError):
            auth.exchange_code("http://127.0.0.1:8765/callback?code=abc&state=WRONG")

        st = auth.exchange_code(f"http://127.0.0.1:8765/callback?code=abc&state={pend['state']}")
        self.assertTrue(st["logged_in"])
        req = self.mock.token_requests[-1]
        self.assertEqual(req["grant_type"], "authorization_code")
        self.assertEqual(req["code_verifier"], pend["code_verifier"])
        self.assertEqual(stat.S_IMODE(auth.TOKEN_FILE.stat().st_mode), 0o600)
        self.assertFalse(auth.PENDING_FILE.exists())
        stored = json.loads(auth.TOKEN_FILE.read_text())
        self.assertEqual(stored["client_id"], "test-client-1")
        self.assertEqual(self.mock.register_count, 1)
        self.assertEqual(self.mock.register_requests[0]["client_name"], "Stonks Bots")

    def test_reuses_registered_client_id(self):
        first = auth.ensure_client_id()
        second = auth.ensure_client_id()
        self.assertEqual(first, second)
        self.assertEqual(self.mock.register_count, 1)
        stored = json.loads(auth.TOKEN_FILE.read_text())
        self.assertEqual(stored["client_id"], first)

    def test_refresh_on_expiry(self):
        auth._store_tokens("cid", {"access_token": "old", "refresh_token": "r", "expires_in": -10})
        tok = auth.get_access_token()
        self.assertNotEqual(tok, "old")
        self.assertEqual(self.mock.refresh_count, 1)

    def test_not_logged_in(self):
        with self.assertRaises(auth.NotLoggedIn):
            auth.get_access_token()


class TestMcpClient(AuthTmpMixin, unittest.TestCase):
    def client(self):
        return HttpMcpGameClient(url=self.mock.base + "/api/mcp",
                                 agent_identity={"model": "bolsa-bot-aggro", "harness": "grok-bot", "skillTag": "aggro"})

    def test_initialize_session_and_parse_text_and_sse(self):
        auth._store_tokens("cid", {"access_token": "access-1", "refresh_token": "r", "expires_in": 3600})
        self.mock.tool_handlers["get_room_state"] = lambda a: {"snapshot": {"roomId": a["roomId"]}}
        c = self.client()
        out = c.get_room_state("r1")
        self.assertEqual(out, {"snapshot": {"roomId": "r1"}})
        self.assertEqual(c.session_id, "sess-1")
        call = self.mock.tool_calls("get_room_state")[0]["headers"]
        self.assertEqual(call.get("Mcp-Session-Id"), "sess-1")
        self.assertEqual(call.get("X-Lb-Agent-Model") or call.get("X-LB-Agent-Model"), "bolsa-bot-aggro")
        self.mock.sse = True
        self.assertEqual(c.get_room_state("r2"), {"snapshot": {"roomId": "r2"}})

    def test_401_triggers_refresh_and_retry(self):
        auth._store_tokens("cid", {"access_token": "expired-unknown", "refresh_token": "r", "expires_in": 3600})
        self.mock.tool_handlers["poll_action_items"] = lambda a: {"items": []}
        c = self.client()
        self.assertEqual(c.poll_action_items(), {"items": []})
        self.assertEqual(self.mock.refresh_count, 1)

    def test_tool_error(self):
        auth._store_tokens("cid", {"access_token": "access-1", "refresh_token": "r", "expires_in": 3600})
        def boom(a):
            raise RuntimeError("REVISION_CONFLICT expected 5")
        self.mock.tool_handlers["execute_turn_plan"] = boom
        with self.assertRaises(McpError) as cm:
            self.client().execute_turn_plan({"roomId": "x"})
        self.assertTrue(cm.exception.is_revision_conflict)


class TestPoller(AuthTmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        auth._store_tokens("cid", {"access_token": "access-1", "refresh_token": "r", "expires_in": 3600})
        d = Path(self.tmp.name)
        self.rooms = d / "rooms.json"
        self.rooms.write_text(json.dumps({ROOM: "Saboteur"}))
        self.saved_logs = (poller_mod.ACTIONS_LOG, poller_mod.LOG_DIR)
        poller_mod.LOG_DIR = d / "logs"
        poller_mod.ACTIONS_LOG = d / "logs" / "actions.jsonl"
        self.acted = d / "acted.json"
        self.declared = d / "declared.json"
        self.revision = 12
        self.executed = []
        self.conflict_once = False
        m = self.mock
        m.tool_handlers["poll_action_items"] = lambda a: {"items": [{"roomId": ROOM}, {"roomId": "unassigned-room"}]}
        m.tool_handlers["get_room_state"] = lambda a: bot_turn_state(self.revision) if a["roomId"] == ROOM else (_ for _ in ()).throw(AssertionError("fetched unassigned room"))
        m.tool_handlers["get_room_events"] = lambda a: json.loads((DATA / "sample_crash_events.json").read_text())
        m.tool_handlers["declare_agent_identity"] = lambda a: {"ok": True}
        def ex(a):
            if self.conflict_once:
                self.conflict_once = False
                self.revision += 1
                raise RuntimeError("REVISION_CONFLICT: stale revision")
            self.executed.append(a)
            return {"ok": True}
        m.tool_handlers["execute_turn_plan"] = ex
        m.tool_handlers["execute_command"] = ex
        m.tool_handlers["post_room_chat"] = lambda a: {"ok": True}

    def tearDown(self):
        poller_mod.ACTIONS_LOG, poller_mod.LOG_DIR = self.saved_logs
        super().tearDown()

    def make(self):
        c = HttpMcpGameClient(url=self.mock.base + "/api/mcp")
        return poller_mod.Poller(client=c, rooms_path=self.rooms, acted_file=self.acted, declared_file=self.declared)

    def test_acts_only_in_assigned_room_and_is_idempotent(self):
        p = self.make()
        done = p.run_once()
        self.assertEqual(len(done), 1)
        self.assertEqual(len(self.executed), 1)
        ex = self.executed[0]
        self.assertEqual(ex["roomId"], ROOM)
        self.assertEqual(ex["expectedRevision"], 12)
        self.assertEqual(ex["agentIdentity"]["model"], "bolsa-bot-saboteur")
        self.assertTrue(ex["endTurn"])
        decl = self.mock.tool_calls("declare_agent_identity")
        self.assertEqual(len(decl), 1)
        self.assertEqual(decl[0]["msg"]["params"]["arguments"]["skillTag"], "saboteur")
        # second cycle: same revision -> no second action
        self.assertEqual(p.run_once(), [])
        self.assertEqual(len(self.executed), 1)
        self.assertEqual(len(self.mock.tool_calls("declare_agent_identity")), 1)
        # unassigned room never fetched
        fetched = {c["msg"]["params"]["arguments"].get("roomId") for c in self.mock.tool_calls("get_room_state")}
        self.assertEqual(fetched, {ROOM})
        logs = poller_mod.ACTIONS_LOG.read_text().strip().splitlines()
        self.assertEqual(len(logs), 1)
        self.assertTrue(json.loads(logs[0])["ok"])

    def test_revision_conflict_retries_once(self):
        self.conflict_once = True
        p = self.make()
        done = p.run_once()
        self.assertEqual(len(done), 1)
        self.assertTrue(done[0]["ok"])
        self.assertEqual(len(self.executed), 1)
        self.assertEqual(self.executed[0]["expectedRevision"], 13)

    def test_no_assigned_rooms_does_nothing(self):
        self.rooms.write_text("{}")
        self.assertEqual(self.make().run_once(), [])
        self.assertEqual(self.mock.tool_calls("poll_action_items"), [])


if __name__ == "__main__":
    unittest.main()
