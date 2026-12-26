"""Tests for adaptive polling intervals and rate-limit backoff."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mock_server import MockServer  # noqa: E402

from bolsa_bot import auth, poller as pm  # noqa: E402
from bolsa_bot.mcp_http import HttpMcpGameClient, RateLimited, parse_retry_after  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
ROOM = "sample-room-active"
VIEWER = "player-bot"


def base_state():
    s = json.loads((DATA / "sample_active_state.json").read_text())
    snap = s["snapshot"]
    snap["status"] = "active"
    snap["turnClock"]["status"] = "running"
    snap["game"]["activePlayerId"] = "player-rival"
    s["isYourTurn"] = False
    return s


class TestClassify(unittest.TestCase):
    def test_finished(self):
        s = json.loads((DATA / "sample_alpha_state.json").read_text())
        self.assertEqual(pm.classify_room(s, time.time(), 600), "finished")

    def test_paused(self):
        s = json.loads((DATA / "sample_crash_state.json").read_text())  # paused_off_hours
        self.assertEqual(pm.classify_room(s, time.time(), 600), "paused")

    def test_recent_move_active_then_idle(self):
        s = base_state()
        last = max(e["atMs"] for e in s["snapshot"]["recentEvents"] if e["kind"] != "chat") / 1000
        self.assertNotEqual(s["snapshot"]["game"]["activePlayerId"], VIEWER)
        self.assertEqual(pm.classify_room(s, last + 60, 600), "active")
        self.assertEqual(pm.classify_room(s, last + 3600, 600), "idle")

    def test_our_turn_is_active_even_if_quiet(self):
        s = base_state()
        s["snapshot"]["game"]["activePlayerId"] = VIEWER
        s["isYourTurn"] = True
        self.assertEqual(pm.classify_room(s, time.time() + 10**6, 600), "active")


class AdaptiveBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.saved_auth = (auth.SECRETS_DIR, auth.TOKEN_FILE, auth.PENDING_FILE)
        auth.SECRETS_DIR = d / "secrets"
        auth.TOKEN_FILE = auth.SECRETS_DIR / "token.json"
        auth.PENDING_FILE = auth.SECRETS_DIR / "pending.json"
        auth._store_tokens("cid", {"access_token": "access-1", "refresh_token": "r", "expires_in": 3600})
        self.saved = (pm.ACTIONS_LOG, pm.LOG_DIR, pm.POLLER_CONFIG)
        pm.LOG_DIR = d / "logs"
        pm.ACTIONS_LOG = d / "logs" / "actions.jsonl"
        pm.POLLER_CONFIG = d / "poller_config.json"
        self.rooms = d / "rooms.json"
        self.rooms.write_text(json.dumps({ROOM: "Aggro"}))
        self.mock = MockServer()
        self.mock.start()
        self.state = base_state()
        self.mock.tool_handlers["poll_action_items"] = lambda a: {"items": []}
        self.mock.tool_handlers["get_room_state"] = lambda a: self.state
        self.mock.tool_handlers["get_room_events"] = lambda a: []
        self.d = d

    def tearDown(self):
        self.mock.stop()
        auth.SECRETS_DIR, auth.TOKEN_FILE, auth.PENDING_FILE = self.saved_auth
        pm.ACTIONS_LOG, pm.LOG_DIR, pm.POLLER_CONFIG = self.saved
        self.tmp.cleanup()

    def poller(self):
        c = HttpMcpGameClient(url=self.mock.base + "/api/mcp")
        return pm.Poller(client=c, rooms_path=self.rooms, acted_file=self.d / "acted.json", declared_file=self.d / "decl.json")

    def waits(self, p, n):
        out = []
        for _ in range(n):
            p.loop(max_cycles=1, sleep=lambda s: None)
            out.append(p.last_wait)
        return out


class TestAdaptive(AdaptiveBase):
    def test_intervals(self):
        p = self.poller()
        # recent move -> active -> 10s
        last = max(e["atMs"] for e in self.state["snapshot"]["recentEvents"] if e["kind"] != "chat")
        self.state["snapshot"]["recentEvents"] = [e for e in self.state["snapshot"]["recentEvents"]]
        # shift "now": emulate by moving event timestamps to now
        now_ms = int(time.time() * 1000)
        for e in self.state["snapshot"]["recentEvents"]:
            e["atMs"] = now_ms - 5000
        self.assertEqual(self.waits(p, 1), [10])
        # idle: old events, not our turn
        for e in self.state["snapshot"]["recentEvents"]:
            e["atMs"] = now_ms - 3600_000
        self.state["snapshot"]["updatedAt"] = now_ms - 3600_000
        self.assertEqual(self.waits(p, 1), [60])
        # paused
        self.state["snapshot"]["turnClock"]["status"] = "paused_off_hours"
        self.assertEqual(self.waits(p, 1), [60])
        # no rooms assigned -> 120 and no API calls
        self.rooms.write_text("{}")
        before = len(self.mock.calls)
        self.assertEqual(self.waits(p, 1), [120])
        self.assertEqual(len(self.mock.calls), before)

    def test_config_override(self):
        pm.POLLER_CONFIG.write_text(json.dumps({"interval_idle_s": 45, "interval_no_rooms_s": 200}))
        self.rooms.write_text("{}")
        self.assertEqual(self.waits(self.poller(), 1), [200])

    def test_rate_limit_backoff_exponential_and_logged(self):
        p = self.poller()
        orig = self.mock.tool_handlers["poll_action_items"]
        def limited(a):
            raise RuntimeError("429")
        # simulate 429 at HTTP level by making the mock return 429: patch handler via status
        self.mock.rate_limit = 3
        self.mock.retry_after = "7"
        waits = self.waits(p, 3)
        # base 30 doubling: 30, 60, 120, each at least Retry-After 7
        self.assertEqual(waits, [30, 60, 120])
        logs = [json.loads(l) for l in pm.ACTIONS_LOG.read_text().splitlines()]
        self.assertEqual([l["event"] for l in logs], ["rate_limited"] * 3)
        self.assertEqual(logs[0]["retryAfter"], 7)
        # recovery resets the counter
        self.mock.rate_limit = 0
        self.rooms.write_text("{}")
        self.assertEqual(self.waits(p, 1), [120])

    def test_retry_after_larger_than_backoff_wins(self):
        p = self.poller()
        self.mock.rate_limit = 1
        self.mock.retry_after = "500"
        self.assertEqual(self.waits(p, 1), [500])

    def test_parse_retry_after(self):
        self.assertEqual(parse_retry_after("12"), 12.0)
        self.assertIsNone(parse_retry_after(None))
        self.assertIsNone(parse_retry_after("garbage"))


if __name__ == "__main__":
    unittest.main()
