"""Tests for self-healing: bounded HTTP reads, watchdog, transient-error retry, idempotency, supervisor."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mock_server import MockServer  # noqa: E402
from test_mcp_poller import AuthTmpMixin, ROOM, bot_turn_state  # noqa: E402

from bolsa_bot import auth, poller as pm  # noqa: E402
from bolsa_bot.httputil import sse_response_complete  # noqa: E402
from bolsa_bot.mcp_http import HttpMcpGameClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class TrickleServer:
    """Serves responses that never finish: SSE with periodic keep-alive comments, or a slow JSON dribble."""

    def __init__(self, mode="sse_keepalive"):
        self.mode = mode
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                msg = json.loads(self.rfile.read(n).decode() or "{}")
                try:
                    if outer.mode == "sse_keepalive":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        if msg.get("method") == "initialize":
                            res = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
                            self.wfile.write(("data: " + json.dumps(res) + "\n\n").encode())
                            return  # initialize completes normally (stream closes)
                        # never send the reply; keep the stream alive with comments
                        while True:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            time.sleep(0.2)
                    elif outer.mode == "sse_reply_then_hang":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        res = {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"content": [{"type": "text", "text": "{\"ok\": true}"}]}}
                        self.wfile.write(("data: " + json.dumps(res) + "\n\n").encode())
                        self.wfile.flush()
                        while True:  # stream stays open after the reply
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            time.sleep(0.2)
                    elif outer.mode == "dribble_json":
                        body = b'{"jsonrpc": "2.0", "id": 1, "result": {}}' + b" " * 200
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        for b in body:
                            self.wfile.write(bytes([b]))
                            self.wfile.flush()
                            time.sleep(0.2)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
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


class TestBoundedReads(unittest.TestCase):
    def _client(self, srv, **kw):
        return HttpMcpGameClient(url=srv.base + "/api/mcp", token_provider=lambda **k: "t", **kw)

    def test_sse_keepalive_without_reply_hits_total_deadline(self):
        srv = TrickleServer("sse_keepalive")
        srv.start()
        try:
            c = self._client(srv, timeout=5, deadline=1.5)
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                c.poll_action_items()
            self.assertLess(time.monotonic() - t0, 4.0)
        finally:
            srv.stop()

    def test_slow_dribble_json_hits_total_deadline(self):
        srv = TrickleServer("dribble_json")
        srv.start()
        try:
            c = self._client(srv, timeout=5, deadline=1.5)
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                c.call_tool("poll_action_items", {})
            self.assertLess(time.monotonic() - t0, 4.0)
        finally:
            srv.stop()

    def test_sse_reply_returns_without_waiting_for_stream_close(self):
        srv = TrickleServer("sse_reply_then_hang")
        srv.start()
        try:
            c = self._client(srv, timeout=5, deadline=10)
            t0 = time.monotonic()
            self.assertEqual(c.poll_action_items(), {"ok": True})
            self.assertLess(time.monotonic() - t0, 3.0)
        finally:
            srv.stop()

    def test_silent_server_hits_read_timeout(self):
        # Accept connections but never answer.
        ls = socket.socket()
        ls.bind(("127.0.0.1", 0))
        ls.listen(5)
        held = []

        def accept():
            while True:
                try:
                    conn, _ = ls.accept()
                    held.append(conn)
                except OSError:
                    return
        threading.Thread(target=accept, daemon=True).start()
        try:
            c = HttpMcpGameClient(url=f"http://127.0.0.1:{ls.getsockname()[1]}/api/mcp",
                                  token_provider=lambda **k: "t", timeout=1, deadline=5)
            t0 = time.monotonic()
            with self.assertRaises(Exception):
                c.poll_action_items()
            self.assertLess(time.monotonic() - t0, 3.0)
        finally:
            ls.close()
            for h in held:
                h.close()

    def test_sse_complete_detection(self):
        self.assertFalse(sse_response_complete(b'data: {"id": 3, "result": {}}\n', 3))  # event not finished
        self.assertTrue(sse_response_complete(b'data: {"id": 3, "result": {}}\n\n', 3))
        self.assertFalse(sse_response_complete(b'data: {"id": 2, "result": {}}\n\n', 3))
        self.assertFalse(sse_response_complete(b': keepalive\n\n', 3))


class PollerTmp(AuthTmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        auth._store_tokens("cid", {"access_token": "access-1", "refresh_token": "r", "expires_in": 3600})
        d = Path(self.tmp.name)
        self.rooms = d / "rooms.json"
        self.rooms.write_text(json.dumps({ROOM: "Saboteur"}))
        self.saved_logs = (pm.ACTIONS_LOG, pm.LOG_DIR, pm.POLLER_CONFIG)
        pm.LOG_DIR = d / "logs"
        pm.ACTIONS_LOG = d / "logs" / "actions.jsonl"
        pm.POLLER_CONFIG = d / "poller_config.json"
        self.acted = d / "acted.json"
        self.declared = d / "declared.json"

    def tearDown(self):
        pm.ACTIONS_LOG, pm.LOG_DIR, pm.POLLER_CONFIG = self.saved_logs
        super().tearDown()

    def make(self, client=None):
        c = client or HttpMcpGameClient(url=self.mock.base + "/api/mcp")
        return pm.Poller(client=c, rooms_path=self.rooms, acted_file=self.acted, declared_file=self.declared)


class TestTransientRetry(PollerTmp):
    def test_transient_poll_error_retries_quickly_not_idle(self):
        pm.POLLER_CONFIG.write_text(json.dumps({"interval_idle_s": 60, "interval_active_s": 10}))
        def boom(a):
            raise RuntimeError("The read operation timed out")
        self.mock.tool_handlers["poll_action_items"] = boom
        p = self.make()
        p.loop(max_cycles=1, sleep=lambda s: None)
        self.assertEqual(p.last_wait, 10)
        logs = [json.loads(l) for l in pm.ACTIONS_LOG.read_text().splitlines()]
        self.assertIn("The read operation timed out", logs[-1]["result"])
        self.assertTrue(logs[-1]["result"].startswith("poll error:"))

    def _turn_handlers(self, execute):
        m = self.mock
        m.tool_handlers["poll_action_items"] = lambda a: {"items": [{"roomId": ROOM}]}
        m.tool_handlers["get_room_state"] = lambda a: bot_turn_state(78)
        m.tool_handlers["get_room_events"] = lambda a: json.loads((DATA / "sample_crash_events.json").read_text())
        m.tool_handlers["declare_agent_identity"] = lambda a: {"ok": True}
        m.tool_handlers["execute_turn_plan"] = execute
        m.tool_handlers["post_room_chat"] = lambda a: {"ok": True}

    def test_failed_execution_is_retried_next_cycle(self):
        calls = []
        fail = {"on": True}
        def ex(a):
            calls.append(a)
            if fail["on"]:
                raise RuntimeError("The read operation timed out")
            return {"ok": True}
        self._turn_handlers(ex)
        p = self.make()
        p.run_once()
        self.assertEqual(len(calls), 1)
        fail["on"] = False
        p.run_once()  # retried because the failure was not recorded as acted
        self.assertEqual(len(calls), 2)
        p.run_once()  # success recorded -> idempotent now
        self.assertEqual(len(calls), 2)

    def test_restart_does_not_replay_completed_turn(self):
        calls = []
        def ex(a):
            calls.append(a)
            return {"ok": True}
        self._turn_handlers(ex)
        self.make().run_once()
        self.assertEqual(len(calls), 1)
        # "restart": a brand-new Poller reading the same acted.json
        self.make().run_once()
        self.assertEqual(len(calls), 1)
        # restart with acted.json lost: server state says revision moved on / not our turn -> nothing executed
        self.acted.unlink()
        s = bot_turn_state(79)
        s["snapshot"]["game"]["activePlayerId"] = "someone-else"
        s["isYourTurn"] = False
        self.mock.tool_handlers["get_room_state"] = lambda a: s
        self.make().run_once()
        self.assertEqual(len(calls), 1)

    def test_events_pagination_stops_without_progress(self):
        m = self.mock
        m.tool_handlers["poll_action_items"] = lambda a: {"items": []}
        m.tool_handlers["get_room_state"] = lambda a: bot_turn_state(78)
        m.tool_handlers["get_room_events"] = lambda a: [{"seq": i, "kind": "x"} for i in range(200)]
        p = self.make()
        t0 = time.monotonic()
        state, events = p._fetch(ROOM)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertLessEqual(len(m.tool_calls("get_room_events")), 3)


class TestWatchdog(unittest.TestCase):
    def test_stalled_cycle_detected_and_idle_sleep_tolerated(self):
        from bolsa_bot import httputil
        now = {"t": 1000.0}
        saved = httputil._last_progress
        httputil._last_progress = 0.0  # no HTTP progress recorded in this test
        self.addCleanup(setattr, httputil, "_last_progress", saved)
        hb = pm.Heartbeat(clock=lambda: now["t"])
        hb.cycle_done(60)  # idle wait is fine
        now["t"] += 110
        self.assertIsNone(hb.stalled(90, 90))
        now["t"] += 50
        self.assertIsNotNone(hb.stalled(90, 90))
        hb.cycle_start()
        now["t"] += 80
        self.assertIsNone(hb.stalled(90, 90))
        now["t"] += 20
        self.assertIn("no network progress", hb.stalled(90, 90))

    def test_watchdog_thread_exits_hung_process(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "actions.jsonl"
            code = f"""
import sys, time
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from bolsa_bot import poller as pm
pm.LOG_DIR = Path({d!r}); pm.ACTIONS_LOG = Path({str(log)!r})
pm.POLLER_CONFIG = Path({d!r}) / "cfg.json"
pm.POLLER_CONFIG.write_text('{{"watchdog_stall_s": 1}}')
class P: pass
p = P()
hb = pm.start_watchdog(p, check_every_s=0.1)
hb.cycle_start()
time.sleep(30)  # simulate a hung network call
"""
            t0 = time.monotonic()
            r = subprocess.run([sys.executable, "-c", code], timeout=20, capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertLess(time.monotonic() - t0, 10)
            entries = [json.loads(l) for l in log.read_text().splitlines()]
            self.assertEqual(entries[-1]["event"], "watchdog")


class TestSupervisor(unittest.TestCase):
    def test_supervisor_restarts_child_passes_env_and_stops(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            for f in ("supervise.sh", "start_poller.sh", "stop_poller.sh"):
                shutil.copy(ROOT / f, dd / f)
            shutil.copytree(ROOT / "bolsa_bot", dd / "bolsa_bot",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (dd / "secrets").mkdir()
            (dd / "secrets" / "token.json").write_text(json.dumps({
                "access_token": "test-access", "refresh_token": "test-refresh",
            }))
            # Fake poller: record env presence + pid, exit 1 (crash) so the supervisor restarts it.
            (dd / "run_bot.py").write_text(
                "import os, sys, time\n"
                "with open('runs.txt', 'a') as fh:\n"
                "    fh.write(f\"{os.getpid()} env={'set' if os.environ.get('STONKS_TEST_ENV') else 'missing'}\\n\")\n"
                "time.sleep(0.5)\n"
                "sys.exit(1)\n")
            env = dict(os.environ, STONKS_TEST_ENV="x")
            out = subprocess.run(["./start_poller.sh"], cwd=dd, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(out.returncode, 0, out.stderr)
            try:
                deadline = time.monotonic() + 20
                runs = []
                while time.monotonic() < deadline:
                    if (dd / "runs.txt").exists():
                        runs = (dd / "runs.txt").read_text().splitlines()
                        if len(runs) >= 2:
                            break
                    time.sleep(0.5)
                self.assertGreaterEqual(len(runs), 2, "supervisor did not restart the crashed child")
                self.assertTrue(all("env=set" in r for r in runs), runs)
                self.assertTrue((dd / "state" / "supervisor.pid").exists())
                child_pids = [int(r.split()[0]) for r in runs]
            finally:
                stop = subprocess.run(["./stop_poller.sh"], cwd=dd, capture_output=True, text=True, timeout=30)
            self.assertIn("stopped", stop.stdout)
            time.sleep(1)
            self.assertFalse((dd / "state" / "supervisor.pid").exists())
            self.assertFalse((dd / "state" / "poller.pid").exists())
            n = len((dd / "runs.txt").read_text().splitlines())
            time.sleep(4)
            self.assertEqual(len((dd / "runs.txt").read_text().splitlines()), n, "child restarted after stop")
            for pid in child_pids:
                self.assertFalse(Path(f"/proc/{pid}").exists(), f"child {pid} still alive")

    def test_stop_kills_legacy_unsupervised_poller_only_if_ours(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            shutil.copy(ROOT / "stop_poller.sh", dd / "stop_poller.sh")
            (dd / "state").mkdir()
            fake = dd / "run_bot.py"
            fake.write_text("import time\ntime.sleep(60)\n")
            proc = subprocess.Popen([sys.executable, str(fake), "poll"])
            try:
                (dd / "state" / "poller.pid").write_text(str(proc.pid))
                subprocess.run(["./stop_poller.sh"], cwd=dd, capture_output=True, text=True, timeout=20)
                self.assertIsNotNone(proc.wait(timeout=10))
            finally:
                if proc.poll() is None:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
