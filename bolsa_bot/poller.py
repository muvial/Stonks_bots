"""Polling loop: act only in rooms assigned in rooms.json, using the script's own OAuth grant."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import auth
from .decide import decide_raw
from .mcp_http import HttpMcpGameClient, McpError, RateLimited
from .profiles import load_profile, load_rooms

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
LOG_DIR = ROOT / "logs"
ACTED_FILE = STATE_DIR / "acted.json"
DECLARED_FILE = STATE_DIR / "declared_identities.json"
ACTIONS_LOG = LOG_DIR / "actions.jsonl"
POLLER_CONFIG = ROOT / "poller_config.json"

DEFAULTS = {
    "interval_active_s": 10,
    "interval_idle_s": 60,
    "interval_no_rooms_s": 120,
    "active_recent_move_s": 600,
    "rate_limit_base_s": 30,
    "rate_limit_max_s": 900,
    "rate_limit_factor": 2,
    "max_acted_entries": 5000,
    "interval_s": 120,
    # After a transient error (timeout, network, bad JSON...) retry soon instead of
    # dropping to the idle interval.
    "interval_error_s": 10,
    # Watchdog: exit if a poll cycle has been running longer than this...
    "watchdog_stall_s": 90,
    # ...or if no cycle has finished for (planned wait + this grace).
    "watchdog_grace_s": 90,
    "max_event_pages": 25,
}



def _snapshot(state):
    return state.get("snapshot", state) if isinstance(state, dict) else {}


def classify_room(state, now_s, recent_window_s):
    """Return 'active', 'idle', 'paused' or 'finished' for an assigned room."""
    snap = _snapshot(state)
    game = snap.get("game") or {}
    status = str(snap.get("status", ""))
    if status in ("finished", "closed", "completed") or game.get("result"):
        return "finished"
    if status in ("lobby", "waiting"):
        return "idle"
    clock = str((snap.get("turnClock") or {}).get("status", ""))
    paused = "paused" in clock or "off_hours" in status or "paused" in status
    viewer = game.get("viewerId")
    our_turn = bool(state.get("isYourTurn")) or (viewer is not None and (
        game.get("activePlayerId") == viewer or viewer in (game.get("requiredActors") or [])))
    if bool(state.get("mustSettleCrashes")):
        our_turn = True
    if paused:
        return "paused"
    if our_turn:
        return "active"
    last_ms = None
    for ev in snap.get("recentEvents") or []:
        if ev.get("kind") == "chat":
            continue
        t = ev.get("atMs")
        if isinstance(t, (int, float)):
            last_ms = t if last_ms is None else max(last_ms, t)
    if last_ms is None:
        last_ms = snap.get("updatedAt")
    if isinstance(last_ms, (int, float)) and now_s - last_ms / 1000.0 <= recent_window_s:
        return "active"
    return "idle"


def poller_config() -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if POLLER_CONFIG.exists():
        cfg.update(json.loads(POLLER_CONFIG.read_text() or "{}"))
    return cfg


def _load(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text() or "null") or default
    except json.JSONDecodeError:
        return default


def _save(path: Path, data) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def log_action(entry: Dict[str, Any]) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    entry = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), **entry}
    with ACTIONS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def extract_action_items(res: Any) -> List[Dict[str, Any]]:
    if isinstance(res, list):
        items = res
    elif isinstance(res, dict):
        items = None
        for key in ("items", "actionItems", "action_items", "rooms", "data"):
            if isinstance(res.get(key), list):
                items = res[key]
                break
        items = items or []
    else:
        items = []
    out = []
    for it in items:
        if isinstance(it, str):
            out.append({"roomId": it})
        elif isinstance(it, dict):
            rid = it.get("roomId") or it.get("room_id") or (it.get("room") or {}).get("roomId") if isinstance(it.get("room"), dict) else it.get("roomId") or it.get("room_id")
            if rid:
                out.append({**it, "roomId": rid})
    return out


def _events_list(res: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(res, list):
        return res
    if isinstance(res, dict):
        for key in ("events", "items"):
            if isinstance(res.get(key), list):
                return res[key]
    return None


def viewer_nw_rank(state: Dict[str, Any]) -> Dict[str, Any]:
    try:
        players = state.get("players") or []
        ranked = sorted(players, key=lambda p: -int(p.get("netWorth", 0)))
        for i, p in enumerate(ranked, 1):
            if p.get("isViewer"):
                return {"netWorthAfter": int(p.get("netWorth", 0)), "rankAfter": i}
    except Exception:
        pass
    return {}


class Poller:
    def __init__(self, client: Optional[HttpMcpGameClient] = None, rooms_path: Optional[Path] = None,
                 acted_file: Path = ACTED_FILE, declared_file: Path = DECLARED_FILE):
        self.client = client or HttpMcpGameClient()
        self.rooms_path = rooms_path
        self.acted_file = acted_file
        self.declared_file = declared_file

    def rooms(self) -> Dict[str, str]:
        return load_rooms(self.rooms_path) if self.rooms_path else load_rooms()

    def _declare(self, profile: str, identity: Dict[str, str]) -> None:
        declared = _load(self.declared_file, {})
        if declared.get(profile) == identity:
            return
        self.client.declare_agent_identity(identity)
        declared[profile] = identity
        _save(self.declared_file, declared)

    def _fetch(self, room_id: str):
        state = self.client.get_room_state(room_id)
        events = None
        try:
            events = _events_list(self.client.get_room_events(room_id, 0, 200))
            # events are paginated from the start; fetch forward if the log is long
            if events and len(events) >= 200:
                all_ev = list(events)
                pages = 1
                max_pages = int(poller_config().get("max_event_pages", 25))
                while pages < max_pages:
                    more = _events_list(self.client.get_room_events(room_id, all_ev[-1].get("seq", 0), 200)) or []
                    pages += 1
                    if not more:
                        break
                    prev_last = all_ev[-1].get("seq", 0)
                    all_ev.extend(more)
                    if len(more) < 200 or all_ev[-1].get("seq", 0) <= prev_last:
                        break  # done, or the server ignored afterSeq (no progress)
                events = all_ev
        except Exception:
            events = None
        return state, events

    def _execute(self, decision: Dict[str, Any]) -> Any:
        action = decision.get("action")
        if action == "turn":
            payload = {"roomId": decision["roomId"], "expectedRevision": decision["expectedRevision"],
                       "planId": str(uuid.uuid4()), **decision["plan"]}
            return self.client.execute_turn_plan(payload)
        if action == "end-turn":
            payload = {"roomId": decision["roomId"], "expectedRevision": decision["expectedRevision"],
                       "planId": str(uuid.uuid4()), **decision["plan"]}
            return self.client.execute_turn_plan(payload)
        if action == "settle-crashes":
            return self.client.execute_command(decision["command"])
        return None

    def process_room(self, room_id: str, profile: str) -> Optional[Dict[str, Any]]:
        acted = _load(self.acted_file, {})
        state, events = self._fetch(room_id)
        decision = decide_raw(state, profile=profile, events=events)
        if not decision.get("assigned") or decision.get("action") in (None, "none"):
            return None
        key = f"{room_id}:{decision['expectedRevision']}:{decision['action']}"
        if key in acted:
            return None

        cfg = load_profile(profile)
        identity = dict(cfg.agent_identity)
        self.client.set_identity(identity)
        self._declare(profile, identity)

        result: Any
        error: Optional[str] = None
        try:
            result = self._execute(decision)
        except McpError as exc:
            if exc.is_revision_conflict:
                # refetch and retry once with the fresh revision
                state, events = self._fetch(room_id)
                decision = decide_raw(state, profile=profile, events=events)
                if decision.get("action") in (None, "none"):
                    return None
                key = f"{room_id}:{decision['expectedRevision']}:{decision['action']}"
                if key in acted:
                    return None
                try:
                    result = self._execute(decision)
                except Exception as exc2:
                    result, error = None, str(exc2)[:500]
            else:
                result, error = None, str(exc)[:500]
        except Exception as exc:
            result, error = None, str(exc)[:500]

        # Only remember successful executions. A transient failure (timeout, network) is
        # retried next cycle; if the failed-looking request actually went through, the
        # refetched state has a newer revision / is no longer our turn, and a stale
        # expectedRevision is rejected by the server, so the turn is never played twice.
        if error is None:
            acted[key] = time.time()
        if len(acted) > poller_config()["max_acted_entries"]:
            for k in sorted(acted, key=acted.get)[: len(acted) // 2]:
                acted.pop(k, None)
        _save(self.acted_file, acted)

        chat_result = None
        if error is None and decision.get("chat"):
            try:
                chat_result = self.client.post_room_chat(room_id, decision["chat"], identity)
            except Exception as exc:
                chat_result = {"error": str(exc)[:300]}

        after = {}
        if error is None:
            try:
                after = viewer_nw_rank(self.client.get_room_state(room_id))
            except Exception:
                after = {}
        entry = {
            "roomId": room_id,
            "profile": profile,
            "revision": decision.get("expectedRevision"),
            "action": decision.get("action"),
            "summary": decision.get("summary"),
            "chat": decision.get("chat"),
            "ok": error is None,
            "result": error if error else _short(result),
            **({"chatResult": _short(chat_result)} if chat_result is not None else {}),
            **after,
        }
        log_action(entry)
        return entry

    def run_once(self) -> List[Dict[str, Any]]:
        """One cycle. Sets self.last_states = {roomId: state or None} for assigned rooms."""
        self.last_states: Dict[str, Any] = {}
        rooms = self.rooms()
        if not rooms:
            return []
        items = extract_action_items(self.client.poll_action_items())
        done = []
        seen = set()
        for it in items:
            rid = it["roomId"]
            if rid not in rooms or rid in seen:
                continue  # unassigned rooms are ignored entirely
            seen.add(rid)
            try:
                entry = self.process_room(rid, rooms[rid])
                if entry:
                    done.append(entry)
            except RateLimited:
                raise
            except Exception as exc:
                log_action({"roomId": rid, "profile": rooms[rid], "ok": False, "result": f"error: {str(exc)[:400]}"})
        # Activity check for assigned rooms (read-only state fetch).
        for rid in rooms:
            try:
                self.last_states[rid] = self.client.get_room_state(rid)
            except RateLimited:
                raise
            except Exception:
                self.last_states[rid] = None
                continue
            # Auto-stop: once a game is over, take the room off the bot.
            try:
                if classify_room(self.last_states[rid], time.time(), 0.0) == "finished":
                    from .profiles import unassign_room
                    unassign_room(rid, self.rooms_path) if self.rooms_path else unassign_room(rid)
                    self.last_states.pop(rid, None)
                    log_action({"roomId": rid, "profile": rooms[rid], "ok": True,
                                "event": "auto_unassign", "result": "game finished; room unassigned"})
            except Exception as exc:
                log_action({"roomId": rid, "ok": False, "event": "auto_unassign", "result": f"error: {str(exc)[:200]}"})
        return done

    def next_interval(self, now_s: Optional[float] = None) -> float:
        cfg = poller_config()
        rooms = self.rooms()
        if not rooms:
            return float(cfg["interval_no_rooms_s"])
        now_s = time.time() if now_s is None else now_s
        states = getattr(self, "last_states", {})
        classes = []
        for rid in rooms:
            st = states.get(rid)
            classes.append("idle" if st is None else classify_room(st, now_s, float(cfg["active_recent_move_s"])))
        self.last_classes = dict(zip(rooms, classes))
        if "active" in classes:
            return float(cfg["interval_active_s"])
        return float(cfg["interval_idle_s"])

    def loop(self, interval: Optional[float] = None, max_cycles: Optional[int] = None,
             sleep=time.sleep) -> None:
        """Adaptive loop. A fixed interval (CLI --interval) disables adaptation."""
        cycles = 0
        while True:
            hb = getattr(self, "heartbeat", None)
            if hb is not None:
                hb.cycle_start()
            try:
                self.run_once()
                self.rl_hits = 0
                wait = float(interval) if interval else self.next_interval()
            except auth.NotLoggedIn:
                raise
            except RateLimited as exc:
                cfg = poller_config()
                self.rl_hits = getattr(self, "rl_hits", 0) + 1
                rl_hits = self.rl_hits
                backoff = float(cfg["rate_limit_base_s"]) * (float(cfg["rate_limit_factor"]) ** (rl_hits - 1))
                if exc.retry_after is not None:
                    wait = max(backoff, float(exc.retry_after))
                else:
                    wait = min(backoff, float(cfg["rate_limit_max_s"]))
                log_action({"ok": False, "event": "rate_limited", "status": exc.status,
                            "retryAfter": exc.retry_after, "consecutive": rl_hits, "backoff_s": wait,
                            "result": "rate limited; backing off"})
            except Exception as exc:
                log_action({"ok": False, "result": f"poll error: {str(exc)[:400]}"})
                # Transient error: retry on the next (short) cycle, never fall back to idle.
                wait = float(interval) if interval else float(poller_config().get("interval_error_s", 10))
            cycles += 1
            hb = getattr(self, "heartbeat", None)
            if hb is not None:
                hb.cycle_done(wait)
            if max_cycles is not None and cycles >= max_cycles:
                self.last_wait = wait
                return
            sleep(wait)


class Heartbeat:
    """Shared state between the poll loop and the watchdog thread (monotonic clock)."""

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.lock = threading.Lock()
        now = clock()
        self.in_cycle = False
        self.cycle_started = now
        self.last_done = now
        self.next_wait = 0.0

    def cycle_start(self) -> None:
        with self.lock:
            self.in_cycle = True
            self.cycle_started = self.clock()

    def cycle_done(self, next_wait: float) -> None:
        with self.lock:
            self.in_cycle = False
            self.last_done = self.clock()
            try:
                self.next_wait = max(0.0, float(next_wait))
            except (TypeError, ValueError):
                self.next_wait = 0.0

    def stalled(self, stall_s: float, grace_s: float):
        """Return a reason string if the loop looks hung, else None."""
        with self.lock:
            now = self.clock()
            if self.in_cycle:
                from .httputil import last_progress
                since = max(self.cycle_started, last_progress())
                age = now - since
                if age > stall_s:
                    return f"poll cycle made no network progress for {age:.0f}s (limit {stall_s:.0f}s)"
                return None
            limit = self.next_wait + grace_s
            age = now - self.last_done
            if age > limit:
                return f"no poll cycle finished for {age:.0f}s (planned wait {self.next_wait:.0f}s + grace {grace_s:.0f}s)"
            return None


def start_watchdog(poller: "Poller", check_every_s: float = 5.0, exit_fn=None) -> Heartbeat:
    """Daemon thread: if the poll loop stops making progress, log and hard-exit so the
    supervisor restarts the process. Uses os._exit because the main thread may be stuck
    in a blocking syscall that ignores ordinary exceptions."""
    hb = Heartbeat()
    poller.heartbeat = hb
    exit_fn = exit_fn or (lambda code: os._exit(code))

    def run() -> None:
        while True:
            time.sleep(check_every_s)
            try:
                cfg = poller_config()
                stall = float(cfg.get("watchdog_stall_s", 90))
                grace = float(cfg.get("watchdog_grace_s", 90))
                reason = hb.stalled(stall, grace)
            except Exception:
                reason = None
            if reason:
                try:
                    log_action({"ok": False, "event": "watchdog", "result": f"watchdog: {reason}; exiting for restart"})
                except Exception:
                    pass
                try:
                    print(f"watchdog: {reason}; exiting for restart", flush=True)
                except Exception:
                    pass
                exit_fn(1)
                return

    t = threading.Thread(target=run, name="poller-watchdog", daemon=True)
    t.start()
    return hb


def _short(x: Any) -> Any:
    s = json.dumps(x, default=str)
    return x if len(s) <= 1500 else s[:1500] + "..."
