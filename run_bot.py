#!/usr/bin/env python3
"""
CLI for the deterministic La Bolsa strategy profiles (Aggro, Saboteur).

The profiles play on the logged-in La Bolsa account, only in rooms assigned in rooms.json.
Offline commands read files and print JSON. Login, poll, and status talk to the game
with the local OAuth grant in secrets/token.json.

Commands:
  python3 run_bot.py decide --state <raw get_room_state file> [--profile X] [--events <file>]
  python3 run_bot.py assign <roomId> <Profile>
  python3 run_bot.py unassign <roomId>
  python3 run_bot.py rooms
  python3 run_bot.py profiles
  python3 run_bot.py backtest [--profile X | --compare]

Legacy: python3 run_bot.py --mode backtest|dry-run ... still works.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import sys
from pathlib import Path

from bolsa_bot.backtest import compare_profiles, run_default_backtests
from bolsa_bot.decide import decide
from bolsa_bot.engine import DecisionEngine
from bolsa_bot.models import parse_room_state
from bolsa_bot.profiles import (
    ROOMS_FILE,
    assign_room,
    list_profiles,
    load_profile,
    load_rooms,
    unassign_room,
)
from bolsa_bot.decide import load_raw_state

ROOT = Path(__file__).resolve().parent


def _print_backtest(reports) -> None:
    for rep in reports:
        print(f"=== [{rep.get('profile', 'Aggro')}] {rep['room']} ({rep['room_id']}) ===")
        print(
            f"Replay exact match: {rep['replay_exact_match']} | Starting cash: {rep['starting_cash']:,} | Turns: {rep['turns_analyzed']}"
        )
        for t in rep["turns"]:
            a, b = t["actual"], t["bot"]
            print(f"  Turn {t['turn']:2d} | Prices: {t['prices_before']}")
            print(
                f"    Actual play: pre=[{a['pre_trades']}] card={a['card']}->{a['target']} post=[{a['post_trades']}] "
                f"| NW={a['end_nw']:,} cash={a['end_cash']:,} hold={a['end_holdings']} "
                f"| CrashGuard={'FLAGGED' if a['crash_guard_flagged'] else 'ok'} (p={a['max_crash_prob']:.2f})"
            )
            extra = ""
            if "opponents_nw_destroyed" in b:
                extra = f" | oppDestroyed={b['opponents_nw_destroyed']:,} crashed={b.get('crashed_opponents')}"
            print(
                f"    Bot choice : pre=[{b['pre_trades']}] card={b['card']}->{b['target']} post=[{b['post_trades']}] "
                f"| immNW={b['immediate_nw']:,} cash={b['end_cash']:,} hold={b['end_holdings']} "
                f"| CrashGuard={'FLAGGED' if b['crash_guard_flagged'] else 'ok'} (p={b['max_crash_prob']:.2f})"
                + extra
                + (f" | CHAT: {b['chat']!r}" if b["chat"] else "")
            )
        print()


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--mode":
        return legacy(argv)

    parser = argparse.ArgumentParser(description="La Bolsa strategy-profile CLI (offline)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("decide", help="Print the turn plan for a saved get_room_state output")
    d.add_argument("--state", required=True, help="Path to the raw get_room_state output file")
    d.add_argument("--profile", help="Force a profile instead of looking up rooms.json")
    d.add_argument("--events", help="Optional get_room_events output for fuller card counting")
    d.add_argument("--rooms", type=Path, default=ROOMS_FILE)

    a = sub.add_parser("assign", help="Assign a room to a profile")
    a.add_argument("roomId")
    a.add_argument("profile")

    u = sub.add_parser("unassign", help="Remove a room assignment")
    u.add_argument("roomId")

    sub.add_parser("rooms", help="List room assignments")
    sub.add_parser("profiles", help="List available profiles")

    b = sub.add_parser("backtest", help="Replay past rooms")
    b.add_argument("--profile", default=None)
    b.add_argument("--compare", action="store_true", help="Compare Aggro vs Saboteur")
    b.add_argument("--json", action="store_true")
    b.add_argument("--data-dir", type=Path, default=ROOT / "data")

    lg = sub.add_parser("login", help="Start OAuth login (prints authorize URL, runs local callback listener)")
    lg.add_argument("--code", help="Fallback: authorization code or full redirect URL")
    lg.add_argument("--no-listener", action="store_true", help="Only print the authorize URL")
    lg.add_argument("--register", action="store_true", help="Register a new public client first")

    pl = sub.add_parser("poll", help="Long-running poller (acts only in rooms.json rooms)")
    pl.add_argument("--interval", type=float, default=None, help="Seconds between polls (default 120)")
    pl.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")

    sub.add_parser("status", help="Login, poller, assignments, last actions")

    args = parser.parse_args(argv)

    if args.cmd == "decide":
        try:
            out = decide(args.state, profile=args.profile, events_path=args.events, rooms_path=args.rooms)
        except Exception as exc:  # keep stdout machine-readable
            print(json.dumps({"error": str(exc)}))
            return 1
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "assign":
        try:
            canonical = assign_room(args.roomId, args.profile)
        except KeyError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 1
        print(json.dumps({"ok": True, "roomId": args.roomId, "profile": canonical}))
        return 0

    if args.cmd == "unassign":
        old = unassign_room(args.roomId)
        print(json.dumps({"ok": True, "roomId": args.roomId, "removed": old}))
        return 0

    if args.cmd == "rooms":
        print(json.dumps(load_rooms(), indent=2))
        return 0

    if args.cmd == "profiles":
        print(json.dumps([{"profile": p, "agentIdentity": load_profile(p).agent_identity} for p in list_profiles()], indent=2))
        return 0

    if args.cmd == "backtest":
        if args.compare:
            res = compare_profiles(args.data_dir)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                for prof, reports in res["reports"].items():
                    _print_backtest(reports)
                print(res["summary_text"])
            return 0
        cfg = load_profile(args.profile) if args.profile else load_profile("Aggro")
        reports = run_default_backtests(args.data_dir, config=cfg)
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            _print_backtest(reports)
        return 0
    if args.cmd == "login":
        return cmd_login(args)
    if args.cmd == "poll":
        return cmd_poll(args)
    if args.cmd == "status":
        return cmd_status()
    return 2


def cmd_login(args) -> int:
    import subprocess
    from bolsa_bot import auth
    from bolsa_bot.login_listener import PID_FILE, RESULT_FILE

    if args.code:
        try:
            st = auth.exchange_code(args.code)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 1
        print(json.dumps({"ok": True, **st}, indent=2))
        return 0

    client_id = auth.ensure_client_id(force_new=bool(args.register))
    info = auth.start_login(client_id)
    out = {"authorize_url": info["authorize_url"], "redirect_uri": auth.REDIRECT_URI, "client_id": info["client_id"],
           "scopes": auth.SCOPES}
    if not args.no_listener:
        # stop an old listener if running
        if PID_FILE.exists():
            try:
                os.kill(int(PID_FILE.read_text()), 15)
            except Exception:
                pass
        RESULT_FILE.unlink(missing_ok=True)
        (ROOT / "logs").mkdir(exist_ok=True)
        (ROOT / "state").mkdir(exist_ok=True)
        logf = open(ROOT / "logs" / "login_listener.log", "a")
        proc = subprocess.Popen([sys.executable, "-m", "bolsa_bot.login_listener"], cwd=ROOT,
                                stdout=logf, stderr=logf, start_new_session=True)
        time.sleep(0.8)
        out["listener_pid"] = proc.pid
        out["listener_running"] = proc.poll() is None
    out["fallback"] = "python3 run_bot.py login --code '<code or full redirect URL>'"
    print(json.dumps(out, indent=2))
    return 0


def cmd_poll(args) -> int:
    from bolsa_bot import auth
    from bolsa_bot.poller import Poller
    if not auth.is_logged_in():
        print("Not logged in: secrets/token.json has no tokens. Run 'python3 run_bot.py login' and approve it in the browser.", file=sys.stderr)
        return 3
    poller = Poller()
    if args.once:
        print(json.dumps(poller.run_once(), indent=2))
        return 0
    from bolsa_bot.poller import start_watchdog
    start_watchdog(poller)
    poller.loop(args.interval)
    return 0


def _pid_alive(pidfile: Path):
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def cmd_status() -> int:
    from bolsa_bot import auth
    from bolsa_bot.poller import ACTIONS_LOG
    last = []
    if ACTIONS_LOG.exists():
        lines = [l for l in ACTIONS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
        for l in lines[-5:]:
            try:
                last.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    poller_pid = _pid_alive(ROOT / "state" / "poller.pid")
    listener_pid = _pid_alive(ROOT / "state" / "login_listener.pid")
    print(json.dumps({
        "auth": auth.status(),
        "poller_running": poller_pid is not None,
        "poller_pid": poller_pid,
        "login_listener_pid": listener_pid,
        "assigned_rooms": load_rooms(),
        "last_actions": last,
    }, indent=2))
    return 0


def legacy(argv) -> int:
    parser = argparse.ArgumentParser(description="Legacy modes")
    parser.add_argument("--mode", choices=["backtest", "dry-run"], required=True)
    parser.add_argument("--profile", default="Aggro")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "backtest":
        reports = run_default_backtests(args.data_dir, config=load_profile(args.profile))
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            _print_backtest(reports)
        return 0
    if not args.state:
        print("Error: --state is required for dry-run", file=sys.stderr)
        return 2
    out = decide(str(args.state), profile=args.profile, events_path=str(args.events) if args.events else None)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
