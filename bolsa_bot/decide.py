"""Offline 'decide' logic: raw get_room_state output -> turn plan / settlement command JSON.

This module never talks to the network and never executes anything.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .card_counter import CardCounter
from .engine import DecisionEngine
from .models import COMPANIES, Card, GameState, TurnPlan, parse_room_state
from .profiles import load_profile, profile_for_room
from .rules import CRASH_CHARGE_PER_SHARE


def load_raw_state(path: str | Path) -> Dict[str, Any]:
    """Read a raw get_room_state tool-output file, slicing JSON from first '{' to last '}'."""
    text = Path(path).read_text(encoding="utf-8")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"No JSON object found in {path}")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        # Trailing prose may itself contain '}'; decode just the first complete object.
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj


def _game(raw: Dict[str, Any]) -> Dict[str, Any]:
    return raw.get("snapshot", raw)["game"]


def settlement_pending(raw: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Detect a pending crash settlement for the viewer; return (pending, companies)."""
    game = _game(raw)
    viewer = game.get("viewerId")
    perms = game.get("permissions") or {}
    settle = perms.get("settleCrashes") or []
    companies: List[str] = []
    for item in settle:
        if isinstance(item, str):
            companies.append(item)
        elif isinstance(item, dict):
            cid = item.get("companyId") or item.get("id")
            if cid:
                companies.append(cid)
    required = game.get("requiredActors") or []
    phase = str(game.get("phase", ""))
    pending = bool(raw.get("mustSettleCrashes")) or bool(companies) or (
        "settle" in phase and viewer in required
    )
    if pending and not companies:
        me = next((p for p in game["players"] if p["id"] == viewer), None)
        if me:
            companies = [
                c for c in COMPANIES
                if int(me["holdings"].get(c, 0)) > 0 and int(game["prices"][c]) <= 100
            ]
    return pending, [c for c in COMPANIES if c in companies]


def choose_settlement_order(state: GameState, player_id: str, companies: List[str]) -> List[str]:
    """Pick the settle-crashes order that maximises our resulting net worth.

    For each crashed company in order: pay 200/share if cash allows (keep the shares),
    otherwise surrender all shares of that company. The order decides which positions
    survive when cash cannot cover everything. Enumerate all permutations (<= 24).
    """
    me = state.players[player_id]
    best_order = list(companies)
    best_key = None
    for perm in itertools.permutations(companies):
        cash = me.cash
        kept = 0
        for c in perm:
            sh = me.holdings.get(c, 0)
            charge = sh * CRASH_CHARGE_PER_SHARE
            if cash >= charge:
                cash -= charge
                kept += sh
        key = (cash + kept * 100, kept)
        if best_key is None or key > best_key:
            best_key, best_order = key, list(perm)
    return best_order


def _fmt_trades(trades, syms) -> str:
    return ", ".join(f"{t.side} {t.shares} {syms.get(t.company_id, t.company_id)}" for t in trades)


def summarize_plan(plan: TurnPlan, state: GameState, profile: str) -> str:
    syms = state.company_symbols
    parts = []
    if plan.pre_trades:
        parts.append("Pre-trade: " + _fmt_trades(plan.pre_trades, syms))
    card = Card.from_id(plan.card_id)
    own = syms.get(card.company_id, card.company_id)
    tgt = syms.get(plan.target_company_id, plan.target_company_id) if plan.target_company_id else None
    parts.append(f"play {own} {card.kind}" + (f" targeting {tgt}" if tgt else ""))
    if plan.crash_priority_order:
        parts.append("settle crashes in order " + " > ".join(syms.get(c, c) for c in plan.crash_priority_order))
    if plan.post_trades:
        parts.append("post-trade: " + _fmt_trades(plan.post_trades, syms))
    d = plan.diagnostics
    tail = f"ends at {d.get('immediate_nw', 0):,}"
    if d.get("crashed_opponents"):
        names = [state.players[p].display_name for p in d["crashed_opponents"]]
        tail += "; crashes " + ", ".join(names)
    if d.get("eliminated_opponents"):
        names = [state.players[p].display_name for p in d["eliminated_opponents"]]
        tail += "; eliminates " + ", ".join(names)
    if d.get("crash_guard_unsafe"):
        tail += "; WARNING crash guard flagged own position"
    return f"[{profile}] " + "; ".join(parts) + f"; {tail}."


def _events_for_counting(raw: Dict[str, Any], events_path: Optional[str]) -> List[Dict[str, Any]]:
    if events_path:
        text = Path(events_path).read_text(encoding="utf-8")
        a, b = text.find("["), text.rfind("]")
        if a >= 0 and b > a:
            data = json.loads(text[a : b + 1])
            return data if isinstance(data, list) else data.get("events", [])
        obj = json.loads(text[text.find("{") : text.rfind("}") + 1])
        return obj.get("events", [])
    # get_room_state embeds the latest public events; good enough for card counting.
    return list(raw.get("snapshot", raw).get("recentEvents") or [])


def decide(
    state_path: str,
    profile: Optional[str] = None,
    events_path: Optional[str] = None,
    rooms_path: Optional[Path] = None,
    raw: Optional[Dict[str, Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if raw is None:
        raw = load_raw_state(state_path)
    snapshot = raw.get("snapshot", raw)
    room_id = snapshot.get("roomId", "")

    if profile:
        cfg = load_profile(profile)
    else:
        name = profile_for_room(room_id, rooms_path) if rooms_path else profile_for_room(room_id)
        if not name:
            return {"assigned": False}
        cfg = load_profile(name)

    identity = dict(cfg.agent_identity)
    game = _game(raw)
    revision = int(snapshot.get("revision", 0))
    viewer = game.get("viewerId", "")
    base: Dict[str, Any] = {
        "assigned": True,
        "profile": cfg.profile,
        "roomId": room_id,
        "expectedRevision": revision,
    }

    state = parse_room_state(raw)
    me = state.players.get(viewer)
    status = snapshot.get("status")

    # 1. Pending crash settlement (not a normal card turn).
    pending, companies = settlement_pending(raw)
    if pending and me is not None and len(companies) >= 2:
        order = choose_settlement_order(state, viewer, companies)
        syms = state.company_symbols
        base.update({
            "action": "settle-crashes",
            "tool": "execute_command",
            "command": {
                "roomId": room_id,
                "expectedRevision": revision,
                "payload": {"type": "settle-crashes", "order": order},
                "agentIdentity": identity,
            },
            "plan": None,
            "chat": None,
            "summary": f"[{cfg.profile}] Settle crashed companies in order "
            + " > ".join(syms.get(c, c) for c in order) + ".",
        })
        return base

    # 2. Not actionable.
    reason = None
    if status and status != "active":
        reason = f"room status is {status}"
    elif me is None or me.eliminated:
        reason = "viewer is not a player or is eliminated"
    elif game.get("activePlayerId") != viewer:
        reason = "not the viewer's turn"
    elif not me.hand:
        reason = "viewer has no cards in hand"
    if reason:
        base.update({"action": "none", "plan": None, "chat": None, "summary": f"[{cfg.profile}] No action: {reason}."})
        return base

    # 3. Mid-turn: card already played, post-trade phase open.
    phase = str(game.get("phase", "pre-trade"))
    if phase == "post-trade":
        base.update({
            "action": "end-turn",
            "tool": "execute_turn_plan",
            "plan": {"endTurn": True, "agentIdentity": identity},
            "chat": None,
            "summary": f"[{cfg.profile}] Card already played; end the turn.",
        })
        return base

    if events is not None:
        events = list(events)
    else:
        events = _events_for_counting(raw, events_path)
    counter = CardCounter.from_events(events, me.hand)
    engine = DecisionEngine(cfg)
    plan = engine.choose_turn(state, viewer, card_counter=counter)

    plan_obj: Dict[str, Any] = {
        "preTrades": [t.to_api_dict() for t in plan.pre_trades],
        "cardId": plan.card_id,
        "targetCompanyId": plan.target_company_id,
    }
    if plan.crash_priority_order:
        plan_obj["crashPriorityOrder"] = list(plan.crash_priority_order)
    plan_obj["postTrades"] = [t.to_api_dict() for t in plan.post_trades]
    plan_obj["endTurn"] = True
    plan_obj["agentIdentity"] = identity

    base.update({
        "action": "turn",
        "tool": "execute_turn_plan",
        "plan": plan_obj,
        "chat": plan.chat,
        "summary": summarize_plan(plan, state, cfg.profile),
    })
    base["cardCountingSource"] = "events" if (events_path or events is not None) else "snapshot.recentEvents"
    return base


def decide_raw(
    raw: Dict[str, Any],
    profile: Optional[str] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    rooms_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Same as decide(), but takes an already-parsed get_room_state object (and optional events list)."""
    return decide("", profile=profile, rooms_path=rooms_path, raw=raw, events=events)
