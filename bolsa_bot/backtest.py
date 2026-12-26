"""Exact event-log replayer and turn-by-turn backtester for La Bolsa."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .card_counter import CardCounter
from .engine import BotConfig, DecisionEngine
from .models import TurnPlan, COMPANIES, Card, GameOptions, GameState, PlayerState, Trade, parse_room_state
from .rules import RulesEngine

SAMPLE_BOT_PLAYER_ID = "player-bot"
SAMPLE_ALPHA_STATE = "sample_alpha_state.json"
SAMPLE_ALPHA_EVENTS = "sample_alpha_events.json"
SAMPLE_CRASH_STATE = "sample_crash_state.json"
SAMPLE_CRASH_EVENTS = "sample_crash_events.json"
SAMPLE_CRASH_UNPLAYED = "sample_crash_unplayed.json"


def infer_starting_cash(final_state: GameState, events: List[Dict[str, Any]]) -> int:
    """
    Deduce exact starting cash from the first surviving player by summing
    net cash deltas across all events and subtracting from final cash.
    """
    # Replay with starting cash = 0 to compute net cash delta per player
    deltas: Dict[str, int] = {pid: 0 for pid in final_state.turn_order}
    for ev in events:
        kind = ev.get("kind")
        p = ev.get("payload") or {}
        actor = ev.get("actorPlayerId")
        if kind == "trade" and actor in deltas:
            amt = int(p["totalCash"])
            if p["side"] == "buy":
                deltas[actor] -= amt
            else:
                deltas[actor] += amt
        elif kind == "dividend_paid":
            for pay in p.get("payouts", []):
                pid = pay["playerId"]
                if pid in deltas:
                    deltas[pid] += int(pay["amount"])
        elif kind == "crash_settled":
            pid = p.get("playerId")
            if pid in deltas and p.get("outcome") == "paid":
                deltas[pid] -= int(p.get("charge", 0))

    for pid in final_state.turn_order:
        pl = final_state.players[pid]
        if not pl.eliminated:
            return pl.cash - deltas[pid]
    return 10000


def build_initial_state(
    final_state: GameState,
    events: List[Dict[str, Any]],
    known_hands: Optional[Dict[str, List[str]]] = None,
) -> GameState:
    start_cash = infer_starting_cash(final_state, events)
    # Infer starting hand size (10 in standard 6p game)
    players: Dict[str, PlayerState] = {}
    for pid in final_state.turn_order:
        fp = final_state.players[pid]
        hand_ids = (known_hands or {}).get(pid, [])
        players[pid] = PlayerState(
            player_id=pid,
            display_name=fp.display_name,
            cash=start_cash,
            holdings={c: 0 for c in COMPANIES},
            hand_size=10,
            eliminated=False,
            hand=[Card.from_id(cid) for cid in hand_ids],
        )
    return GameState(
        room_id=final_state.room_id,
        revision=0,
        options=final_state.options,
        turn_order=list(final_state.turn_order),
        players=players,
        prices={c: 1000 for c in COMPANIES},
        active_player_id=final_state.turn_order[0],
        viewer_id=final_state.viewer_id,
        phase="pre-trade",
        company_symbols=dict(final_state.company_symbols),
    )


def reconstruct_hands_from_events(
    events: List[Dict[str, Any]],
    extra_unplayed: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    hands: Dict[str, List[str]] = {}
    for ev in events:
        if ev.get("kind") == "card_played":
            pid = ev.get("actorPlayerId")
            cid = (ev.get("payload") or {}).get("cardId")
            if pid and cid:
                hands.setdefault(pid, []).append(cid)
    for pid, cards in (extra_unplayed or {}).items():
        hands.setdefault(pid, []).extend(cards)
    return hands


def verify_replay_matches_final(
    room_state_json: Dict[str, Any],
    events: List[Dict[str, Any]],
) -> Tuple[bool, List[str], GameState]:
    """
    Replay every trade and card_played event through RulesEngine and compare
    every player cash, holdings, elimination status, and company price against final_state.
    """
    final_state = parse_room_state(room_state_json)
    st = build_initial_state(final_state, events)

    for ev in events:
        kind = ev.get("kind")
        p = ev.get("payload") or {}
        actor = ev.get("actorPlayerId")
        if kind == "turn_started":
            st.active_player_id = p["activePlayerId"]
            st.phase = "pre-trade"
            st.affected_companies = []
            st.purchased_this_turn = 0
        elif kind == "trade":
            tr = Trade(side=p["side"], company_id=p["companyId"], shares=int(p["quantity"]))
            is_post = st.phase == "post-trade"
            RulesEngine.apply_trade(st, actor, tr, is_post_trade=is_post)
        elif kind == "card_played":
            card = Card.from_id(p["cardId"])
            tgt = p.get("targetCompanyId")
            RulesEngine.apply_card(st, actor, card, target_company_id=tgt, consume_from_hand=True)

    mismatches: List[str] = []
    for c in COMPANIES:
        if st.prices[c] != final_state.prices[c]:
            mismatches.append(f"price[{c}]: sim={st.prices[c]} actual={final_state.prices[c]}")
    for pid in final_state.turn_order:
        sp = st.players[pid]
        fp = final_state.players[pid]
        if sp.cash != fp.cash:
            mismatches.append(f"{fp.displayName if hasattr(fp, 'displayName') else fp.display_name} cash: sim={sp.cash} actual={fp.cash}")
        if sp.eliminated != fp.eliminated:
            mismatches.append(f"{fp.display_name} eliminated: sim={sp.eliminated} actual={fp.eliminated}")
        if sp.hand_size != fp.hand_size:
            mismatches.append(f"{fp.display_name} hand_size: sim={sp.hand_size} actual={fp.hand_size}")
        for c in COMPANIES:
            if sp.holdings[c] != fp.holdings[c]:
                mismatches.append(f"{fp.display_name} holdings[{c}]: sim={sp.holdings[c]} actual={fp.holdings[c]}")
    return (len(mismatches) == 0), mismatches, st


def format_trades(trades: List[Trade], symbols: Dict[str, str]) -> str:
    if not trades:
        return "none"
    return ", ".join(f"{t.side} {t.shares} {symbols.get(t.company_id, t.company_id)}" for t in trades)


def backtest_room(
    room_label: str,
    room_state_json: Dict[str, Any],
    events: List[Dict[str, Any]],
    target_player_id: str,
    extra_unplayed_cards: Optional[List[str]] = None,
    config: Optional[BotConfig] = None,
    card_counter_recent_only: bool = False,
) -> Dict[str, Any]:
    """
    Replay a room event-by-event. At every turn of target_player_id:
      1. Run DecisionEngine.choose_turn() with exact reconstructed hand & card count.
      2. Compare with what target_player_id actually played.
      3. Audit target_player_id actual end-of-turn position with the Hard Crash Guard.
    """
    ok, mismatches, _ = verify_replay_matches_final(room_state_json, events)
    final_state = parse_room_state(room_state_json)
    extra = {target_player_id: extra_unplayed_cards} if extra_unplayed_cards else None
    known_hands = reconstruct_hands_from_events(events, extra_unplayed=extra)
    st = build_initial_state(final_state, events, known_hands=known_hands)
    engine = DecisionEngine(config or BotConfig())
    syms = st.company_symbols

    # Group events by turn
    turn_reports: List[Dict[str, Any]] = []
    turn_num = 0
    i = 0
    n = len(events)

    while i < n:
        ev = events[i]
        kind = ev.get("kind")
        p = ev.get("payload") or {}
        actor = ev.get("actorPlayerId")

        if kind == "turn_started":
            active = p["activePlayerId"]
            st.active_player_id = active
            st.phase = "pre-trade"
            st.affected_companies = []
            st.purchased_this_turn = 0

            if active == target_player_id:
                turn_num += 1
                pre_turn_state = st.clone()
                seq_before = ev.get("seq", 0)
                counter_before = CardCounter.from_events(events, pre_turn_state.players[active].hand, up_to_seq=seq_before)
                bot_plan = engine.choose_turn(pre_turn_state, active, card_counter=counter_before)
                bot_metrics = _plan_metrics(pre_turn_state, active, bot_plan)

                # Advance through actual events of this turn to record the player's actual move
                actual_pre: List[Trade] = []
                actual_post: List[Trade] = []
                actual_card: Optional[str] = None
                actual_target: Optional[str] = None
                j = i + 1
                while j < n and events[j].get("kind") != "turn_started":
                    ej = events[j]
                    ek = ej.get("kind")
                    ep = ej.get("payload") or {}
                    ea = ej.get("actorPlayerId")
                    if ek == "trade" and ea == active:
                        tr = Trade(side=ep["side"], company_id=ep["companyId"], shares=int(ep["quantity"]))
                        is_post = st.phase == "post-trade"
                        RulesEngine.apply_trade(st, ea, tr, is_post_trade=is_post)
                        (actual_post if is_post else actual_pre).append(tr)
                    elif ek == "card_played" and ea == active:
                        actual_card = ep["cardId"]
                        actual_target = ep.get("targetCompanyId")
                        RulesEngine.apply_card(
                            st, ea, Card.from_id(actual_card), target_company_id=actual_target, consume_from_hand=True
                        )
                    j += 1

                # Audit the player's actual end-of-turn position with the Hard Crash Guard.
                counter_after = CardCounter.from_events(
                    events, st.players[active].hand, up_to_seq=events[j - 1].get("seq", seq_before)
                )
                actual_crash_report = engine.assess_crash_risk(st, active, counter_after)
                actual_nw = st.players[active].net_worth(st.prices)

                turn_reports.append({
                    "turn": turn_num,
                    "prices_before": {syms[c]: pre_turn_state.prices[c] for c in COMPANIES},
                    "hand_size": len(pre_turn_state.players[active].hand),
                    "actual": {
                        "pre_trades": format_trades(actual_pre, syms),
                        "card": actual_card,
                        "target": syms.get(actual_target, actual_target) if actual_target else None,
                        "post_trades": format_trades(actual_post, syms),
                        "end_nw": actual_nw,
                        "end_cash": st.players[active].cash,
                        "end_holdings": {syms[c]: st.players[active].holdings[c] for c in COMPANIES if st.players[active].holdings[c] > 0},
                        "crash_guard_flagged": actual_crash_report.is_unsafe,
                        "max_crash_prob": round(actual_crash_report.max_crash_prob, 4),
                        "vulnerable": actual_crash_report.vulnerable_companies,
                    },
                    "bot": {
                        "pre_trades": format_trades(bot_plan.pre_trades, syms),
                        "card": bot_plan.card_id,
                        "target": syms.get(bot_plan.target_company_id, bot_plan.target_company_id) if bot_plan.target_company_id else None,
                        "post_trades": format_trades(bot_plan.post_trades, syms),
                        "immediate_nw": bot_plan.diagnostics["immediate_nw"],
                        "expected_nw_after_round": bot_plan.diagnostics["expected_nw_after_round"],
                        "end_cash": bot_plan.diagnostics["end_cash"],
                        "end_holdings": {syms[c]: v for c, v in bot_plan.diagnostics["end_holdings"].items() if v > 0},
                        "crash_guard_flagged": bot_plan.diagnostics["crash_guard_unsafe"],
                        "max_crash_prob": bot_plan.diagnostics["max_crash_prob"],
                        "chat": bot_plan.chat,
                        **bot_metrics,
                    },
                })
                i = j
                continue

        elif kind == "trade":
            tr = Trade(side=p["side"], company_id=p["companyId"], shares=int(p["quantity"]))
            RulesEngine.apply_trade(st, actor, tr, is_post_trade=(st.phase == "post-trade"))
        elif kind == "card_played":
            RulesEngine.apply_card(
                st, actor, Card.from_id(p["cardId"]), target_company_id=p.get("targetCompanyId"), consume_from_hand=True
            )

        i += 1

    return {
        "profile": (config.profile if config else "Aggro"),
        "room": room_label,
        "room_id": final_state.room_id,
        "replay_exact_match": ok,
        "replay_mismatches": mismatches,
        "starting_cash": infer_starting_cash(final_state, events),
        "turns_analyzed": len(turn_reports),
        "turns": turn_reports,
    }


def _plan_metrics(before: GameState, player_id: str, plan) -> Dict[str, Any]:
    """Simulate the bot plan and measure own NW, opponent NW destroyed, crashes caused."""
    from .rules import RulesEngine as RE
    probe = TurnPlan(
        pre_trades=list(plan.pre_trades), card_id=plan.card_id,
        target_company_id=plan.target_company_id, post_trades=list(plan.post_trades), end_turn=False,
    )
    out = RE.simulate_turn(before, player_id, probe)
    st = out.state
    names = {pid: p.display_name for pid, p in before.players.items()}
    destroyed = 0
    for pid, p in before.players.items():
        if pid == player_id or p.eliminated:
            continue
        destroyed += p.net_worth(before.prices) - st.players[pid].net_worth(st.prices)
    crashed = []
    for cr in out.crashes:
        if cr.player_id != player_id and names[cr.player_id] not in crashed:
            crashed.append(names[cr.player_id])
    elims = [names[pid] for pid in out.eliminated_players if pid != player_id]
    return {
        "own_nw_gain": st.players[player_id].net_worth(st.prices) - before.players[player_id].net_worth(before.prices),
        "opponents_nw_destroyed": destroyed,
        "crashed_opponents": crashed,
        "eliminated_opponents": elims,
    }


def _load_unplayed(data_dir: Path) -> List[str]:
    path = data_dir / SAMPLE_CRASH_UNPLAYED
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data) if isinstance(data, list) else []


def run_default_backtests(data_dir: Path, config_path: Optional[Path] = None, config: Optional[BotConfig] = None) -> List[Dict[str, Any]]:
    if config is None:
        config = BotConfig.from_file(config_path) if config_path and config_path.exists() else BotConfig()
    cfg = config
    s1 = json.loads((data_dir / SAMPLE_ALPHA_STATE).read_text(encoding="utf-8"))
    e1 = json.loads((data_dir / SAMPLE_ALPHA_EVENTS).read_text(encoding="utf-8"))
    s2 = json.loads((data_dir / SAMPLE_CRASH_STATE).read_text(encoding="utf-8"))
    e2 = json.loads((data_dir / SAMPLE_CRASH_EVENTS).read_text(encoding="utf-8"))

    r1 = backtest_room(
        room_label="Sample Alpha",
        room_state_json=s1,
        events=e1,
        target_player_id=SAMPLE_BOT_PLAYER_ID,
        config=cfg,
    )
    r2 = backtest_room(
        room_label="Sample Crash Guard",
        room_state_json=s2,
        events=e2,
        target_player_id=SAMPLE_BOT_PLAYER_ID,
        extra_unplayed_cards=_load_unplayed(data_dir),
        config=cfg,
    )
    return [r1, r2]


def compare_profiles(data_dir: Path) -> Dict[str, Any]:
    from .profiles import load_profile
    reports = {name: run_default_backtests(data_dir, config=load_profile(name)) for name in ("Aggro", "Saboteur")}
    lines = ["Saboteur vs Aggro (bot choice at the sample player's turns, simulated on the recorded board):"]
    lines.append(f"{'room':22s} {'turn':>4s} | {'Aggro NW':>10s} {'Aggro dmg':>10s} {'Aggro crash':>12s} | {'Sab NW':>10s} {'Sab dmg':>10s} {'Sab crash':>12s}")
    totals = {n: {"nw": 0, "dmg": 0, "crashes": 0, "elims": 0, "guard": 0} for n in reports}
    for i in range(len(reports["Aggro"])):
        ra, rs = reports["Aggro"][i], reports["Saboteur"][i]
        for ta, ts in zip(ra["turns"], rs["turns"]):
            a, b = ta["bot"], ts["bot"]
            lines.append(
                f"{ra['room'][:22]:22s} {ta['turn']:4d} | {a['immediate_nw']:10,d} {a['opponents_nw_destroyed']:10,d} {len(a['crashed_opponents']):12d} | "
                f"{b['immediate_nw']:10,d} {b['opponents_nw_destroyed']:10,d} {len(b['crashed_opponents']):12d}"
            )
        for n, rep in (("Aggro", ra), ("Saboteur", rs)):
            for t in rep["turns"]:
                bb = t["bot"]
                totals[n]["nw"] += bb["immediate_nw"]
                totals[n]["dmg"] += bb["opponents_nw_destroyed"]
                totals[n]["crashes"] += len(bb["crashed_opponents"])
                totals[n]["elims"] += len(bb["eliminated_opponents"])
                totals[n]["guard"] += 1 if bb["crash_guard_flagged"] else 0
    for n, t in totals.items():
        lines.append(f"{n}: sum end-of-turn NW {t['nw']:,} | total opponents NW destroyed {t['dmg']:,} | opponent crashes {t['crashes']} | eliminations {t['elims']} | own crash-guard flags {t['guard']}")
    return {"reports": reports, "totals": totals, "summary_text": chr(10).join(lines)}
