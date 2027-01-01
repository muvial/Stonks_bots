"""Deterministic aggressive decision engine for La Bolsa (lb-1)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .card_counter import CardCounter, hypergeom_at_least_one
from .models import COMPANIES, Card, GameState, Trade, TurnOutcome, TurnPlan
from .rules import (
    CRASH_CHARGE_PER_SHARE,
    PURCHASE_LIMIT_CAP,
    RuleViolation,
    RulesEngine,
    compute_raw_price_changes,
)


@dataclass
class BotConfig:
    aggression: float = 0.78
    risk_tolerance: float = 0.15
    crash_guard_enabled: bool = True
    crash_guard_penalty: float = 500000.0
    crash_loss_fraction_threshold: float = 0.35
    crash_min_cash_buffer_ratio: float = 1.0
    relative_wealth_weight: float = 0.55
    dividend_push_bonus: float = 0.35
    split_lead_bonus: float = 1500.0
    leader_attack_weight: float = 0.40
    card_counting_upside_weight: float = 0.18
    concentration_bonus: float = 0.06
    endgame_turns_threshold: int = 2
    endgame_safety_multiplier: float = 1.5
    opponent_greedy_top_k: int = 4
    # v2 upgrades (0 / False reproduces the v1 engine exactly)
    dynamic_game_progress: bool = False
    shared_split_penalty_weight: float = 0.0
    post_split_dump_weight: float = 0.0
    downside_exposure_weight: float = 0.0
    opponent_trade_lookahead: bool = False
    chat_enabled: bool = True
    chat_split_lead_message: str = "Suck it, bitches!"
    profile: str = "Aggro"
    strategy: str = "aggro"  # "aggro" | "saboteur"
    agent_identity: Dict[str, str] = field(
        default_factory=lambda: {
            "model": "bolsa-bot-aggro",
            "harness": "grok-bot",
            "skillTag": "aggro",
        }
    )
    # Saboteur-only weights (ignored by Aggro)
    saboteur_own_gain_weight: float = 1.0
    saboteur_damage_weight: float = 1.5
    saboteur_expected_damage_weight: float = 0.6
    saboteur_elimination_bonus: float = 15000.0
    saboteur_crash_guard_overrides_crash_rule: bool = False
    # TBB-9: False (default) = legacy hard rule "crash whenever any opponent can be crashed".
    # True = crashes are judged by the normal Saboteur score; only crashes that force an
    # opponent to surrender shares (or eliminate them) get saboteur_forcing_crash_bonus.
    saboteur_crash_value_aware: bool = False
    saboteur_forcing_crash_bonus: float = 4000.0
    # TBB-10 strategy upgrades (all default to exact baseline)
    leader_help_penalty_weight: float = 0.0
    net_dividend_bonus: bool = False
    crowded_holding_penalty_weight: float = 0.0
    exclusivity_bonus_weight: float = 0.0
    post_trade_rotate_exclusive: bool = False
    saboteur_leader_damage_weight: float = 0.0
    saboteur_exp_own_weight: float = 0.25
    saboteur_upside_weight: float = 0.0
    endgame_relative_boost: float = 0.0
    # Anti-overlap (any opponent + conservative majority discount), snowball & idle cash
    any_opp_overlap_weight: float = 0.0
    any_opp_help_penalty_weight: float = 0.0
    majority_safety_ratio: float = 1.5
    majority_safety_min_lead: int = 3
    majority_penalty_scale: float = 0.4
    hand_synergy_weight: float = 0.0
    idle_cash_penalty_weight: float = 0.0
    idle_cash_target_ratio: float = 0.08
    no_purchase_limit_overlap_scale: float = 1.0
    # Option value of keeping flexible cards for later. 0 = off.
    # Aggro treats C/E as flexible boosts; Saboteur treats B/D as flexible dumps.
    flexible_card_hold_weight: float = 0.0
    # SaboteurP: target-focused variant. Empty list = plain Saboteur behaviour.
    # Names are matched case-insensitively (after trimming) against players' displayName.
    target_display_names: List[str] = field(default_factory=list)
    # Weight of the change in (target NW - best non-target NW) this turn (negative change = good).
    target_margin_weight: float = 2.0
    # Multiplier on the normal Saboteur score while targeting is active (keeps own-NW weight).
    target_base_score_weight: float = 0.5
    # Penalty per unit of net-worth gain the target receives on our turn.
    target_help_penalty_weight: float = 1.0
    # Penalty on our end-of-turn position value in stocks the target also holds (co-holding).
    target_cohold_penalty_weight: float = 0.3
    # Extra bonus when the target is eliminated on our turn.
    target_elimination_bonus: float = 15000.0
    # If the target trails the best non-target player by this much or more, targeting fades out
    # linearly; at target_fade_nw behind, plain Saboteur behaviour is used. 0 disables fading.
    target_fade_nw: float = 30000.0
    # If True, targeting is switched off in 4+ player games without a purchase limit (the gate).
    target_respect_gate: bool = False
    # Fading back to plain Saboteur only starts once this fraction of dealt cards is played.
    target_fade_min_progress: float = 0.0
    # Relative fading: if the target is clearly out of contention, blend back toward normal Saboteur.
    # Full targeting while target NW >= target_fade_start_ratio x best non-target NW;
    # normal Saboteur at or below target_fade_end_ratio. 0 disables relative fading.
    target_fade_start_ratio: float = 0.0
    target_fade_end_ratio: float = 0.2
    # Extra weight on our own immediate net-worth change while targeting.
    target_own_gain_weight: float = 0.0
    # 3-player belief-based multi-turn planner (Planner3). Falls back to Aggro outside 3p.
    planner3_worlds: int = 32
    planner3_horizon_rounds: int = 2
    planner3_top_k: int = 12
    planner3_include_saboteur_k: int = 2
    planner3_move_gen: str = "aggro"  # "aggro" | "saboteur"
    planner3_time_budget_s: float = 10.0
    planner3_seed: int = 42

    @classmethod
    def from_file(cls, path: str | Path) -> "BotConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CrashRiskReport:
    is_unsafe: bool
    max_crash_prob: float
    vulnerable_companies: List[Dict[str, Any]]
    expected_crash_loss: float
    needed_crash_buffer: float = 0.0


def _gate_upgrades(state_arg: str):
    """Use the pre-upgrade strategy in 4+ player games without a purchase limit."""
    def decorate(fn):
        @wraps(fn)
        def wrapper(self, *args, **kwargs):
            if not self._legacy_upgrade_disabled:
                state = args[0] if args else kwargs.get(state_arg)
                if state is not None and self._use_legacy_strategy(state):
                    return fn(self._legacy_engine(), *args, **kwargs)
            return fn(self, *args, **kwargs)
        return wrapper
    return decorate


class DecisionEngine:
    """
    Code-only deterministic La Bolsa decision engine.
    Enumerates legal (pre_trades, card, target, post_trades) candidates, simulates each
    with canonical lb-1 rules, models a full round of opponent turns via exact card
    counting, enforces the Hard Crash Guard, and picks the highest-scoring aggressive play.
    """

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()
        self._legacy_upgrade_disabled = False

    @staticmethod
    def _use_legacy_strategy(state: GameState) -> bool:
        # Count all players in the game, including eliminated ones, so the mode
        # does not change when a player is eliminated.
        player_count = len(set(state.players) | set(state.turn_order))
        return player_count >= 4 and not state.options.purchase_limit

    def _legacy_engine(self) -> "DecisionEngine":
        cfg = replace(
            self.config,
            any_opp_overlap_weight=0.0,
            any_opp_help_penalty_weight=0.0,
            exclusivity_bonus_weight=0.0,
            hand_synergy_weight=0.0,
            flexible_card_hold_weight=0.0,
            idle_cash_penalty_weight=0.0,
            majority_penalty_scale=1.0,
            no_purchase_limit_overlap_scale=1.0,
        )
        legacy = DecisionEngine(cfg)
        legacy._legacy_upgrade_disabled = True
        return legacy

    @_gate_upgrades("state")
    def choose_turn(
        self,
        state: GameState,
        player_id: str,
        events: Optional[List[Dict[str, Any]]] = None,
        card_counter: Optional[CardCounter] = None,
    ) -> TurnPlan:
        player = state.players[player_id]
        if player.eliminated or not player.hand:
            raise ValueError(f"Player {player_id} cannot act (eliminated or empty hand)")

        counter = card_counter or CardCounter.from_events(events or [], player.hand)
        if self.config.dynamic_game_progress and not counter.total_dealt:
            counter.set_match_players(len(state.turn_order))

        if self.config.strategy == "planner3":
            if len(state.turn_order) == 3 and len(set(state.players) | set(state.turn_order)) == 3:
                from .planner3 import Planner3Engine

                return Planner3Engine(self, self.config).choose_turn(
                    state=state,
                    player_id=player_id,
                    events=events,
                    card_counter=counter,
                )
            # Non-3p fallback: behave exactly like the current Aggro profile.
            if not hasattr(self, "_planner3_fallback_engine"):
                from .profiles import load_profile

                agg_cfg = load_profile("Aggro")
                agg_cfg.profile = self.config.profile
                self._planner3_fallback_engine = DecisionEngine(agg_cfg)
            return self._planner3_fallback_engine.choose_turn(
                state=state,
                player_id=player_id,
                events=events,
                card_counter=counter,
            )

        # Deduplicate cards by face (e.g. slot-c:D:3 and slot-c:D:4 are identical)
        unique_cards: List[Card] = []
        seen_faces: Set[str] = set()
        for c in player.hand:
            if c.face_id not in seen_faces:
                seen_faces.add(c.face_id)
                unique_cards.append(c)

        card_targets: List[Tuple[Card, Optional[str]]] = []
        for c in unique_cards:
            if c.kind == "A":
                card_targets.append((c, None))
            else:
                for tgt in COMPANIES:
                    if tgt != c.company_id:
                        card_targets.append((c, tgt))

        evaluated_count = 0
        candidates: List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]] = []

        for card, target in card_targets:
            pre_candidates = self._generate_pre_trades(state, player_id, card, target)
            for pre_trades in pre_candidates:
                base_plan = TurnPlan(
                    pre_trades=pre_trades,
                    card_id=card.id,
                    target_company_id=target,
                    post_trades=[],
                    end_turn=False,
                )
                try:
                    mid_outcome = RulesEngine.simulate_turn(state, player_id, base_plan)
                except RuleViolation:
                    continue

                post_candidates = self._generate_post_trades(mid_outcome.state, player_id, counter)
                for post_trades in post_candidates:
                    full_plan = TurnPlan(
                        pre_trades=pre_trades,
                        card_id=card.id,
                        target_company_id=target,
                        post_trades=post_trades,
                        end_turn=True,
                    )
                    try:
                        outcome = RulesEngine.simulate_turn(state, player_id, full_plan)
                    except RuleViolation:
                        continue

                    evaluated_count += 1
                    if self.config.strategy == "saboteur":
                        score, diag = self._score_outcome_saboteur(
                            state, outcome, player_id, counter, played_card=card
                        )
                    else:
                        score, diag = self._score_outcome(
                            before_state=state,
                            outcome=outcome,
                            player_id=player_id,
                            counter=counter,
                            played_card=card,
                        )
                    candidates.append((full_plan, outcome, score, diag))

        if not candidates:
            raise RuntimeError("No legal turn plan found")

        if self.config.strategy == "saboteur":
            plan, outcome, score, diag = self._select_saboteur(candidates, player_id)
        else:
            plan, outcome, score, diag = max(candidates, key=lambda c: c[2])

        chat_msg = (
            self.config.chat_split_lead_message
            if (self.config.chat_enabled and outcome.split_put_in_lead)
            else None
        )
        # If we (the active player) must settle 2+ crashed companies ourselves, give an order.
        my_crashed = [
            c for c in COMPANIES
            if any(cr.player_id == player_id and cr.company_id == c for cr in outcome.crashes)
        ]
        crash_order = None
        if len(my_crashed) >= 2:
            me_mid = outcome.state.players[player_id]
            crash_order = sorted(my_crashed, key=lambda c: (-max(cr.shares_before for cr in outcome.crashes if cr.player_id == player_id and cr.company_id == c), c))
        best_plan = TurnPlan(
            pre_trades=list(plan.pre_trades),
            card_id=plan.card_id,
            target_company_id=plan.target_company_id,
            crash_priority_order=crash_order,
            post_trades=list(plan.post_trades),
            end_turn=True,
            chat=chat_msg,
            score=score,
            diagnostics={**diag, "evaluated_candidates": evaluated_count, "profile": self.config.profile},
        )
        if best_plan is None:
            raise RuntimeError("No legal turn plan found")
        return best_plan

    @_gate_upgrades("post_turn_state")
    def assess_crash_risk(
        self,
        post_turn_state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> CrashRiskReport:
        """
        Evaluate whether player_id end-of-turn holdings are dangerously exposed
        to a crash before their next turn, using exact card counting.
        """
        me = post_turn_state.players[player_id]
        if me.eliminated:
            return CrashRiskReport(True, 1.0, [], 0.0)

        my_nw = me.net_worth(post_turn_state.prices)
        if my_nw <= 0:
            return CrashRiskReport(True, 1.0, [], 0.0)

        opps_before_us = self._opponents_until_next_turn(post_turn_state, player_id)
        opp_hand_sizes = [post_turn_state.players[pid].hand_size for pid in opps_before_us]

        eff_tol = self.config.risk_tolerance
        if me.hand_size <= self.config.endgame_turns_threshold:
            eff_tol = eff_tol / max(1.0, self.config.endgame_safety_multiplier)

        vulnerable: List[Dict[str, Any]] = []
        max_prob = 0.0
        expected_loss = 0.0
        needed_crash_buffer = 0.0
        is_unsafe = False

        for cid in COMPANIES:
            sh = me.holdings[cid]
            if sh <= 0:
                continue
            price = post_turn_state.prices[cid]
            crash_prob, min_attacks = counter.estimate_crash_probability(cid, price, opp_hand_sizes)
            if crash_prob <= 0.0:
                continue

            charge = sh * CRASH_CHARGE_PER_SHARE
            position_val = sh * price
            if not self._legacy_upgrade_disabled and crash_prob >= eff_tol:
                needed_crash_buffer += float(charge)
            can_cover = me.cash >= int(charge * self.config.crash_min_cash_buffer_ratio)

            if can_cover:
                # Normal price drift is already modeled in _simulate_expected_round;
                # here only count the discrete $200/sh crash surcharge.
                expected_loss += crash_prob * charge
            else:
                loss_if_crash = position_val
                expected_loss += crash_prob * loss_if_crash
                loss_fraction = position_val / max(1, my_nw)
                would_eliminate = (me.cash == 0) and all(
                    me.holdings[o] == 0 for o in COMPANIES if o != cid
                )
                entry = {
                    "companyId": cid,
                    "shares": sh,
                    "price": price,
                    "cash": me.cash,
                    "chargeNeeded": charge,
                    "crashProb": round(crash_prob, 4),
                    "minAttacks": min_attacks,
                    "lossFraction": round(loss_fraction, 4),
                    "wouldEliminate": would_eliminate,
                }
                vulnerable.append(entry)
                if crash_prob > max_prob:
                    max_prob = crash_prob
                if crash_prob >= eff_tol and (
                    would_eliminate or loss_fraction >= self.config.crash_loss_fraction_threshold
                ):
                    is_unsafe = True

        return CrashRiskReport(
            is_unsafe=is_unsafe,
            max_crash_prob=max_prob,
            vulnerable_companies=vulnerable,
            expected_crash_loss=expected_loss,
            needed_crash_buffer=needed_crash_buffer,
        )

    def _opponents_until_next_turn(self, state: GameState, player_id: str) -> List[str]:
        order = state.turn_order
        if player_id not in order:
            return []
        idx = order.index(player_id)
        n = len(order)
        res: List[str] = []
        for offset in range(1, n):
            pid = order[(idx + offset) % n]
            p = state.players[pid]
            if not p.eliminated and p.hand_size > 0:
                res.append(pid)
        return res

    def _generate_pre_trades(
        self,
        state: GameState,
        player_id: str,
        card: Card,
        target: Optional[str],
    ) -> List[List[Trade]]:
        me = state.players[player_id]
        prices = state.prices
        cap = PURCHASE_LIMIT_CAP if state.options.purchase_limit else 10**9

        raw_map, _ = compute_raw_price_changes(prices, card, target)
        boosted = [c for c, raw in raw_map.items() if raw > prices[c]]
        hurt = [c for c, raw in raw_map.items() if raw < prices[c]]
        boost_cid = boosted[0] if boosted else None

        candidates: List[List[Trade]] = [[]]

        sell_all_hurt = [
            Trade("sell", c, me.holdings[c]) for c in hurt if me.holdings[c] > 0
        ]
        if sell_all_hurt:
            candidates.append(sell_all_hurt)

        for c in COMPANIES:
            sh = me.holdings[c]
            if sh <= 0:
                continue
            candidates.append([Trade("sell", c, sh)])
            if sh >= 2:
                candidates.append([Trade("sell", c, sh // 2)])
            # Partial sell to build a $200/sh crash buffer on c
            needed_cash = CRASH_CHARGE_PER_SHARE * sh - me.cash
            if needed_cash > 0:
                sell_for_buf = (needed_cash + prices[c] + CRASH_CHARGE_PER_SHARE - 1) // (
                    prices[c] + CRASH_CHARGE_PER_SHARE
                )
                if 1 <= sell_for_buf < sh:
                    candidates.append([Trade("sell", c, sell_for_buf)])

        if boost_cid is not None:
            bp = prices[boost_cid]
            max_buy = min(cap, me.cash // bp)
            if max_buy > 0:
                candidates.append([Trade("buy", boost_cid, max_buy)])
                if max_buy >= 2:
                    candidates.append([Trade("buy", boost_cid, max_buy // 2)])
                avail = me.cash - CRASH_CHARGE_PER_SHARE * me.holdings[boost_cid]
                if avail > 0:
                    safe_buy = min(cap, avail // (bp + CRASH_CHARGE_PER_SHARE))
                    if 0 < safe_buy < max_buy:
                        candidates.append([Trade("buy", boost_cid, safe_buy)])

            if sell_all_hurt:
                cash_after = me.cash + sum(t.shares * prices[t.company_id] for t in sell_all_hurt)
                max_b = min(cap, cash_after // bp)
                if max_b > 0:
                    candidates.append(sell_all_hurt + [Trade("buy", boost_cid, max_b)])
                    avail = cash_after - CRASH_CHARGE_PER_SHARE * me.holdings[boost_cid]
                    if avail > 0:
                        safe_b = min(cap, avail // (bp + CRASH_CHARGE_PER_SHARE))
                        if 0 < safe_b < max_b:
                            candidates.append(sell_all_hurt + [Trade("buy", boost_cid, safe_b)])

            sell_all_other = [
                Trade("sell", c, me.holdings[c])
                for c in COMPANIES
                if c != boost_cid and me.holdings[c] > 0
            ]
            if sell_all_other and sell_all_other != sell_all_hurt:
                cash_after = me.cash + sum(t.shares * prices[t.company_id] for t in sell_all_other)
                max_b = min(cap, cash_after // bp)
                if max_b > 0:
                    candidates.append(sell_all_other + [Trade("buy", boost_cid, max_b)])
                    avail = cash_after - CRASH_CHARGE_PER_SHARE * me.holdings[boost_cid]
                    if avail > 0:
                        safe_b = min(cap, avail // (bp + CRASH_CHARGE_PER_SHARE))
                        if 0 < safe_b < max_b:
                            candidates.append(sell_all_other + [Trade("buy", boost_cid, safe_b)])

        unique: List[List[Trade]] = []
        seen: Set[Tuple[Trade, ...]] = set()
        for seq in candidates:
            key = tuple(seq)
            if key not in seen:
                seen.add(key)
                unique.append(seq)
        return unique

    @_gate_upgrades("mid_state")
    def _generate_post_trades(
        self,
        mid_state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> List[List[Trade]]:
        me = mid_state.players[player_id]
        if me.eliminated or me.hand_size <= 0:
            return [[]]

        unlocked = [c for c in COMPANIES if c not in mid_state.affected_companies]
        if not unlocked:
            return [[]]

        rem_cap = (
            max(0, PURCHASE_LIMIT_CAP - mid_state.purchased_this_turn)
            if mid_state.options.purchase_limit
            else 10**9
        )
        prices = mid_state.prices
        candidates: List[List[Trade]] = [[]]

        for c in unlocked:
            sh = me.holdings[c]
            if sh > 0:
                candidates.append([Trade("sell", c, sh)])
                if sh >= 2:
                    candidates.append([Trade("sell", c, sh // 2)])

        if rem_cap > 0 and me.cash > 0:
            ranked_unlocked = sorted(
                unlocked,
                key=lambda c: counter.company_deck_bias(c, prices[c]),
                reverse=True,
            )
            for c in ranked_unlocked:
                p = prices[c]
                max_b = min(rem_cap, me.cash // p)
                if max_b > 0:
                    candidates.append([Trade("buy", c, max_b)])
                    locked_charge = sum(
                        me.holdings[lc] * CRASH_CHARGE_PER_SHARE
                        for lc in mid_state.affected_companies
                        if me.holdings[lc] > 0
                    )
                    avail = me.cash - locked_charge - me.holdings[c] * CRASH_CHARGE_PER_SHARE
                    if avail > 0:
                        safe_b = min(rem_cap, avail // (p + CRASH_CHARGE_PER_SHARE))
                        if 0 < safe_b < max_b:
                            candidates.append([Trade("buy", c, safe_b)])

        if len(unlocked) >= 2 and rem_cap > 0:
            best_u = max(unlocked, key=lambda c: counter.company_deck_bias(c, prices[c]))
            rotate_targets = [best_u]
            if self.config.post_trade_rotate_exclusive or self.config.any_opp_overlap_weight > 0.0:
                for u in unlocked:
                    if u in rotate_targets:
                        continue
                    opp_sh = sum(
                        pl.holdings[u]
                        for pid, pl in mid_state.players.items()
                        if pid != player_id and not pl.eliminated
                    )
                    if opp_sh == 0:
                        rotate_targets.append(u)
            if self.config.hand_synergy_weight > 0.0 and me.hand:
                for u in unlocked:
                    if u in rotate_targets:
                        continue
                    if any(
                        card.company_id == u and card.kind in ("A", "B", "D")
                        for card in me.hand
                    ):
                        rotate_targets.append(u)
            for tgt_u in rotate_targets:
                for other in unlocked:
                    if other == tgt_u or me.holdings[other] <= 0:
                        continue
                    cash_after = me.cash + me.holdings[other] * prices[other]
                    max_b = min(rem_cap, cash_after // prices[tgt_u])
                    if max_b > 0:
                        candidates.append(
                            [Trade("sell", other, me.holdings[other]), Trade("buy", tgt_u, max_b)]
                        )

        unique: List[List[Trade]] = []
        seen: Set[Tuple[Trade, ...]] = set()
        for seq in candidates:
            key = tuple(seq)
            if key not in seen:
                seen.add(key)
                unique.append(seq)
        return unique

    def _simulate_expected_round(
        self,
        post_turn_state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> Tuple[float, float, Dict[str, float]]:
        my_nw, best_opp, exp_prices, _, _ = self._simulate_expected_round_full(
            post_turn_state, player_id, counter
        )
        return my_nw, best_opp, exp_prices

    def _simulate_expected_round_full(
        self,
        post_turn_state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> Tuple[float, float, Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]]]:
        """Opponent-round model. Returns (my_nw, best_opp_nw, prices, cash, holdings) after the round."""
        cfg_trades = self.config.opponent_trade_lookahead
        opps = self._opponents_until_next_turn(post_turn_state, player_id)
        exp_prices: Dict[str, float] = {c: float(post_turn_state.prices[c]) for c in COMPANIES}
        exp_cash: Dict[str, float] = {
            pid: float(p.cash) for pid, p in post_turn_state.players.items()
        }
        exp_holdings: Dict[str, Dict[str, float]] = {
            pid: {c: float(p.holdings[c]) for c in COMPANIES}
            for pid, p in post_turn_state.players.items()
        }

        if not opps or counter.unknown_pool_size == 0:
            my_nw = self._calc_nw(exp_cash[player_id], exp_holdings[player_id], exp_prices)
            best_opp = max(
                (
                    self._calc_nw(exp_cash[pid], exp_holdings[pid], exp_prices)
                    for pid, p in post_turn_state.players.items()
                    if pid != player_id and not p.eliminated
                ),
                default=0.0,
            )
            return my_nw, best_opp, exp_prices, exp_cash, exp_holdings

        for opp_id in opps:
            opp = post_turn_state.players[opp_id]
            h = opp.hand_size
            if h <= 0:
                continue

            opp_vals = {c: exp_holdings[opp_id][c] * exp_prices[c] for c in COMPANIES}
            own_best = max(COMPANIES, key=lambda c: opp_vals[c])

            rival_nws = {
                pid: self._calc_nw(exp_cash[pid], exp_holdings[pid], exp_prices)
                for pid, p in post_turn_state.players.items()
                if pid != opp_id and not p.eliminated
            }
            leader_id = max(rival_nws, key=rival_nws.get) if rival_nws else player_id

            target_scores: Dict[str, float] = {}
            for c in COMPANIES:
                if c == own_best and opp_vals[own_best] > 0:
                    target_scores[c] = -1e9
                    continue
                score_c = 0.0
                for pid, p in post_turn_state.players.items():
                    if pid == opp_id or p.eliminated:
                        continue
                    sh = exp_holdings[pid][c]
                    if sh <= 0:
                        continue
                    val = sh * exp_prices[c]
                    mult = 1.6 if pid == leader_id else 1.0
                    if exp_prices[c] <= 800 and exp_cash[pid] < sh * CRASH_CHARGE_PER_SHARE:
                        mult *= 1.8
                    score_c += val * mult
                target_scores[c] = score_c

            attack_target = max(COMPANIES, key=lambda c: target_scores[c])

            p_a = counter.prob_player_holds_face(h, own_best, "A")
            p_b = counter.prob_player_holds_face(h, own_best, "B")
            p_c = counter.prob_player_holds_face(h, attack_target, "C") if attack_target != own_best else 0.0
            p_d = counter.prob_player_holds_face(h, own_best, "D")
            p_e = counter.prob_player_holds_face(h, attack_target, "E") if attack_target != own_best else 0.0

            if cfg_trades:
                self._model_opponent_trades(
                    post_turn_state, opp_id, counter, h, own_best, attack_target,
                    exp_prices, exp_cash, exp_holdings,
                )

            weights = {
                "A": p_a * 1.4,
                "B": p_b * 1.5,
                "C": p_c * 1.5,
                "E": p_e * 1.2,
                "D": p_d * 1.0,
            }
            w_sum = sum(weights.values())
            if w_sum <= 1e-6:
                continue

            p_active = min(0.85, w_sum / max(1.0, w_sum + 0.35))
            norm = {k: (v / w_sum) * p_active for k, v in weights.items()}

            up_delta = (
                norm["A"] * 1000.0
                + (norm["B"] + norm["C"]) * min(1200.0, exp_prices[own_best])
                + (norm["D"] + norm["E"]) * 600.0
            )
            dn_delta = (
                norm["A"] * 100.0
                + (norm["B"] + norm["C"]) * (exp_prices[attack_target] * 0.5)
                + norm["D"] * 300.0
                + norm["E"] * 500.0
            )

            new_up = exp_prices[own_best] + up_delta
            if new_up > 2500.0:
                excess = new_up - 2500.0
                for pid, p in post_turn_state.players.items():
                    if not p.eliminated and exp_holdings[pid][own_best] > 0:
                        exp_cash[pid] += exp_holdings[pid][own_best] * excess
                exp_prices[own_best] = 2500.0
            else:
                exp_prices[own_best] = new_up

            if attack_target != own_best:
                exp_prices[attack_target] = max(100.0, exp_prices[attack_target] - dn_delta)

        my_nw = self._calc_nw(exp_cash[player_id], exp_holdings[player_id], exp_prices)
        best_opp = max(
            (
                self._calc_nw(exp_cash[pid], exp_holdings[pid], exp_prices)
                for pid, p in post_turn_state.players.items()
                if pid != player_id and not p.eliminated
            ),
            default=0.0,
        )
        return my_nw, best_opp, exp_prices, exp_cash, exp_holdings

    def _model_opponent_trades(
        self,
        post_turn_state: GameState,
        opp_id: str,
        counter: CardCounter,
        hand_size: int,
        own_best: str,
        attack_target: str,
        exp_prices: Dict[str, float],
        exp_cash: Dict[str, float],
        exp_holdings: Dict[str, Dict[str, float]],
    ) -> None:
        """Upgrade 4: let the modeled opponent trade before playing.

        - Profit taking / dump: if the opponent holds a stock that still has halve/drop
          cards outstanding and the opponent is likely to be the one dropping it (its own
          E/C cards, or it is the stock they would attack), or it is a post-split stack
          (>= 20 shares near the 1,300 reset price), the opponent sells part of it first.
        - Rotation: the sale proceeds (plus spare cash) are used to buy up to the purchase
          limit of the stock the opponent is expected to pump.
        Mutates exp_cash / exp_holdings in place.
        """
        opp = post_turn_state.players[opp_id]
        pool = max(1, counter.unknown_pool_size)
        cap = PURCHASE_LIMIT_CAP if post_turn_state.options.purchase_limit else 10**9
        bought = 0.0
        for c in COMPANIES:
            sh = exp_holdings[opp_id][c]
            if sh <= 0:
                continue
            price = exp_prices[c]
            dn = counter.downward_cards_against(c)
            severe = dn["halve"] + dn["minus_500"]
            if severe <= 0:
                continue
            # Chance this opponent holds a card that halves/drops c.
            p_holds = hypergeom_at_least_one(pool, severe, hand_size)
            own_severe = counter.remaining_face_count(c, "E") + counter.remaining_face_count(c, "C")
            # Incentive: would they play that card? Strong if c is not their main holding,
            # or if c is the stock they are modeled to attack.
            if c == attack_target and c != own_best:
                incentive = 0.9
            elif own_severe > 0 and c != own_best:
                incentive = 0.6
            else:
                incentive = 0.25
            post_split_stack = sh >= 20 and 1100 <= price <= 1500
            if post_split_stack:
                incentive = max(incentive, 0.75)
            frac = min(1.0, p_holds * incentive)
            if frac <= 0.02:
                continue
            sell = sh * frac
            exp_holdings[opp_id][c] = sh - sell
            exp_cash[opp_id] += sell * price

        # Rotate spare cash into the stock they are expected to pump.
        pump = own_best
        price = exp_prices[pump]
        if price > 0 and bought < cap:
            reserve = 0.0
            affordable = exp_cash[opp_id] - reserve
            if affordable >= price:
                qty = min(cap - bought, affordable // price)
                # Only rotate if the deck bias for the pump stock is not negative.
                if qty > 0 and counter.company_deck_bias(pump, int(price)) >= -0.2:
                    exp_cash[opp_id] -= qty * price
                    exp_holdings[opp_id][pump] += qty

    # ------------------------------------------------------------------
    # v2 risk upgrades
    # ------------------------------------------------------------------
    def _opponents_acting_before_us(self, st: GameState, player_id: str) -> List[str]:
        return self._opponents_until_next_turn(st, player_id)

    def _threat_fraction(self, counter: CardCounter, cid: str, opp_cards: int) -> float:
        """Share of the cards still held by players that can halve or drop cid (-500)."""
        dn = counter.downward_cards_against(cid)
        severe = dn["halve"] + dn["minus_500"] + 0.5 * dn["minus_300"]
        denom = max(1, counter.cards_in_play_remaining() if counter.total_dealt else counter.unknown_pool_size)
        if opp_cards <= 0:
            return 0.0
        # expected threatening cards among the opponents acting before us, normalized
        expected = severe * min(opp_cards, denom) / denom
        return max(0.0, min(1.0, expected / 2.0))

    def _split_risk_adjustments(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
    ) -> Dict[str, float]:
        """Upgrades 1 & 2.

        shared_split: value (dividends + split gain) handed to opponents by splits we trigger,
                      weighted up for the leader / close contenders.
        dump_risk:    expected loss on our post-split stack if an opponent holding a large
                      stack of that stock acts before us and sells high then drops/halves it.
        exposure:     downside from remaining halve/drop cards on stocks we hold after the
                      turn, emphasized for stocks we just split or bought at a high price.
        """
        cfg = self.config
        st = outcome.state
        me = st.players[player_id]
        out = {"shared_split": 0.0, "dump_risk": 0.0, "exposure": 0.0}
        if me.eliminated:
            return out
        opps_before = self._opponents_acting_before_us(st, player_id)
        opp_cards = sum(st.players[o].hand_size for o in opps_before)

        opp_nw_before = {
            pid: p.net_worth(before_state.prices)
            for pid, p in before_state.players.items()
            if pid != player_id and not p.eliminated
        }
        best_opp_before = max(opp_nw_before.values(), default=0.0)
        my_nw_before = before_state.players[player_id].net_worth(before_state.prices)

        split_ids = [sp.company_id for sp in outcome.splits]
        if cfg.shared_split_penalty_weight > 0 and split_ids:
            for cid in split_ids:
                div = sum(d.dividend_per_share for d in outcome.dividends if d.company_id == cid)
                price_before = before_state.prices[cid]
                # Our stake right before the card: the split company is locked for post-trades,
                # so end holdings = 2x the pre-card stake.
                my_sh_before = me.holdings[cid] // 2
                my_gain = my_sh_before * div + (2 * my_sh_before * 1300 - my_sh_before * price_before)
                for pid, nw in opp_nw_before.items():
                    sh = before_state.players[pid].holdings[cid]
                    if sh <= 0:
                        continue
                    gain = sh * div + (2 * sh * 1300 - sh * price_before)
                    # Only the part of an opponent's gain that exceeds our own gain counts as a
                    # relative gift; a split we benefit from at least as much is not penalized.
                    gain = max(0.0, gain - max(0.0, my_gain))
                    if gain <= 0:
                        continue
                    # Leader or close contender (within 15% of the best opponent or of us).
                    ref = max(best_opp_before, my_nw_before, 1.0)
                    if nw >= best_opp_before - 1e-6:
                        w = 1.5
                    elif (best_opp_before - nw) <= 0.15 * ref:
                        w = 1.25
                    else:
                        w = 1.0
                    out["shared_split"] += gain * w
            out["shared_split"] *= cfg.shared_split_penalty_weight

        if cfg.post_split_dump_weight > 0 and split_ids and opps_before:
            for cid in split_ids:
                my_sh = me.holdings[cid]
                if my_sh <= 0:
                    continue
                threat = self._threat_fraction(counter, cid, opp_cards)
                if threat <= 0:
                    continue
                worst_stack = 0.0
                for oid in opps_before:
                    opp_sh = st.players[oid].holdings[cid]
                    # large stack: at least 20 shares after the split, or at least as many as we hold
                    if opp_sh >= 20 or (opp_sh > 0 and opp_sh >= my_sh):
                        worst_stack = max(worst_stack, opp_sh)
                if worst_stack <= 0:
                    continue
                stack_factor = min(1.0, worst_stack / float(worst_stack + my_sh) * 2.0)
                # A dump after a split: sell at ~1300 then drop ~500 (E) or halve to ~600.
                drop = 500.0
                out["dump_risk"] += my_sh * drop * threat * stack_factor
            out["dump_risk"] *= cfg.post_split_dump_weight

        if cfg.downside_exposure_weight > 0 and opp_cards > 0:
            for cid in COMPANIES:
                sh = me.holdings[cid]
                if sh <= 0:
                    continue
                price = st.prices[cid]
                threat = self._threat_fraction(counter, cid, opp_cards)
                if threat <= 0:
                    continue
                emphasis = 1.0 if cid in split_ids else (0.6 if price >= 1600 else 0.25)
                loss_per_share = min(price - 100, 0.5 * price)
                out["exposure"] += sh * loss_per_share * threat * emphasis
            out["exposure"] *= cfg.downside_exposure_weight
        return out

    @staticmethod
    def _calc_nw(cash: float, holdings: Dict[str, float], prices: Dict[str, float]) -> float:
        return cash + sum(holdings[c] * prices[c] for c in COMPANIES)

    def max_opponent_shares_next_turn(
        self,
        state: GameState,
        player_id: str,
        company_id: str,
    ) -> Tuple[int, Dict[str, int]]:
        """Conservative upper bound on shares of company_id each opponent could hold after their next turn.

        Assumes each opponent with cards left liquidates all other holdings at current prices
        and spends all cash + proceeds buying company_id, capped by PURCHASE_LIMIT_CAP when
        options.purchase_limit is True.
        """
        price = max(1, state.prices[company_id])
        cap = PURCHASE_LIMIT_CAP if state.options.purchase_limit else 10**9
        per_opp: Dict[str, int] = {}
        for pid, opp in state.players.items():
            if pid == player_id or opp.eliminated:
                continue
            cur = opp.holdings[company_id]
            if opp.hand_size <= 0:
                per_opp[pid] = cur
                continue
            other_liq = sum(
                opp.holdings[o] * state.prices[o]
                for o in COMPANIES
                if o != company_id and opp.holdings[o] > 0
            )
            max_buy = min(cap, (opp.cash + other_liq) // price)
            per_opp[pid] = cur + max_buy
        return max(per_opp.values(), default=0), per_opp

    def has_safe_superior_majority(
        self,
        state: GameState,
        player_id: str,
        company_id: str,
    ) -> bool:
        """True iff our holding strictly exceeds every opponent's max next-turn holding by a safety margin."""
        me = state.players[player_id]
        my_sh = me.holdings[company_id]
        if my_sh <= 0:
            return False
        worst_opp_max, _ = self.max_opponent_shares_next_turn(state, player_id, company_id)
        if worst_opp_max <= 0:
            return True
        ratio = max(1.0, self.config.majority_safety_ratio)
        min_lead = max(1, int(self.config.majority_safety_min_lead))
        return my_sh >= worst_opp_max * ratio and my_sh >= worst_opp_max + min_lead

    @_gate_upgrades("st")
    def _holding_overlap_terms(
        self,
        st: GameState,
        player_id: str,
    ) -> Tuple[float, float]:
        cfg = self.config
        if (
            cfg.crowded_holding_penalty_weight <= 0.0
            and cfg.exclusivity_bonus_weight <= 0.0
            and cfg.any_opp_overlap_weight <= 0.0
        ):
            return 0.0, 0.0
        # If no turns remain in the game, future crowding doesn't matter
        if st.phase == "finished" or all(
            p.eliminated or p.hand_size <= 0 for p in st.players.values()
        ):
            return 0.0, 0.0
        me = st.players[player_id]
        opps = [
            (pid, p) for pid, p in st.players.items()
            if pid != player_id and not p.eliminated
        ]
        if not opps:
            return 0.0, 0.0
        best_opp_id, best_opp = max(opps, key=lambda kv: kv[1].net_worth(st.prices))
        pl_ov_scale = 1.0 if st.options.purchase_limit else cfg.no_purchase_limit_overlap_scale
        crowded_pen = 0.0
        excl_bonus = 0.0
        for c in COMPANIES:
            my_sh = me.holdings[c]
            if my_sh <= 0:
                continue
            val_c = float(my_sh * st.prices[c])
            opp_sh = sum(p.holdings[c] for _, p in opps)
            leader_sh = best_opp.holdings[c]
            other_frac = opp_sh / (my_sh + opp_sh) if (my_sh + opp_sh) > 0 else 0.0
            leader_frac = leader_sh / (my_sh + leader_sh) if (my_sh + leader_sh) > 0 else 0.0
            if opp_sh > 0:
                safe_maj = (
                    not self._legacy_upgrade_disabled
                    and self.has_safe_superior_majority(st, player_id, c)
                )
                maj_scale = cfg.majority_penalty_scale if safe_maj else 1.0
                if cfg.crowded_holding_penalty_weight > 0.0:
                    crowded_pen += (
                        val_c
                        * cfg.crowded_holding_penalty_weight
                        * (0.4 * other_frac + 0.6 * leader_frac)
                        * maj_scale
                    )
                if cfg.any_opp_overlap_weight > 0.0:
                    crowded_pen += val_c * cfg.any_opp_overlap_weight * pl_ov_scale * other_frac * maj_scale
            if cfg.exclusivity_bonus_weight > 0.0:
                excl_bonus += val_c * cfg.exclusivity_bonus_weight * pl_ov_scale * (1.0 - other_frac)
        return crowded_pen, excl_bonus

    @_gate_upgrades("before_state")
    def _any_opp_help_penalty(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
    ) -> float:
        """Penalize immediate net-worth gains handed to ANY opponent on our turn.

        Discounted by majority_penalty_scale when we hold a safe superior majority in every
        boosted company that the opponent co-holds.
        """
        cfg = self.config
        if cfg.any_opp_help_penalty_weight <= 0.0:
            return 0.0
        st = outcome.state
        split_ids = {sp.company_id for sp in outcome.splits}
        div_ids = {d.company_id for d in outcome.dividends}
        boosted = [
            c for c in COMPANIES
            if st.prices[c] > before_state.prices[c] or c in split_ids or c in div_ids
        ]
        total_pen = 0.0
        for pid, p_before in before_state.players.items():
            if pid == player_id or p_before.eliminated:
                continue
            p_after = st.players[pid]
            if p_after.eliminated:
                continue
            opp_gain = float(p_after.net_worth(st.prices) - p_before.net_worth(before_state.prices))
            if opp_gain <= 0.0:
                continue
            opp_boosted = [c for c in boosted if p_before.holdings[c] > 0]
            if opp_boosted and all(
                self.has_safe_superior_majority(st, player_id, c) for c in opp_boosted
            ):
                scale = cfg.majority_penalty_scale
            else:
                scale = 1.0
            total_pen += opp_gain * scale * cfg.any_opp_help_penalty_weight
        return total_pen

    def _flexible_card_kinds(self) -> Tuple[str, ...]:
        if self.config.strategy == "saboteur":
            # B halves a chosen other company; D drops a chosen other company by 300.
            return ("B", "D")
        # C doubles a chosen other company; E boosts a chosen other company by 600.
        return ("C", "E")

    def _flexible_hold_bonus(self, st: GameState, player_id: str) -> float:
        """Bonus for flexible cards still in hand, decaying as our remaining cards run out."""
        cfg = self.config
        if cfg.flexible_card_hold_weight <= 0.0 or st.phase == "finished":
            return 0.0
        me = st.players[player_id]
        if me.eliminated or me.hand_size <= 0 or not me.hand:
            return 0.0
        kinds = self._flexible_card_kinds()
        held = sum(1 for c in me.hand if c.kind in kinds)
        if held <= 0:
            return 0.0
        # hand_size is cards left AFTER this turn's play. Last card => 0, so no hold value.
        earliness = min(1.0, me.hand_size / 9.0)
        return cfg.flexible_card_hold_weight * held * earliness

    @_gate_upgrades("st")
    def _hand_synergy_bonus(self, st: GameState, player_id: str) -> float:
        """Value post-turn holdings in companies where our remaining hand holds future pump cards,
        strongly favoring solo (or safe-majority) positions to build multi-turn snowballs."""
        cfg = self.config
        if cfg.hand_synergy_weight <= 0.0 or st.phase == "finished":
            return 0.0
        pl_mult = 1.0 if st.options.purchase_limit else 0.0
        if pl_mult <= 0.0:
            return 0.0
        me = st.players[player_id]
        if me.eliminated or not me.hand:
            return 0.0
        opps = [
            p for pid, p in st.players.items()
            if pid != player_id and not p.eliminated
        ]
        bonus = 0.0
        for c in COMPANIES:
            my_sh = me.holdings[c]
            if my_sh <= 0:
                continue
            price = st.prices[c]
            dedicated_gain = 0.0
            flex_gain = 0.0
            for card in me.hand:
                if card.company_id == c:
                    if card.kind == "A":
                        dedicated_gain += 1000.0
                    elif card.kind == "B":
                        dedicated_gain += float(min(1200, price))
                    elif card.kind == "D":
                        dedicated_gain += 600.0
                else:
                    if card.kind == "C":
                        flex_gain += float(min(1200, price)) * 0.25
                    elif card.kind == "E":
                        flex_gain += 600.0 * 0.25
            pump_potential = dedicated_gain + min(600.0, flex_gain)
            if pump_potential <= 0.0:
                continue
            opp_sh = sum(p.holdings[c] for p in opps)
            if opp_sh == 0:
                excl_mult = 1.0
            else:
                my_frac = my_sh / float(my_sh + opp_sh)
                if self.has_safe_superior_majority(st, player_id, c):
                    excl_mult = 0.65 * my_frac
                else:
                    excl_mult = 0.25 * my_frac
            bonus += my_sh * pump_potential * excl_mult * cfg.hand_synergy_weight
        return bonus

    @_gate_upgrades("st")
    def _idle_cash_penalty(
        self,
        st: GameState,
        player_id: str,
        crash_report: CrashRiskReport,
    ) -> float:
        """Penalize idle cash above max(needed_crash_buffer, idle_cash_target_ratio * NW) when turns remain."""
        cfg = self.config
        if cfg.idle_cash_penalty_weight <= 0.0 or st.phase == "finished" or not st.options.purchase_limit:
            return 0.0
        me = st.players[player_id]
        if me.eliminated or me.hand_size <= 0:
            return 0.0
        nw = float(me.net_worth(st.prices))
        if nw <= 0.0:
            return 0.0
        allowed = max(crash_report.needed_crash_buffer, cfg.idle_cash_target_ratio * nw)
        excess = max(0.0, float(me.cash) - allowed)
        return excess * cfg.idle_cash_penalty_weight

    @_gate_upgrades("before_state")
    def _score_outcome(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
        played_card: Optional[Card] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        cfg = self.config
        st = outcome.state
        me_after = st.players[player_id]

        if me_after.eliminated:
            return -1e12, {"eliminated_self": True}

        imm_my_nw = float(me_after.net_worth(st.prices))
        before_best_opp_nw = float(
            max(
                (
                    p.net_worth(before_state.prices)
                    for pid, p in before_state.players.items()
                    if pid != player_id and not p.eliminated
                ),
                default=0,
            )
        )
        after_best_opp_nw = float(
            max(
                (
                    p.net_worth(st.prices)
                    for pid, p in st.players.items()
                    if pid != player_id and not p.eliminated
                ),
                default=0,
            )
        )

        exp_my_nw, exp_best_opp_nw, _ = self._simulate_expected_round(
            st, player_id, counter
        )

        crash_report = self.assess_crash_risk(st, player_id, counter)
        risk_adj = self._split_risk_adjustments(before_state, outcome, player_id, counter)
        v2_penalty = risk_adj["shared_split"] + risk_adj["dump_risk"] + risk_adj["exposure"]
        adj_exp_my_nw = exp_my_nw - crash_report.expected_crash_loss - risk_adj["dump_risk"] - risk_adj["exposure"]

        exp_lead = adj_exp_my_nw - exp_best_opp_nw

        my_div = sum(d.payouts.get(player_id, 0) for d in outcome.dividends)
        if cfg.net_dividend_bonus and outcome.dividends:
            best_opp_div = max(
                (
                    sum(d.payouts.get(pid, 0) for d in outcome.dividends)
                    for pid, p in st.players.items()
                    if pid != player_id and not p.eliminated
                ),
                default=0,
            )
            div_bonus = (my_div - best_opp_div) * cfg.dividend_push_bonus
        else:
            div_bonus = my_div * cfg.dividend_push_bonus
        split_lead_bonus = cfg.split_lead_bonus if outcome.split_put_in_lead else 0.0

        leader_damage = max(0.0, before_best_opp_nw - after_best_opp_nw)
        attack_bonus = leader_damage * cfg.leader_attack_weight * cfg.aggression
        leader_help = max(0.0, after_best_opp_nw - before_best_opp_nw)
        leader_help_pen = leader_help * cfg.leader_help_penalty_weight

        opp_elims = [pid for pid in outcome.eliminated_players if pid != player_id]
        elim_bonus = len(opp_elims) * 8000.0 * cfg.aggression

        progress_mult = 0.5 + counter.game_progress
        upside_bonus = 0.0
        for c in COMPANIES:
            val = me_after.holdings[c] * st.prices[c]
            if val > 0:
                upside_bonus += (
                    val
                    * counter.company_deck_bias(c, st.prices[c])
                    * cfg.card_counting_upside_weight
                    * progress_mult
                )

        invested = sum(me_after.holdings[c] * st.prices[c] for c in COMPANIES)
        conc_bonus = invested * cfg.concentration_bonus * cfg.aggression

        guard_penalty = (
            cfg.crash_guard_penalty
            if (cfg.crash_guard_enabled and crash_report.is_unsafe)
            else 0.0
        )

        crowded_pen, excl_bonus = self._holding_overlap_terms(st, player_id)
        any_opp_help_pen = self._any_opp_help_penalty(before_state, outcome, player_id)
        hand_synergy = self._hand_synergy_bonus(st, player_id)
        flexible_hold = self._flexible_hold_bonus(st, player_id)
        idle_cash_pen = self._idle_cash_penalty(st, player_id, crash_report)
        endgame_rel = 0.0
        if cfg.endgame_relative_boost > 0.0 and (st.phase == "finished" or me_after.hand_size == 0):
            endgame_rel = cfg.endgame_relative_boost * (imm_my_nw - after_best_opp_nw)

        core_nw = 0.80 * adj_exp_my_nw + 0.20 * imm_my_nw
        total_score = (
            core_nw
            + cfg.relative_wealth_weight * exp_lead
            + div_bonus
            + split_lead_bonus
            + attack_bonus
            - leader_help_pen
            - any_opp_help_pen
            + elim_bonus
            + upside_bonus
            + conc_bonus
            + excl_bonus
            - crowded_pen
            + hand_synergy
            + flexible_hold
            - idle_cash_pen
            + endgame_rel
            - guard_penalty
            - risk_adj["shared_split"]
        )

        diag = {
            "immediate_nw": int(imm_my_nw),
            "expected_nw_after_round": round(adj_exp_my_nw, 1),
            "expected_best_opp_nw": round(exp_best_opp_nw, 1),
            "expected_lead": round(exp_lead, 1),
            "my_dividend": my_div,
            "splits": [s.company_id for s in outcome.splits],
            "split_put_in_lead": outcome.split_put_in_lead,
            "leader_damage": round(leader_damage, 1),
            "crash_guard_unsafe": crash_report.is_unsafe,
            "max_crash_prob": round(crash_report.max_crash_prob, 4),
            "expected_crash_loss": round(crash_report.expected_crash_loss, 1),
            "vulnerable_companies": crash_report.vulnerable_companies,
            "shared_split_penalty": round(risk_adj["shared_split"], 1),
            "post_split_dump_risk": round(risk_adj["dump_risk"], 1),
            "downside_exposure": round(risk_adj["exposure"], 1),
            "end_cash": me_after.cash,
            "end_holdings": dict(me_after.holdings),
            "end_prices": dict(st.prices),
        }
        return total_score, diag

    # ------------------------------------------------------------------
    # Saboteur strategy
    # ------------------------------------------------------------------
    def _opponent_nw(self, st: GameState, player_id: str) -> Dict[str, int]:
        return {
            pid: p.net_worth(st.prices)
            for pid, p in st.players.items()
            if pid != player_id and not p.eliminated
        }

    def _crash_victims(self, outcome: TurnOutcome, player_id: str) -> List[str]:
        seen: List[str] = []
        for cr in outcome.crashes:
            if cr.player_id != player_id and cr.player_id not in seen:
                seen.append(cr.player_id)
        return seen

    @_gate_upgrades("before_state")
    def _score_outcome_saboteur(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
        played_card: Optional[Card] = None,
        _skip_target: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        cfg = self.config
        st = outcome.state
        me_after = st.players[player_id]
        if me_after.eliminated:
            return -1e12, {"eliminated_self": True, "crash_guard_unsafe": True}

        my_before = before_state.players[player_id].net_worth(before_state.prices)
        my_after = me_after.net_worth(st.prices)
        own_gain = float(my_after - my_before)

        target_id = None if _skip_target else self._target_player_id(before_state, player_id)
        if target_id is not None:
            return self._score_outcome_saboteur_target(
                before_state, outcome, player_id, counter, played_card, target_id
            )

        opp_before = self._opponent_nw(before_state, player_id)
        opp_after = {
            pid: st.players[pid].net_worth(st.prices) for pid in opp_before
        }
        damage = float(sum(opp_before[pid] - opp_after[pid] for pid in opp_before))
        opp_elims = [pid for pid in opp_before if st.players[pid].eliminated]

        # Expected damage/gain over the opponents' round (card-counting model)
        exp_my, exp_opp_total, exp_damage = self._simulate_expected_round_all(st, player_id, counter)
        crash_report = self.assess_crash_risk(st, player_id, counter)
        risk_adj = self._split_risk_adjustments(before_state, outcome, player_id, counter)

        victims = self._crash_victims(outcome, player_id)
        crash_info: Dict[str, Any] = {}
        forcing_bonus = 0.0
        if cfg.saboteur_crash_value_aware:
            crash_info = self._crash_settlement_info(before_state, outcome, player_id)
            forcing_bonus = cfg.saboteur_forcing_crash_bonus * len(crash_info["forced_surrender_opponents"])
        guard_penalty = (
            cfg.crash_guard_penalty
            if (cfg.crash_guard_enabled and crash_report.is_unsafe)
            else 0.0
        )
        my_div = sum(d.payouts.get(player_id, 0) for d in outcome.dividends)
        if cfg.net_dividend_bonus and outcome.dividends:
            best_opp_div = max(
                (
                    sum(d.payouts.get(pid, 0) for d in outcome.dividends)
                    for pid in opp_before
                    if not st.players[pid].eliminated
                ),
                default=0,
            )
            sab_div_bonus = (my_div - best_opp_div) * cfg.dividend_push_bonus
        else:
            sab_div_bonus = my_div * cfg.dividend_push_bonus

        before_best_opp_nw = float(max(opp_before.values(), default=0))
        after_best_opp_nw = float(max(opp_after.values(), default=0))
        leader_delta = before_best_opp_nw - after_best_opp_nw  # positive = hurt leader, negative = helped leader
        leader_dmg_term = cfg.saboteur_leader_damage_weight * leader_delta

        crowded_pen, excl_bonus = self._holding_overlap_terms(st, player_id)
        any_opp_help_pen = self._any_opp_help_penalty(before_state, outcome, player_id)
        hand_synergy = self._hand_synergy_bonus(st, player_id)
        flexible_hold = self._flexible_hold_bonus(st, player_id)
        idle_cash_pen = self._idle_cash_penalty(st, player_id, crash_report)

        sab_upside = 0.0
        if cfg.saboteur_upside_weight > 0.0:
            progress_mult = 0.5 + counter.game_progress
            for c in COMPANIES:
                val = me_after.holdings[c] * st.prices[c]
                if val > 0:
                    sab_upside += val * counter.company_deck_bias(c, st.prices[c]) * cfg.saboteur_upside_weight * progress_mult

        endgame_rel = 0.0
        if cfg.endgame_relative_boost > 0.0 and (st.phase == "finished" or me_after.hand_size == 0):
            endgame_rel = cfg.endgame_relative_boost * (float(my_after) - after_best_opp_nw)

        score = (
            cfg.saboteur_own_gain_weight * own_gain
            + cfg.saboteur_damage_weight * damage
            + leader_dmg_term
            + cfg.saboteur_expected_damage_weight * exp_damage
            + cfg.saboteur_exp_own_weight * cfg.saboteur_own_gain_weight * (exp_my - my_after)
            + cfg.saboteur_elimination_bonus * len(opp_elims)
            + forcing_bonus
            + sab_div_bonus
            + (cfg.split_lead_bonus if outcome.split_put_in_lead else 0.0)
            + sab_upside
            + excl_bonus
            - crowded_pen
            - any_opp_help_pen
            + hand_synergy
            + flexible_hold
            - idle_cash_pen
            + endgame_rel
            - crash_report.expected_crash_loss
            - guard_penalty
            - risk_adj["shared_split"]
            - risk_adj["dump_risk"]
            - risk_adj["exposure"]
        )
        diag = {
            "immediate_nw": int(my_after),
            "own_nw_gain": int(own_gain),
            "opponents_nw_destroyed": int(damage),
            "expected_future_damage": round(exp_damage, 1),
            "expected_nw_after_round": round(exp_my - crash_report.expected_crash_loss, 1),
            "crashed_opponents": victims,
            "forcing_crash": bool(crash_info.get("forced_surrender_opponents")),
            "forced_surrender_opponents": crash_info.get("forced_surrender_opponents", []),
            "crash_paid_by_opponents": crash_info.get("paid_charge", 0),
            "crash_surrendered_value": crash_info.get("surrendered_value", 0),
            "forcing_crash_bonus": round(forcing_bonus, 1),
            "eliminated_opponents": opp_elims,
            "my_dividend": my_div,
            "splits": [x.company_id for x in outcome.splits],
            "split_put_in_lead": outcome.split_put_in_lead,
            "crash_guard_unsafe": crash_report.is_unsafe,
            "max_crash_prob": round(crash_report.max_crash_prob, 4),
            "expected_crash_loss": round(crash_report.expected_crash_loss, 1),
            "vulnerable_companies": crash_report.vulnerable_companies,
            "shared_split_penalty": round(risk_adj["shared_split"], 1),
            "post_split_dump_risk": round(risk_adj["dump_risk"], 1),
            "downside_exposure": round(risk_adj["exposure"], 1),
            "end_cash": me_after.cash,
            "end_holdings": dict(me_after.holdings),
            "end_prices": dict(st.prices),
        }
        return score, diag

    # ------------------------------------------------------------------
    # SaboteurP: stop one configured target from finishing first
    # ------------------------------------------------------------------
    def _target_player_id(self, state: GameState, player_id: str) -> Optional[str]:
        """Return the id of the configured target if it is in the room and still active."""
        names = {
            str(n).strip().casefold()
            for n in (self.config.target_display_names or [])
            if str(n).strip()
        }
        if not names:
            return None
        if (
            self.config.target_respect_gate
            and self._use_legacy_strategy(state)
        ):
            return None
        for pid in state.turn_order or list(state.players):
            p = state.players.get(pid)
            if p is None or pid == player_id or p.eliminated:
                continue
            if str(p.display_name or "").strip().casefold() in names:
                return pid
        return None

    @staticmethod
    def _target_margin(st: GameState, target_id: str) -> float:
        """Target net worth minus the best net worth among all other non-eliminated players."""
        t = st.players[target_id]
        t_nw = 0.0 if t.eliminated else float(t.net_worth(st.prices))
        others = [
            float(p.net_worth(st.prices))
            for pid, p in st.players.items()
            if pid != target_id and not p.eliminated
        ]
        return t_nw - max(others, default=0.0)

    def _target_strength(self, margin_before: float, progress: float = 1.0) -> float:
        if progress < float(self.config.target_fade_min_progress):
            return 1.0
        fade = float(self.config.target_fade_nw)
        if fade <= 0.0 or margin_before >= 0.0:
            return 1.0
        return max(0.0, 1.0 + margin_before / fade)

    def _score_outcome_saboteur_target(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
        played_card: Optional[Card],
        target_id: str,
    ) -> Tuple[float, Dict[str, Any]]:
        cfg = self.config
        st = outcome.state
        base, diag = self._score_outcome_saboteur(
            before_state, outcome, player_id, counter, played_card=played_card, _skip_target=True,
        )
        margin_before = self._target_margin(before_state, target_id)
        strength = self._target_strength(margin_before, float(counter.game_progress))
        if cfg.target_fade_start_ratio > 0.0:
            target_nw = float(before_state.players[target_id].net_worth(before_state.prices))
            best_other = target_nw - margin_before
            if best_other > 0.0:
                ratio = target_nw / best_other
                start = float(cfg.target_fade_start_ratio)
                end = min(float(cfg.target_fade_end_ratio), start)
                if ratio <= end:
                    relative = 0.0
                elif ratio >= start:
                    relative = 1.0
                else:
                    relative = (ratio - end) / (start - end)
                strength = min(strength, relative)
        if strength <= 0.0:
            diag.update({"target_player": target_id, "target_strength": 0.0})
            return base, diag

        margin_after = self._target_margin(st, target_id)
        margin_delta = margin_after - margin_before  # negative = target lost ground

        t_before = before_state.players[target_id]
        t_after = st.players[target_id]
        target_gain = 0.0
        if not t_after.eliminated:
            target_gain = max(
                0.0,
                float(t_after.net_worth(st.prices) - t_before.net_worth(before_state.prices)),
            )
        target_eliminated = t_after.eliminated and not t_before.eliminated

        cohold = 0.0
        me_after = st.players[player_id]
        if not t_after.eliminated and st.phase != "finished":
            for c in COMPANIES:
                if t_after.holdings[c] > 0 and me_after.holdings[c] > 0:
                    cohold += float(me_after.holdings[c] * st.prices[c])

        target_term = (
            -cfg.target_margin_weight * margin_delta
            - cfg.target_help_penalty_weight * target_gain
            - cfg.target_cohold_penalty_weight * cohold
            + (cfg.target_elimination_bonus if target_eliminated else 0.0)
        )
        base_w = 1.0 - strength * (1.0 - cfg.target_base_score_weight)
        if cfg.target_own_gain_weight:
            before_me = float(before_state.players[player_id].net_worth(before_state.prices))
            target_term += cfg.target_own_gain_weight * (
                float(me_after.net_worth(st.prices)) - before_me
            )
        score = base_w * base + strength * target_term
        # Preserve the full crash guard regardless of the reduced base-score weight.
        if cfg.crash_guard_enabled and diag.get("crash_guard_unsafe"):
            score -= (1.0 - base_w) * cfg.crash_guard_penalty
        diag.update({
            "target_player": target_id,
            "target_strength": round(strength, 3),
            "target_margin_before": round(margin_before, 1),
            "target_margin_after": round(margin_after, 1),
            "target_gain_on_our_turn": round(target_gain, 1),
            "target_cohold_value": round(cohold, 1),
            "target_eliminated_now": target_eliminated,
            "base_saboteur_score": round(base, 1),
        })
        return score, diag

    def _crash_settlement_info(
        self, before_state: GameState, outcome: TurnOutcome, player_id: str
    ) -> Dict[str, Any]:
        """Classify the opponents hit by crashes this turn.

        paid: the opponent had cash >= 200/share, paid the charge and kept the shares; the
              real loss is that charge (already inside the net-worth damage term).
        surrendered: the opponent could not pay and gave up every share of that company; the
              real loss is the forfeited share value (shares x the 100 post-crash price).
        """
        st = outcome.state
        forced: List[str] = []
        paid_charge = 0
        surrendered_value = 0
        for cr in outcome.crashes:
            if cr.player_id == player_id:
                continue
            if cr.outcome == "surrendered":
                surrendered_value += cr.shares_before * st.prices.get(cr.company_id, 100)
                if cr.player_id not in forced:
                    forced.append(cr.player_id)
            else:
                paid_charge += cr.charge
        return {
            "forced_surrender_opponents": forced,
            "paid_charge": paid_charge,
            "surrendered_value": surrendered_value,
        }

    def _select_saboteur(
        self,
        candidates: List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]],
        player_id: str,
    ) -> Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]:
        """Hard rule: if any legal plan crashes >=1 opponent, pick a crash plan.
        Among crash plans: most opponents eliminated, then most NW destroyed, then own NW."""
        alive = [c for c in candidates if not c[1].state.players[player_id].eliminated] or candidates
        if self.config.saboteur_crash_value_aware:
            # No blanket crash override: the normal Saboteur score decides. A crash on an
            # opponent who can pay is worth exactly its real effect (the 200/share charge,
            # the price move, our own exposure); forcing crashes already carry their bonus.
            best = max(alive, key=lambda c: c[2])
            crash_plans = [c for c in alive if c[3].get("crashed_opponents")]
            best[3]["saboteur_forced_crash"] = False
            best[3]["crash_plans_available"] = len(crash_plans)
            return best
        crash_plans = [c for c in alive if c[3].get("crashed_opponents")]
        if crash_plans:
            pool = crash_plans
            if self.config.crash_guard_enabled:
                safe = [c for c in crash_plans if not c[3].get("crash_guard_unsafe")]
                if safe and self.config.saboteur_crash_guard_overrides_crash_rule:
                    pool = safe
                elif safe:
                    # Keep the guard as a tie-breaker preference only when it does not
                    # discard the rule; default False => rule wins, but prefer safe crash
                    # plans among otherwise equal ones via the key below.
                    pass
            def key(c):
                d = c[3]
                safe_flag = 0 if d.get("crash_guard_unsafe") else 1
                return (
                    len(d.get("eliminated_opponents", [])),
                    d.get("opponents_nw_destroyed", 0),
                    d.get("immediate_nw", 0),
                    safe_flag,
                    c[2],
                )
            best = max(pool, key=key)
            best[3]["saboteur_forced_crash"] = True
            best[3]["crash_plans_available"] = len(crash_plans)
            return best
        best = max(alive, key=lambda c: c[2])
        best[3]["saboteur_forced_crash"] = False
        best[3]["crash_plans_available"] = 0
        return best

    def _simulate_expected_round_all(
        self,
        post_turn_state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> Tuple[float, float, float]:
        """Reuse the opponent model; return (exp_my_nw, exp_total_opp_nw, expected damage to opponents)."""
        exp_my, _, exp_prices, exp_cash, exp_holdings = self._simulate_expected_round_full(
            post_turn_state, player_id, counter
        )
        # With opponent_trade_lookahead, exp_cash/exp_holdings include opponents' modeled
        # sells and rotations; otherwise they are the unchanged post-turn positions.
        total_now = 0.0
        total_exp = 0.0
        for pid, p in post_turn_state.players.items():
            if pid == player_id or p.eliminated:
                continue
            total_now += p.net_worth(post_turn_state.prices)
            if self.config.opponent_trade_lookahead:
                total_exp += self._calc_nw(exp_cash[pid], exp_holdings[pid], exp_prices)
            else:
                total_exp += p.cash + sum(p.holdings[c] * exp_prices[c] for c in COMPANIES)
        return exp_my, total_exp, total_now - total_exp
