"""Deterministic aggressive decision engine for La Bolsa (lb-1)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .card_counter import CardCounter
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


class DecisionEngine:
    """
    Code-only deterministic La Bolsa decision engine.
    Enumerates legal (pre_trades, card, target, post_trades) candidates, simulates each
    with canonical lb-1 rules, models a full round of opponent turns via exact card
    counting, enforces the Hard Crash Guard, and picks the highest-scoring aggressive play.
    """

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()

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
                        score, diag = self._score_outcome_saboteur(state, outcome, player_id, counter)
                    else:
                        score, diag = self._score_outcome(
                            before_state=state,
                            outcome=outcome,
                            player_id=player_id,
                            counter=counter,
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
            for other in unlocked:
                if other == best_u or me.holdings[other] <= 0:
                    continue
                cash_after = me.cash + me.holdings[other] * prices[other]
                max_b = min(rem_cap, cash_after // prices[best_u])
                if max_b > 0:
                    candidates.append(
                        [Trade("sell", other, me.holdings[other]), Trade("buy", best_u, max_b)]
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
            return my_nw, best_opp, exp_prices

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
        return my_nw, best_opp, exp_prices

    @staticmethod
    def _calc_nw(cash: float, holdings: Dict[str, float], prices: Dict[str, float]) -> float:
        return cash + sum(holdings[c] * prices[c] for c in COMPANIES)

    def _score_outcome(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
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
        adj_exp_my_nw = exp_my_nw - crash_report.expected_crash_loss

        exp_lead = adj_exp_my_nw - exp_best_opp_nw

        my_div = sum(d.payouts.get(player_id, 0) for d in outcome.dividends)
        div_bonus = my_div * cfg.dividend_push_bonus
        split_lead_bonus = cfg.split_lead_bonus if outcome.split_put_in_lead else 0.0

        leader_damage = max(0.0, before_best_opp_nw - after_best_opp_nw)
        attack_bonus = leader_damage * cfg.leader_attack_weight * cfg.aggression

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

        core_nw = 0.80 * adj_exp_my_nw + 0.20 * imm_my_nw
        total_score = (
            core_nw
            + cfg.relative_wealth_weight * exp_lead
            + div_bonus
            + split_lead_bonus
            + attack_bonus
            + elim_bonus
            + upside_bonus
            + conc_bonus
            - guard_penalty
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

    def _score_outcome_saboteur(
        self,
        before_state: GameState,
        outcome: TurnOutcome,
        player_id: str,
        counter: CardCounter,
    ) -> Tuple[float, Dict[str, Any]]:
        cfg = self.config
        st = outcome.state
        me_after = st.players[player_id]
        if me_after.eliminated:
            return -1e12, {"eliminated_self": True, "crash_guard_unsafe": True}

        my_before = before_state.players[player_id].net_worth(before_state.prices)
        my_after = me_after.net_worth(st.prices)
        own_gain = float(my_after - my_before)

        opp_before = self._opponent_nw(before_state, player_id)
        opp_after = {
            pid: st.players[pid].net_worth(st.prices) for pid in opp_before
        }
        damage = float(sum(opp_before[pid] - opp_after[pid] for pid in opp_before))
        opp_elims = [pid for pid in opp_before if st.players[pid].eliminated]

        # Expected damage/gain over the opponents' round (card-counting model)
        exp_my, exp_opp_total, exp_damage = self._simulate_expected_round_all(st, player_id, counter)
        crash_report = self.assess_crash_risk(st, player_id, counter)

        victims = self._crash_victims(outcome, player_id)
        guard_penalty = (
            cfg.crash_guard_penalty
            if (cfg.crash_guard_enabled and crash_report.is_unsafe)
            else 0.0
        )
        my_div = sum(d.payouts.get(player_id, 0) for d in outcome.dividends)

        score = (
            cfg.saboteur_own_gain_weight * own_gain
            + cfg.saboteur_damage_weight * damage
            + cfg.saboteur_expected_damage_weight * exp_damage
            + 0.25 * cfg.saboteur_own_gain_weight * (exp_my - my_after)
            + cfg.saboteur_elimination_bonus * len(opp_elims)
            + my_div * cfg.dividend_push_bonus
            + (cfg.split_lead_bonus if outcome.split_put_in_lead else 0.0)
            - crash_report.expected_crash_loss
            - guard_penalty
        )
        diag = {
            "immediate_nw": int(my_after),
            "own_nw_gain": int(own_gain),
            "opponents_nw_destroyed": int(damage),
            "expected_future_damage": round(exp_damage, 1),
            "expected_nw_after_round": round(exp_my - crash_report.expected_crash_loss, 1),
            "crashed_opponents": victims,
            "eliminated_opponents": opp_elims,
            "my_dividend": my_div,
            "splits": [x.company_id for x in outcome.splits],
            "split_put_in_lead": outcome.split_put_in_lead,
            "crash_guard_unsafe": crash_report.is_unsafe,
            "max_crash_prob": round(crash_report.max_crash_prob, 4),
            "expected_crash_loss": round(crash_report.expected_crash_loss, 1),
            "vulnerable_companies": crash_report.vulnerable_companies,
            "end_cash": me_after.cash,
            "end_holdings": dict(me_after.holdings),
            "end_prices": dict(st.prices),
        }
        return score, diag

    def _select_saboteur(
        self,
        candidates: List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]],
        player_id: str,
    ) -> Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]:
        """Hard rule: if any legal plan crashes >=1 opponent, pick a crash plan.
        Among crash plans: most opponents eliminated, then most NW destroyed, then own NW."""
        alive = [c for c in candidates if not c[1].state.players[player_id].eliminated] or candidates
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
        exp_my, _, exp_prices = self._simulate_expected_round(post_turn_state, player_id, counter)
        # _simulate_expected_round returns prices only; approximate opponent totals from
        # current holdings valued at expected prices (opponents' own trades ignored).
        total_now = 0.0
        total_exp = 0.0
        for pid, p in post_turn_state.players.items():
            if pid == player_id or p.eliminated:
                continue
            total_now += p.net_worth(post_turn_state.prices)
            total_exp += p.cash + sum(p.holdings[c] * exp_prices[c] for c in COMPANIES)
        return exp_my, total_exp, total_now - total_exp
