"""Exact canonical La Bolsa (lb-1) rules simulator."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .models import (
    COMPANIES,
    Card,
    CrashEvent,
    DividendEvent,
    GameState,
    SplitEvent,
    Trade,
    TurnOutcome,
    TurnPlan,
)

# Canonical 68-card deck: 17 cards per company.
DECK_COUNTS_PER_COMPANY: Dict[str, int] = {
    "A": 3,
    "B": 3,
    "C": 3,
    "D": 4,
    "E": 4,
}
MIN_PRICE = 100
MAX_PRICE = 2500
SPLIT_RESET_PRICE = 1300
CRASH_CHARGE_PER_SHARE = 200
PURCHASE_LIMIT_CAP = 10


class RuleViolation(ValueError):
    """Raised when a trade or card play violates canonical lb-1 rules."""


def build_full_deck() -> List[Card]:
    deck: List[Card] = []
    for comp in COMPANIES:
        for kind, count in DECK_COUNTS_PER_COMPANY.items():
            for idx in range(1, count + 1):
                deck.append(Card(id=f"{comp}:{kind}:{idx}", company_id=comp, kind=kind))
    return deck


def compute_raw_price_changes(
    prices: Dict[str, int],
    card: Card,
    target_company_id: Optional[str],
) -> Tuple[Dict[str, int], List[str]]:
    """Return (raw_prices_for_affected, affected_company_ids) per lb-1 rules."""
    own = card.company_id
    kind = card.kind

    if kind == "A":
        if target_company_id is not None:
            raise RuleViolation("Kind A card must not specify targetCompanyId")
        raw: Dict[str, int] = {own: prices[own] + 1000}
        affected = [own]
        for c in COMPANIES:
            if c != own:
                raw[c] = prices[c] - 100
                affected.append(c)
        return raw, affected

    if target_company_id is None or target_company_id not in COMPANIES:
        raise RuleViolation(f"Kind {kind} requires a valid targetCompanyId")
    if target_company_id == own:
        raise RuleViolation(f"Kind {kind} requires targetCompanyId != {own}")

    if kind == "B":
        raw = {own: prices[own] * 2, target_company_id: prices[target_company_id] // 2}
    elif kind == "C":
        raw = {target_company_id: prices[target_company_id] * 2, own: prices[own] // 2}
    elif kind == "D":
        raw = {own: prices[own] + 600, target_company_id: prices[target_company_id] - 300}
    elif kind == "E":
        raw = {target_company_id: prices[target_company_id] + 600, own: prices[own] - 500}
    else:
        raise RuleViolation(f"Unknown card kind: {kind}")

    return raw, [own, target_company_id]


def round_displayed_price(raw: int) -> int:
    """Floor to nearest 100, then clamp to [100, 2500]."""
    floored = (math.floor(raw / 100.0)) * 100
    if floored < MIN_PRICE:
        return MIN_PRICE
    if floored > MAX_PRICE:
        return MAX_PRICE
    return int(floored)


class RulesEngine:
    """Stateless canonical lb-1 rules engine."""

    @staticmethod
    def apply_trade(state: GameState, player_id: str, trade: Trade, is_post_trade: bool = False) -> None:
        if trade.shares <= 0:
            raise RuleViolation("Trade shares must be positive")
        if trade.company_id not in COMPANIES:
            raise RuleViolation(f"Invalid company: {trade.company_id}")
        player = state.players[player_id]
        if player.eliminated:
            raise RuleViolation("Eliminated player cannot trade")
        if is_post_trade and trade.company_id in state.affected_companies:
            raise RuleViolation(f"AFFECTED_COMPANY: {trade.company_id} locked in post-trade")

        price = state.prices[trade.company_id]
        if trade.side == "buy":
            if state.options.purchase_limit:
                if state.purchased_this_turn + trade.shares > PURCHASE_LIMIT_CAP:
                    raise RuleViolation(
                        f"PURCHASE_LIMIT: {state.purchased_this_turn} + {trade.shares} > {PURCHASE_LIMIT_CAP}"
                    )
            cost = trade.shares * price
            if player.cash < cost:
                raise RuleViolation(f"Insufficient cash: have {player.cash}, need {cost}")
            player.cash -= cost
            player.holdings[trade.company_id] += trade.shares
            state.purchased_this_turn += trade.shares
        elif trade.side == "sell":
            held = player.holdings[trade.company_id]
            if held < trade.shares:
                raise RuleViolation(f"Insufficient shares: have {held}, want to sell {trade.shares}")
            player.holdings[trade.company_id] -= trade.shares
            player.cash += trade.shares * price
        else:
            raise RuleViolation(f"Unknown trade side: {trade.side}")

    @staticmethod
    def apply_card(
        state: GameState,
        player_id: str,
        card: Card,
        target_company_id: Optional[str] = None,
        crash_priority_orders: Optional[Dict[str, List[str]]] = None,
        consume_from_hand: bool = True,
    ) -> Tuple[List[DividendEvent], List[SplitEvent], List[CrashEvent], List[str], List[str]]:
        player = state.players[player_id]
        if player.eliminated:
            raise RuleViolation("Eliminated player cannot play a card")

        if consume_from_hand:
            if player.hand:
                idx = next((i for i, c in enumerate(player.hand) if c.id == card.id), None)
                if idx is None:
                    raise RuleViolation(f"Card {card.id} not in player's hand")
                player.hand.pop(idx)
            if player.hand_size <= 0:
                raise RuleViolation("Player has no cards left to play")
            player.hand_size -= 1

        raw_map, affected = compute_raw_price_changes(state.prices, card, target_company_id)
        state.affected_companies = list(affected)

        dividends: List[DividendEvent] = []
        splits: List[SplitEvent] = []
        crashes: List[CrashEvent] = []
        crashed_companies: List[str] = []

        # Step 1 (Q4): Dividends & Splits BEFORE crash settlements
        for cid in affected:
            raw = raw_map[cid]
            if raw > MAX_PRICE:
                div_per_share = raw - MAX_PRICE
                payouts: Dict[str, int] = {}
                for pid in state.turn_order:
                    p = state.players[pid]
                    if p.eliminated:
                        continue
                    sh = p.holdings[cid]
                    if sh > 0:
                        amt = sh * div_per_share
                        p.cash += amt
                        payouts[pid] = amt
                dividends.append(
                    DividendEvent(
                        company_id=cid,
                        dividend_per_share=div_per_share,
                        payouts=payouts,
                    )
                )
                if state.options.splits:
                    holders_after: Dict[str, int] = {}
                    for pid in state.turn_order:
                        p = state.players[pid]
                        if p.eliminated:
                            continue
                        if p.holdings[cid] > 0:
                            p.holdings[cid] *= 2
                            holders_after[pid] = p.holdings[cid]
                    state.prices[cid] = SPLIT_RESET_PRICE
                    splits.append(
                        SplitEvent(
                            company_id=cid,
                            reset_price=SPLIT_RESET_PRICE,
                            holders_after=holders_after,
                        )
                    )
                else:
                    state.prices[cid] = MAX_PRICE
            elif raw < MIN_PRICE:
                state.prices[cid] = MIN_PRICE
                crashed_companies.append(cid)
            else:
                state.prices[cid] = round_displayed_price(raw)

        # Step 2: Crash settlements ($200/share)
        if crashed_companies:
            orders = crash_priority_orders or {}
            for pid in state.turn_order:
                p = state.players[pid]
                if p.eliminated:
                    continue
                held_crashed = [c for c in crashed_companies if p.holdings[c] > 0]
                if not held_crashed:
                    continue
                if len(held_crashed) > 1 and pid in orders:
                    order = [c for c in orders[pid] if c in held_crashed]
                    for c in held_crashed:
                        if c not in order:
                            order.append(c)
                else:
                    # Default greedy order: protect highest-value holding first (or lowest charge first if cash tight)
                    order = sorted(held_crashed, key=lambda c: (-p.holdings[c], c))

                for cid in order:
                    sh = p.holdings[cid]
                    charge = sh * CRASH_CHARGE_PER_SHARE
                    if p.cash >= charge:
                        p.cash -= charge
                        crashes.append(
                            CrashEvent(
                                company_id=cid,
                                player_id=pid,
                                outcome="paid",
                                charge=charge,
                                shares_before=sh,
                                shares_after=sh,
                            )
                        )
                    else:
                        p.holdings[cid] = 0
                        crashes.append(
                            CrashEvent(
                                company_id=cid,
                                player_id=pid,
                                outcome="surrendered",
                                charge=0,
                                shares_before=sh,
                                shares_after=0,
                            )
                        )

        # Step 3: Eliminations (0 cash and 0 shares across all 4 companies)
        eliminated_now: List[str] = []
        for pid in state.turn_order:
            p = state.players[pid]
            if p.eliminated:
                continue
            total_shares = sum(p.holdings[c] for c in COMPANIES)
            if p.cash == 0 and total_shares == 0:
                p.eliminated = True
                p.hand_size = 0
                p.hand.clear()
                eliminated_now.append(pid)

        state.phase = "post-trade" if (not player.eliminated and player.hand_size > 0) else "ended"
        return dividends, splits, crashes, eliminated_now, affected

    @staticmethod
    def advance_turn(state: GameState) -> None:
        """Advance active_player_id to the next surviving player with cards left."""
        n = len(state.turn_order)
        if n == 0:
            return
        try:
            cur_idx = state.turn_order.index(state.active_player_id)
        except ValueError:
            cur_idx = -1
        for offset in range(1, n + 1):
            nxt = state.turn_order[(cur_idx + offset) % n]
            p = state.players[nxt]
            if not p.eliminated and p.hand_size > 0:
                state.active_player_id = nxt
                state.phase = "pre-trade"
                state.affected_companies = []
                state.purchased_this_turn = 0
                return
        state.phase = "finished"

    @classmethod
    def simulate_turn(
        cls,
        state: GameState,
        player_id: str,
        plan: TurnPlan,
        consume_from_hand: bool = True,
    ) -> TurnOutcome:
        """Simulate a full turn plan on a cloned GameState without mutating input."""
        st = state.clone()
        st.active_player_id = player_id
        st.phase = "pre-trade"
        st.affected_companies = []
        st.purchased_this_turn = 0

        for t in plan.pre_trades:
            cls.apply_trade(st, player_id, t, is_post_trade=False)

        card = Card.from_id(plan.card_id)
        crash_orders = (
            {player_id: plan.crash_priority_order} if plan.crash_priority_order else None
        )
        dividends, splits, crashes, eliminated, affected = cls.apply_card(
            st,
            player_id,
            card,
            target_company_id=plan.target_company_id,
            crash_priority_orders=crash_orders,
            consume_from_hand=consume_from_hand,
        )

        # Post-trades only if player is alive and still has >= 1 card in hand
        if plan.post_trades:
            if st.players[player_id].eliminated or st.players[player_id].hand_size == 0:
                raise RuleViolation("Post-trade not allowed on final card or after elimination")
            for t in plan.post_trades:
                cls.apply_trade(st, player_id, t, is_post_trade=True)

        # Check chat rule: did a split happen this turn that puts us strictly ahead of everyone?
        split_put_in_lead = bool(splits) and st.is_strict_leader(player_id)

        if plan.end_turn:
            cls.advance_turn(st)

        return TurnOutcome(
            state=st,
            dividends=dividends,
            splits=splits,
            crashes=crashes,
            eliminated_players=eliminated,
            affected_companies=affected,
            split_put_in_lead=split_put_in_lead,
        )
