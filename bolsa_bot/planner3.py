"""3-player belief-based determinized multi-turn planner for La Bolsa (lb-1).

Exploits the exact 3-player game structure:
- Only 2 opponents, each dealt exactly A=2, B+C=3, D+E=5 (10 cards).
- Exact quota-constrained belief sampling over (hand[opp1], hand[opp2]) from the
  publicly played cards per opponent + viewer known hand.
- Common-Random-Numbers (CRN) determinized lookahead over 2-3 full rounds
  (reaching exact game end in turns 8-10).
- Rank-based leaf scoring estimating P(finish #1) = P(beat opp1) * P(beat opp2)
  using projected net worth (current NW + remaining hand potential).
- Anytime wall-clock time budget and deterministic seeding.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

from .card_counter import CardCounter
from .models import COMPANIES, Card, GameState, Trade, TurnOutcome, TurnPlan
from .rules import (
    CRASH_CHARGE_PER_SHARE,
    PURCHASE_LIMIT_CAP,
    RulesEngine,
    RuleViolation,
)

if TYPE_CHECKING:
    from .engine import BotConfig, DecisionEngine


DEAL_QUOTA_A = 2
DEAL_QUOTA_BC = 3
DEAL_QUOTA_DE = 5


@dataclass(frozen=True)
class RolloutStyle:
    """Parameters for the fast internal rollout policy."""
    name: str
    own_gain_w: float
    opp_damage_w: float
    overlap_w: float
    synergy_w: float
    crash_risk_w: float
    idle_cash_w: float
    target_cash_ratio: float
    early_abc_bonus: float
    post_buy_enabled: bool
    noise_scale: float = 0.0


STYLE_A = RolloutStyle(
    name="style_a",
    own_gain_w=1.0,
    opp_damage_w=0.35,
    overlap_w=0.22,
    synergy_w=0.38,
    crash_risk_w=0.85,
    idle_cash_w=0.18,
    target_cash_ratio=0.07,
    early_abc_bonus=1800.0,
    post_buy_enabled=True,
    noise_scale=0.025,
)

STYLE_B = RolloutStyle(
    name="style_b",
    own_gain_w=1.0,
    opp_damage_w=0.82,
    overlap_w=0.25,
    synergy_w=0.34,
    crash_risk_w=1.0,
    idle_cash_w=0.10,
    target_cash_ratio=0.10,
    early_abc_bonus=1200.0,
    post_buy_enabled=False,
    noise_scale=0.025,
)

SELF_STYLE = RolloutStyle(
    name="self",
    own_gain_w=1.0,
    opp_damage_w=0.55,
    overlap_w=0.26,
    synergy_w=0.45,
    crash_risk_w=1.15,
    idle_cash_w=0.16,
    target_cash_ratio=0.07,
    early_abc_bonus=900.0,
    post_buy_enabled=True,
    noise_scale=0.0,
)


def _deterministic_turn_seed(
    base_seed: int,
    state: GameState,
    player_id: str,
    played_count: int,
) -> int:
    me = state.players[player_id]
    parts = [
        str(base_seed),
        str(played_count),
        player_id,
        ",".join(f"{c}:{state.prices[c]}" for c in COMPANIES),
        ",".join(sorted(c.id for c in me.hand)),
        ",".join(f"{pid}:{state.players[pid].cash}:{state.players[pid].hand_size}" for pid in state.turn_order),
    ]
    raw = "|".join(parts).encode("utf-8")
    return zlib.crc32(raw) & 0xFFFFFFFF


class BeliefSampler3P:
    """Samples joint opponent hands consistent with 3p deal quotas (A=2, B+C=3, D+E=5)."""

    def __init__(self, state: GameState, viewer_id: str, counter: CardCounter) -> None:
        self.viewer_id = viewer_id
        self.opponents = [
            pid
            for pid in state.turn_order
            if pid != viewer_id and not state.players[pid].eliminated and state.players[pid].hand_size > 0
        ]
        self.hand_sizes = {pid: state.players[pid].hand_size for pid in self.opponents}
        self.unknown_cards: List[Card] = list(counter.unknown_cards)
        self.pool_a = [c for c in self.unknown_cards if c.kind == "A"]
        self.pool_bc = [c for c in self.unknown_cards if c.kind in ("B", "C")]
        self.pool_de = [c for c in self.unknown_cards if c.kind in ("D", "E")]

        self.quotas: Optional[Dict[str, Tuple[int, int, int]]] = None
        by_p = getattr(counter, "played_by_player", None) or {}
        if self.opponents:
            cand_quotas: Dict[str, Tuple[int, int, int]] = {}
            ok = True
            tot_a = tot_bc = tot_de = 0
            for pid in self.opponents:
                played_ids = by_p.get(pid, [])
                if len(played_ids) + self.hand_sizes[pid] != 10:
                    ok = False
                    break
                pa = pbc = pde = 0
                for cid in played_ids:
                    parts = cid.split(":")
                    if len(parts) < 2:
                        ok = False
                        break
                    k = parts[1]
                    if k == "A":
                        pa += 1
                    elif k in ("B", "C"):
                        pbc += 1
                    elif k in ("D", "E"):
                        pde += 1
                ra = DEAL_QUOTA_A - pa
                rbc = DEAL_QUOTA_BC - pbc
                rde = DEAL_QUOTA_DE - pde
                if ra < 0 or rbc < 0 or rde < 0 or (ra + rbc + rde) != self.hand_sizes[pid]:
                    ok = False
                    break
                cand_quotas[pid] = (ra, rbc, rde)
                tot_a += ra
                tot_bc += rbc
                tot_de += rde
            if ok and tot_a <= len(self.pool_a) and tot_bc <= len(self.pool_bc) and tot_de <= len(self.pool_de):
                self.quotas = cand_quotas

    def sample_hands(self, rng: random.Random) -> Dict[str, List[Card]]:
        if not self.opponents:
            return {}
        if self.quotas is not None:
            pa = list(self.pool_a)
            pbc = list(self.pool_bc)
            pde = list(self.pool_de)
            rng.shuffle(pa)
            rng.shuffle(pbc)
            rng.shuffle(pde)
            ia = ibc = ide = 0
            out: Dict[str, List[Card]] = {}
            for pid in self.opponents:
                ra, rbc, rde = self.quotas[pid]
                hand = pa[ia : ia + ra] + pbc[ibc : ibc + rbc] + pde[ide : ide + rde]
                ia += ra
                ibc += rbc
                ide += rde
                out[pid] = hand
            return out

        pool = list(self.unknown_cards)
        rng.shuffle(pool)
        idx = 0
        out = {}
        for pid in self.opponents:
            sz = min(self.hand_sizes[pid], len(pool) - idx)
            out[pid] = pool[idx : idx + sz]
            idx += sz
        return out


def _boosted_and_dumped(card: Card, target: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    k = card.kind
    if k == "A":
        return card.company_id, None
    if k in ("B", "D"):
        return card.company_id, target
    return target, card.company_id


def _upward_companies_in_hand(hand: Sequence[Card], exclude_card_id: Optional[str] = None) -> Tuple[Set[str], bool]:
    specific: Set[str] = set()
    has_flex = False
    for c in hand:
        if exclude_card_id is not None and c.id == exclude_card_id:
            continue
        if c.kind in ("A", "B", "D"):
            specific.add(c.company_id)
        elif c.kind in ("C", "E"):
            has_flex = True
    return specific, has_flex


def _fast_choose_turn(
    state: GameState,
    actor_id: str,
    style: RolloutStyle,
    rng: Optional[random.Random] = None,
) -> TurnPlan:
    actor = state.players[actor_id]
    hand = actor.hand
    if not hand:
        raise ValueError("Empty hand in rollout")

    unique_cards: List[Card] = []
    seen_faces: Set[str] = set()
    for c in hand:
        if c.face_id not in seen_faces:
            seen_faces.add(c.face_id)
            unique_cards.append(c)

    opps = [pid for pid in state.turn_order if pid != actor_id and not state.players[pid].eliminated]
    start_my_nw = float(actor.net_worth(state.prices))
    opp_nws_before = {o: float(state.players[o].net_worth(state.prices)) for o in opps}
    leader_opp = max(opps, key=lambda o: opp_nws_before[o]) if opps else None
    start_best_opp_nw = opp_nws_before[leader_opp] if leader_opp else 0.0

    rem_after = actor.hand_size - 1
    eff_opp_dmg_w = style.opp_damage_w
    if style.name == "self" and rem_after <= 3 and start_my_nw < start_best_opp_nw:
        eff_opp_dmg_w = max(eff_opp_dmg_w, 0.85)

    purchase_limit = state.options.purchase_limit
    best_plan: Optional[TurnPlan] = None
    best_score = -1e18

    for card in unique_cards:
        if card.kind == "A":
            targets: List[Optional[str]] = [None]
        elif card.kind in ("B", "D"):
            others = [c for c in COMPANIES if c != card.company_id]
            opp_held = [c for c in others if any(state.players[o].holdings[c] > 0 for o in opps)]
            if opp_held:
                opp_held.sort(
                    key=lambda c: (
                        -(state.players[leader_opp].holdings[c] * state.prices[c] if leader_opp else 0),
                        -sum(state.players[o].holdings[c] * state.prices[c] for o in opps),
                    )
                )
                targets = list(opp_held[:2])
                if all(actor.holdings[c] > 0 for c in targets):
                    extra = [c for c in others if c not in targets]
                    if extra:
                        targets.append(extra[0])
            else:
                others.sort(key=lambda c: (actor.holdings[c] > 0, -state.prices[c]))
                targets = [others[0]]
        else:
            targets = [c for c in COMPANIES if c != card.company_id]

        spec_up, has_flex = _upward_companies_in_hand(hand, exclude_card_id=card.id)

        for target in targets:
            boosted, dumped = _boosted_and_dumped(card, target)
            pre_options: List[List[Trade]] = []

            def _make_pre(keep_set: Set[str]) -> List[Trade]:
                trades: List[Trade] = []
                sim_cash = actor.cash
                if dumped and actor.holdings[dumped] > 0:
                    sh = actor.holdings[dumped]
                    trades.append(Trade(side="sell", company_id=dumped, shares=sh))
                    sim_cash += sh * state.prices[dumped]
                for c in COMPANIES:
                    if c == boosted or c == dumped or c in keep_set:
                        continue
                    sh = actor.holdings[c]
                    if sh > 0:
                        trades.append(Trade(side="sell", company_id=c, shares=sh))
                        sim_cash += sh * state.prices[c]
                if boosted:
                    bp = state.prices[boosted]
                    max_q = sim_cash // bp
                    if purchase_limit:
                        max_q = min(max_q, PURCHASE_LIMIT_CAP)
                    if max_q > 0:
                        trades.append(Trade(side="buy", company_id=boosted, shares=max_q))
                return trades

            keep_syn = {
                c
                for c in COMPANIES
                if c != dumped and actor.holdings[c] > 0 and (c in spec_up or (has_flex and c == boosted))
            }
            if purchase_limit and boosted:
                need = PURCHASE_LIMIT_CAP * state.prices[boosted]
                avail = actor.cash + (actor.holdings[dumped] * state.prices[dumped] if dumped else 0)
                if avail >= need:
                    for c in COMPANIES:
                        if c != dumped and actor.holdings[c] > 0:
                            opp_sh = sum(state.players[o].holdings[c] for o in opps)
                            if opp_sh == 0 or c in spec_up:
                                keep_syn.add(c)
            p1 = _make_pre(keep_syn)
            pre_options.append(p1)

            if keep_syn - ({boosted} if boosted else set()):
                p2 = _make_pre(set())
                if p2 != p1:
                    pre_options.append(p2)

            for pre_trades in pre_options:
                base_plan = TurnPlan(
                    pre_trades=pre_trades,
                    card_id=card.id,
                    target_company_id=target,
                    post_trades=[],
                    end_turn=False,
                )
                try:
                    mid = RulesEngine.simulate_turn(state, actor_id, base_plan)
                except RuleViolation:
                    continue

                post_options: List[List[Trade]] = [[]]
                st_mid = mid.state
                me_mid = st_mid.players[actor_id]
                if style.post_buy_enabled and not me_mid.eliminated and rem_after > 0:
                    rem_cap = (PURCHASE_LIMIT_CAP - st_mid.purchased_this_turn) if purchase_limit else 10**9
                    if rem_cap > 0 and me_mid.cash >= 100:
                        vuln_shares = sum(
                            me_mid.holdings[c]
                            for c in COMPANIES
                            if me_mid.holdings[c] > 0 and st_mid.prices[c] <= 500
                        )
                        spendable = me_mid.cash - vuln_shares * CRASH_CHARGE_PER_SHARE
                        if spendable >= 100:
                            unblocked = [c for c in COMPANIES if c not in st_mid.affected_companies]
                            best_buy_c = None
                            best_buy_v = -1e9
                            for c in unblocked:
                                pr = st_mid.prices[c]
                                if spendable < pr:
                                    continue
                                opp_sh = sum(st_mid.players[o].holdings[c] for o in opps if not st_mid.players[o].eliminated)
                                v = 0.0
                                if c in spec_up:
                                    v += 3.0
                                elif has_flex:
                                    v += 1.0
                                if opp_sh == 0:
                                    v += 1.5
                                else:
                                    v -= 1.0
                                if 500 <= pr <= 1500:
                                    v += 0.6
                                elif pr < 500:
                                    v -= 1.2
                                if v > best_buy_v:
                                    best_buy_v = v
                                    best_buy_c = c
                            if best_buy_c is not None and best_buy_v > 0.5:
                                q = min(rem_cap, spendable // st_mid.prices[best_buy_c])
                                if q > 0:
                                    post_options.append([Trade(side="buy", company_id=best_buy_c, shares=q)])

                for post_trades in post_options:
                    full_plan = TurnPlan(
                        pre_trades=pre_trades,
                        card_id=card.id,
                        target_company_id=target,
                        post_trades=post_trades,
                        end_turn=True,
                    )
                    try:
                        out = RulesEngine.simulate_turn(state, actor_id, full_plan)
                    except RuleViolation:
                        continue

                    st_end = out.state
                    me_end = st_end.players[actor_id]
                    if me_end.eliminated:
                        sc = -1e12
                    else:
                        end_my_nw = float(me_end.net_worth(st_end.prices))
                        end_best_opp_nw = max(
                            (
                                float(st_end.players[o].net_worth(st_end.prices))
                                for o in opps
                                if not st_end.players[o].eliminated
                            ),
                            default=0.0,
                        )
                        own_gain = end_my_nw - start_my_nw
                        opp_dmg = start_best_opp_nw - end_best_opp_nw

                        ov_pen = 0.0
                        syn_bonus = 0.0
                        crash_pen = 0.0
                        for c in COMPANIES:
                            sh = me_end.holdings[c]
                            if sh <= 0:
                                continue
                            pr = st_end.prices[c]
                            val = sh * pr
                            opp_sh = sum(
                                st_end.players[o].holdings[c]
                                for o in opps
                                if not st_end.players[o].eliminated
                            )
                            if opp_sh > 0:
                                mult = 0.35 if (sh >= opp_sh * 1.5 and sh - opp_sh >= 3) else 1.0
                                ov_pen += val * style.overlap_w * mult
                            if rem_after > 0:
                                if c in spec_up:
                                    syn_bonus += val * style.synergy_w
                                elif has_flex and opp_sh == 0:
                                    syn_bonus += val * (style.synergy_w * 0.45)
                                if pr <= 500:
                                    need_cash = sh * CRASH_CHARGE_PER_SHARE
                                    shortfall = max(0, need_cash - me_end.cash)
                                    sev = 0.65 if pr <= 300 else 0.30
                                    crash_pen += (shortfall * 2.5 + need_cash * 0.35) * sev * style.crash_risk_w

                        idle_pen = 0.0
                        if rem_after > 0 and end_my_nw > 0:
                            cr = me_end.cash / end_my_nw
                            if cr > style.target_cash_ratio:
                                idle_pen = (cr - style.target_cash_ratio) * end_my_nw * style.idle_cash_w

                        abc_bonus = 0.0
                        if card.kind in ("A", "B", "C") and rem_after >= 4:
                            abc_bonus = style.early_abc_bonus

                        elim_bonus = sum(12000.0 for p in out.eliminated_players if p != actor_id)

                        sc = (
                            style.own_gain_w * own_gain
                            + eff_opp_dmg_w * opp_dmg
                            + syn_bonus
                            - ov_pen
                            - crash_pen
                            - idle_pen
                            + abc_bonus
                            + elim_bonus
                        )
                        if rng is not None and style.noise_scale > 0.0:
                            sc += rng.gauss(0.0, max(500.0, style.noise_scale * max(start_my_nw, 10000.0)))

                    if sc > best_score:
                        best_score = sc
                        best_plan = full_plan

    if best_plan is None:
        c = hand[0]
        tgt = None if c.kind == "A" else next(x for x in COMPANIES if x != c.company_id)
        best_plan = TurnPlan(card_id=c.id, target_company_id=tgt, end_turn=True)
    return best_plan


def _estimate_remaining_hand_value(state: GameState, player_id: str) -> float:
    p = state.players[player_id]
    if p.eliminated or not p.hand:
        return 0.0
    prices = state.prices
    pl_on = state.options.purchase_limit
    splits_on = state.options.splits
    nw = max(1000.0, float(p.net_worth(prices)))
    val = 0.0
    for c in p.hand:
        if c.kind == "A":
            comp = c.company_id
            pr = prices[comp]
            held = p.holdings[comp]
            add_sh = min(PURCHASE_LIMIT_CAP, int(p.cash // max(100, pr))) if pl_on else int((nw * 0.7) // max(100, pr))
            eff_sh = max(held + add_sh, 10 if pl_on else max(3, int(nw * 0.6 // max(100, pr))))
            gain = eff_sh * 900.0
            if splits_on and pr + 1000 > 2500:
                gain *= 1.35
            val += gain
        elif c.kind == "B":
            comp = c.company_id
            pr = prices[comp]
            held = p.holdings[comp]
            add_sh = min(PURCHASE_LIMIT_CAP, int(p.cash // max(100, pr))) if pl_on else int((nw * 0.7) // max(100, pr))
            eff_sh = max(held + add_sh, 10 if pl_on else max(3, int(nw * 0.6 // max(100, pr))))
            gain = eff_sh * min(pr, 1500) * 0.90
            if splits_on and pr * 2 > 2500:
                gain *= 1.30
            val += gain
        elif c.kind == "C":
            best_c = max(COMPANIES, key=lambda x: (p.holdings[x] * prices[x], -abs(prices[x] - 1300)))
            pr = prices[best_c]
            held = p.holdings[best_c]
            eff_sh = max(held + (8 if pl_on else 0), 10 if pl_on else max(3, int(nw * 0.6 // max(100, pr))))
            gain = eff_sh * min(pr, 1400) * 0.85
            if splits_on and pr * 2 > 2500:
                gain *= 1.25
            val += gain
        elif c.kind == "D":
            comp = c.company_id
            pr = prices[comp]
            held = p.holdings[comp]
            eff_sh = max(held + (6 if pl_on else 0), 8 if pl_on else max(3, int(nw * 0.5 // max(100, pr))))
            val += eff_sh * 520.0
        elif c.kind == "E":
            best_c = max(COMPANIES, key=lambda x: (p.holdings[x] * prices[x], -abs(prices[x] - 1100)))
            pr = prices[best_c]
            held = p.holdings[best_c]
            eff_sh = max(held + (6 if pl_on else 0), 8 if pl_on else max(3, int(nw * 0.5 // max(100, pr))))
            val += eff_sh * 520.0

    crash_drag = 0.0
    for c in COMPANIES:
        sh = p.holdings[c]
        if sh > 0 and prices[c] <= 500:
            need = sh * CRASH_CHARGE_PER_SHARE
            shortfall = max(0, need - p.cash)
            crash_drag += shortfall * (0.9 if prices[c] <= 300 else 0.4)

    scale = 0.68 if pl_on else 0.75
    return max(0.0, val * scale) - crash_drag


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _score_leaf_win_prob(state: GameState, viewer_id: str) -> float:
    me = state.players[viewer_id]
    if me.eliminated:
        return 0.0

    opps = [pid for pid in state.turn_order if pid != viewer_id]
    alive_with_cards = [
        pid for pid in state.turn_order if not state.players[pid].eliminated and state.players[pid].hand_size > 0
    ]

    my_nw = float(me.net_worth(state.prices))
    opp_nws = [float(state.players[o].net_worth(state.prices)) for o in opps]

    if state.phase == "finished" or not alive_with_cards:
        max_opp = max(opp_nws) if opp_nws else 0.0
        if my_nw > max_opp:
            base = 1.0
        elif my_nw == max_opp:
            ties = 1 + sum(1 for w in opp_nws if w == my_nw)
            base = 1.0 / ties
        else:
            base = 0.0
        scale = max(20000.0, 0.25 * max(my_nw, max_opp, 1.0))
        margin_tb = 0.025 * math.tanh((my_nw - max_opp) / scale)
        return base + margin_tb

    proj_my = my_nw + _estimate_remaining_hand_value(state, viewer_id)
    proj_opps = [
        (0.0 if state.players[o].eliminated else float(state.players[o].net_worth(state.prices)) + _estimate_remaining_hand_value(state, o))
        for o in opps
    ]
    rem_rounds = max(1, max(state.players[pid].hand_size for pid in alive_with_cards))
    avg_proj = max(15000.0, (proj_my + sum(proj_opps)) / max(1, 1 + len(proj_opps)))
    sigma = max(12000.0, 0.22 * avg_proj * math.sqrt(rem_rounds))

    p_win = 1.0
    for po in proj_opps:
        p_win *= _sigmoid((proj_my - po) / sigma)
    return p_win


class _PlannerTimeout(Exception):
    """Discard an incomplete scenario and keep completed, comparable scenarios."""


class Planner3Engine:
    """3-player belief-based multi-turn lookahead planner."""

    def __init__(self, base_engine: "DecisionEngine", config: "BotConfig") -> None:
        self.base_engine = base_engine
        self.config = config

    def choose_turn(
        self,
        state: GameState,
        player_id: str,
        events: Optional[List[Dict[str, Any]]] = None,
        card_counter: Optional[CardCounter] = None,
    ) -> TurnPlan:
        t_start = time.perf_counter()
        cfg = self.config
        player = state.players[player_id]
        if player.eliminated or not player.hand:
            raise ValueError(f"Player {player_id} cannot act (eliminated or empty hand)")

        counter = card_counter or CardCounter.from_events(events or [], player.hand)
        if cfg.dynamic_game_progress and not counter.total_dealt:
            counter.set_match_players(len(state.turn_order))

        root_candidates = self._generate_root_candidates(state, player_id, counter)
        if len(root_candidates) == 1:
            plan, outcome, base_sc, diag = root_candidates[0]
            return self._finalize_plan(player_id, plan, outcome, base_sc, diag, len(root_candidates), 0, t_start)

        budget_s = float(getattr(cfg, "planner3_time_budget_s", 10.0))
        if budget_s <= 0.0:
            plan, outcome, base_sc, diag = root_candidates[0]
            return self._finalize_plan(player_id, plan, outcome, base_sc, diag, len(root_candidates), 0, t_start)

        sampler = BeliefSampler3P(state, player_id, counter)
        seed = _deterministic_turn_seed(
            int(getattr(cfg, "planner3_seed", 42)),
            state,
            player_id,
            counter.played_count,
        )
        rng = random.Random(seed)

        max_worlds = max(1, int(getattr(cfg, "planner3_worlds", 32)))
        horizon_rounds = max(1, int(getattr(cfg, "planner3_horizon_rounds", 2)))
        if player.hand_size <= 3:
            horizon_rounds = max(horizon_rounds, 3)

        n_cands = len(root_candidates)
        win_prob_sums = [0.0] * n_cands
        worlds_done = 0
        opps = [pid for pid in state.turn_order if pid != player_id]

        soft_deadline = t_start + budget_s * 0.90
        hard_deadline = t_start + budget_s * 0.97
        self._rollout_deadline = hard_deadline
        for w_idx in range(max_worlds):
            if time.perf_counter() >= soft_deadline:
                break

            sampled_hands = sampler.sample_hands(rng)
            opp_styles: Dict[str, RolloutStyle] = {}
            for oi, oid in enumerate(opps):
                opp_styles[oid] = STYLE_A if ((w_idx + oi) % 2 == 0) else STYLE_B

            world_seed = rng.randrange(0, 2**31)
            aborted_world = False
            world_scores: List[float] = []

            for c_idx, (plan, outcome, _base_sc, _diag) in enumerate(root_candidates):
                if time.perf_counter() >= hard_deadline:
                    aborted_world = True
                    break
                w_rng = random.Random(world_seed)
                try:
                    leaf_val = self._simulate_from_outcome(
                        outcome=outcome,
                        viewer_id=player_id,
                        sampled_hands=sampled_hands,
                        opp_styles=opp_styles,
                        horizon_rounds=horizon_rounds,
                        rng=w_rng,
                    )
                except _PlannerTimeout:
                    aborted_world = True
                    break
                world_scores.append(leaf_val)

            if aborted_world:
                break

            for c_idx, val in enumerate(world_scores):
                win_prob_sums[c_idx] += val
            worlds_done += 1

        if worlds_done == 0:
            plan, outcome, base_sc, diag = root_candidates[0]
            return self._finalize_plan(player_id, plan, outcome, base_sc, diag, n_cands, 0, t_start)

        base_scores = [c[2] for c in root_candidates]
        b_min = min(base_scores)
        b_span = max(1.0, max(base_scores) - b_min)

        best_idx = 0
        best_total = -1e18
        for c_idx in range(n_cands):
            avg_p = win_prob_sums[c_idx] / worlds_done
            tb = 1e-4 * ((base_scores[c_idx] - b_min) / b_span)
            tot = avg_p + tb
            if tot > best_total:
                best_total = tot
                best_idx = c_idx

        plan, outcome, _base_sc, diag = root_candidates[best_idx]
        best_win_prob = win_prob_sums[best_idx] / worlds_done
        out_diag = dict(diag)
        out_diag["planner3_win_prob"] = round(best_win_prob, 4)
        out_diag["planner3_worlds"] = worlds_done
        out_diag["planner3_root_candidates"] = n_cands
        out_diag["planner3_horizon_rounds"] = horizon_rounds
        out_diag["planner3_quotas_used"] = sampler.quotas is not None
        return self._finalize_plan(player_id, plan, outcome, best_win_prob * 100000.0, out_diag, n_cands, worlds_done, t_start)

    def _generate_root_candidates(
        self,
        state: GameState,
        player_id: str,
        counter: CardCounter,
    ) -> List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]]:
        eng = self.base_engine
        cfg = self.config
        player = state.players[player_id]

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

        all_cands: List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any], float]] = []
        include_sab_k = int(getattr(cfg, "planner3_include_saboteur_k", 2))
        move_gen = str(getattr(cfg, "planner3_move_gen", "aggro")).lower()

        for card, target in card_targets:
            pre_candidates = eng._generate_pre_trades(state, player_id, card, target)
            spec_up, _ = _upward_companies_in_hand(player.hand, exclude_card_id=card.id)
            boosted, dumped = _boosted_and_dumped(card, target)
            keep_comps = [c for c in spec_up if c != dumped and c != boosted and player.holdings[c] > 0]
            if keep_comps:
                preserve_pre: List[Trade] = []
                sim_cash = player.cash
                if dumped and player.holdings[dumped] > 0:
                    sh = player.holdings[dumped]
                    preserve_pre.append(Trade(side="sell", company_id=dumped, shares=sh))
                    sim_cash += sh * state.prices[dumped]
                for c in COMPANIES:
                    if c == boosted or c == dumped or c in keep_comps:
                        continue
                    sh = player.holdings[c]
                    if sh > 0:
                        preserve_pre.append(Trade(side="sell", company_id=c, shares=sh))
                        sim_cash += sh * state.prices[c]
                if boosted:
                    max_q = sim_cash // state.prices[boosted]
                    if state.options.purchase_limit:
                        max_q = min(max_q, PURCHASE_LIMIT_CAP)
                    if max_q > 0:
                        preserve_pre.append(Trade(side="buy", company_id=boosted, shares=max_q))
                if preserve_pre not in pre_candidates:
                    pre_candidates.append(preserve_pre)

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

                post_candidates = eng._generate_post_trades(mid_outcome.state, player_id, counter)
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

                    if move_gen == "saboteur":
                        sc, diag = eng._score_outcome_saboteur(state, outcome, player_id, counter, played_card=card)
                        sab_sc = sc
                    else:
                        sc, diag = eng._score_outcome(
                            before_state=state,
                            outcome=outcome,
                            player_id=player_id,
                            counter=counter,
                            played_card=card,
                        )
                        sab_sc = sc
                        if include_sab_k > 0:
                            sab_sc, _ = eng._score_outcome_saboteur(
                                state, outcome, player_id, counter, played_card=card
                            )
                    all_cands.append((full_plan, outcome, sc, diag, sab_sc))

        if not all_cands:
            raise RuntimeError("No legal turn plan found")

        top_k = max(2, int(getattr(cfg, "planner3_top_k", 12)))
        all_cands.sort(key=lambda x: -x[2])

        selected: List[Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any]]] = []
        seen_keys: Set[Tuple[Any, ...]] = set()

        def _plan_key(p: TurnPlan) -> Tuple[Any, ...]:
            return (
                p.card_id,
                p.target_company_id,
                tuple((t.side, t.company_id, t.shares) for t in p.pre_trades),
                tuple((t.side, t.company_id, t.shares) for t in p.post_trades),
            )

        def _add(item: Tuple[TurnPlan, TurnOutcome, float, Dict[str, Any], float]) -> None:
            k = _plan_key(item[0])
            if k not in seen_keys:
                seen_keys.add(k)
                selected.append((item[0], item[1], item[2], item[3]))

        for item in all_cands[: min(5, top_k)]:
            _add(item)

        seen_ct: Set[Tuple[str, Optional[str]]] = set()
        for item in all_cands:
            if len(selected) >= max(top_k - include_sab_k, 6):
                break
            c_face = Card.from_id(item[0].card_id).face_id
            ct = (c_face, item[0].target_company_id)
            if ct not in seen_ct:
                seen_ct.add(ct)
                _add(item)

        if include_sab_k > 0 and move_gen != "saboteur":
            sab_sorted = sorted(all_cands, key=lambda x: -x[4])
            added_sab = 0
            for item in sab_sorted:
                if len(selected) >= top_k or added_sab >= include_sab_k:
                    break
                before = len(selected)
                _add(item)
                if len(selected) > before:
                    added_sab += 1

        for item in all_cands:
            if len(selected) >= top_k:
                break
            _add(item)

        return selected

    def _simulate_from_outcome(
        self,
        outcome: TurnOutcome,
        viewer_id: str,
        sampled_hands: Dict[str, List[Card]],
        opp_styles: Dict[str, RolloutStyle],
        horizon_rounds: int,
        rng: random.Random,
    ) -> float:
        st = outcome.state.clone()
        if st.players[viewer_id].eliminated:
            return 0.0
        if st.phase == "finished":
            return _score_leaf_win_prob(st, viewer_id)

        for oid, hand in sampled_hands.items():
            if oid in st.players and not st.players[oid].eliminated:
                st.players[oid].hand = list(hand)
                st.players[oid].hand_size = len(hand)

        # horizon_rounds=1 -> 2 opp plies; horizon_rounds=2 -> 5 plies; horizon_rounds=3 -> 8 plies
        max_plies = max(2, horizon_rounds * 3 - 1)

        for _ in range(max_plies):
            deadline = getattr(self, "_rollout_deadline", None)
            if deadline is not None and time.perf_counter() >= deadline:
                raise _PlannerTimeout()
            if st.phase == "finished":
                break
            alive = [
                p
                for p in st.turn_order
                if not st.players[p].eliminated and st.players[p].hand_size > 0
            ]
            if not alive:
                st.phase = "finished"
                break
            actor = st.active_player_id
            if actor not in alive:
                RulesEngine.advance_turn(st)
                continue

            st.phase = "pre-trade"
            st.affected_companies = []
            st.purchased_this_turn = 0

            style = SELF_STYLE if actor == viewer_id else opp_styles.get(actor, STYLE_A)
            plan = _fast_choose_turn(st, actor, style, rng=rng if actor != viewer_id else None)
            try:
                out = RulesEngine.simulate_turn(st, actor, plan)
                st = out.state
            except RuleViolation:
                h = st.players[actor].hand
                if not h:
                    RulesEngine.advance_turn(st)
                    continue
                c = h[0]
                tgt = None if c.kind == "A" else next(x for x in COMPANIES if x != c.company_id)
                st = RulesEngine.simulate_turn(
                    st, actor, TurnPlan(card_id=c.id, target_company_id=tgt, end_turn=True)
                ).state

        return _score_leaf_win_prob(st, viewer_id)

    def _finalize_plan(
        self,
        player_id: str,
        plan: TurnPlan,
        outcome: TurnOutcome,
        score: float,
        diag: Dict[str, Any],
        evaluated_root: int,
        worlds_done: int,
        t_start: float,
    ) -> TurnPlan:
        cfg = self.config
        chat_msg = (
            cfg.chat_split_lead_message
            if (cfg.chat_enabled and outcome.split_put_in_lead)
            else None
        )
        my_crashed = [
            c for c in COMPANIES
            if any(cr.player_id == player_id and cr.company_id == c for cr in outcome.crashes)
        ]
        crash_order = None
        if len(my_crashed) >= 2:
            crash_order = sorted(
                my_crashed,
                key=lambda c: (
                    -max(cr.shares_before for cr in outcome.crashes if cr.player_id == player_id and cr.company_id == c),
                    c,
                ),
            )
        return TurnPlan(
            pre_trades=list(plan.pre_trades),
            card_id=plan.card_id,
            target_company_id=plan.target_company_id,
            crash_priority_order=plan.crash_priority_order or crash_order,
            post_trades=list(plan.post_trades),
            end_turn=True,
            chat=chat_msg,
            score=score,
            diagnostics={
                **diag,
                "evaluated_candidates": evaluated_root,
                "planner3_worlds": worlds_done,
                "planner3_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                "profile": cfg.profile,
            },
        )
