"""Exact card counting and hypergeometric opponent probability model for La Bolsa (lb-1)."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .models import COMPANIES, Card
from .rules import build_full_deck


def hypergeom_at_least_one(pool_size: int, successes_in_pool: int, draws: int) -> float:
    """Probability of drawing >= 1 success in draws without replacement from pool_size."""
    if successes_in_pool <= 0 or draws <= 0 or pool_size <= 0:
        return 0.0
    if draws >= pool_size:
        return 1.0
    failures = pool_size - successes_in_pool
    if draws > failures:
        return 1.0
    p_zero = math.comb(failures, draws) / math.comb(pool_size, draws)
    return max(0.0, min(1.0, 1.0 - p_zero))


class CardCounter:
    """Tracks the fixed 68-card deck from played events + viewer hand."""

    def __init__(
        self,
        played_card_ids: Iterable[str] = (),
        viewer_hand: Iterable[Card] = (),
        total_dealt: Optional[int] = None,
        played_by_player: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        # Cards actually dealt in this match (players x hand size). None => legacy 60.
        self.total_dealt: Optional[int] = total_dealt
        self.full_deck: List[Card] = build_full_deck()
        self.played_ids: Set[str] = set(played_card_ids)
        self.viewer_hand_ids: Set[str] = {c.id for c in viewer_hand}
        self.played_by_player: Dict[str, List[str]] = {
            str(pid): list(cids) for pid, cids in (played_by_player or {}).items()
        }

        # Unknown pool = cards not played and not in viewer hand.
        self.unknown_cards: List[Card] = [
            c
            for c in self.full_deck
            if c.id not in self.played_ids and c.id not in self.viewer_hand_ids
        ]
        self.unknown_by_face: Dict[str, int] = {}
        for c in self.unknown_cards:
            self.unknown_by_face[c.face_id] = self.unknown_by_face.get(c.face_id, 0) + 1

    @classmethod
    def from_events(
        cls,
        events: Iterable[Dict[str, Any]],
        viewer_hand: Iterable[Card],
        up_to_seq: Optional[int] = None,
        total_dealt: Optional[int] = None,
    ) -> "CardCounter":
        played: List[str] = []
        by_player: Dict[str, List[str]] = {}
        for ev in events:
            if up_to_seq is not None and ev.get("seq", 0) > up_to_seq:
                continue
            if ev.get("kind") == "card_played":
                cid = (ev.get("payload") or {}).get("cardId")
                if cid:
                    played.append(cid)
                    actor = ev.get("actorPlayerId") or (ev.get("payload") or {}).get("playerId")
                    if actor:
                        by_player.setdefault(str(actor), []).append(cid)
        return cls(
            played_card_ids=played,
            viewer_hand=viewer_hand,
            total_dealt=total_dealt,
            played_by_player=by_player,
        )

    @property
    def unknown_pool_size(self) -> int:
        return len(self.unknown_cards)

    @property
    def played_count(self) -> int:
        return len(self.played_ids)

    CARDS_PER_PLAYER = 10

    def set_match_players(self, num_players: int, cards_per_player: Optional[int] = None) -> None:
        """Record how many cards were dealt: players x cards per player (30 for 3 players, 40 for 4...)."""
        per = cards_per_player or self.CARDS_PER_PLAYER
        if num_players > 0:
            self.total_dealt = int(num_players) * int(per)

    @property
    def dealt_cards(self) -> int:
        return int(self.total_dealt) if self.total_dealt else 60

    @property
    def game_progress(self) -> float:
        """Fraction of the dealt cards already played (clamped to [0, 1]).

        Uses the real dealt count when known (30 in a 3-player match, 40 with 4 players,
        60 with 6); falls back to the legacy 60-card assumption otherwise.
        """
        return min(1.0, self.played_count / float(max(1, self.dealt_cards)))

    def cards_in_play_remaining(self) -> int:
        """Cards still held by players (dealt, not yet played), estimated from dealt count."""
        if not self.total_dealt:
            return self.unknown_pool_size
        return max(0, min(self.unknown_pool_size, int(self.total_dealt) - self.played_count))

    def remaining_face_count(self, company_id: str, kind: str) -> int:
        return self.unknown_by_face.get(f"{company_id}:{kind}", 0)

    def prob_player_holds_face(self, hand_size: int, company_id: str, kind: str) -> float:
        k = self.remaining_face_count(company_id, kind)
        return hypergeom_at_least_one(self.unknown_pool_size, k, hand_size)

    def prob_any_opponent_holds_face(self, total_opp_cards: int, company_id: str, kind: str) -> float:
        k = self.remaining_face_count(company_id, kind)
        return hypergeom_at_least_one(self.unknown_pool_size, k, total_opp_cards)

    def downward_cards_against(self, company_id: str) -> Dict[str, int]:
        """Count remaining unknown cards that can reduce company_id price."""
        own_e = self.remaining_face_count(company_id, "E")
        own_c = self.remaining_face_count(company_id, "C")
        other_b = sum(self.remaining_face_count(c, "B") for c in COMPANIES if c != company_id)
        other_d = sum(self.remaining_face_count(c, "D") for c in COMPANIES if c != company_id)
        other_a = sum(self.remaining_face_count(c, "A") for c in COMPANIES if c != company_id)
        return {
            "minus_500": own_e,
            "halve": own_c + other_b,
            "minus_300": other_d,
            "minus_100": other_a,
        }

    def upward_cards_for(self, company_id: str) -> Dict[str, int]:
        """Count remaining unknown cards that can raise company_id price."""
        own_a = self.remaining_face_count(company_id, "A")
        own_b = self.remaining_face_count(company_id, "B")
        other_c = sum(self.remaining_face_count(c, "C") for c in COMPANIES if c != company_id)
        own_d = self.remaining_face_count(company_id, "D")
        other_e = sum(self.remaining_face_count(c, "E") for c in COMPANIES if c != company_id)
        return {
            "plus_1000": own_a,
            "double": own_b + other_c,
            "plus_600": own_d + other_e,
        }

    def company_deck_bias(self, company_id: str, current_price: int) -> float:
        """Net upward-vs-downward expected price pressure per remaining unknown card."""
        if self.unknown_pool_size == 0:
            return 0.0
        up = self.upward_cards_for(company_id)
        dn = self.downward_cards_against(company_id)
        up_power = (
            up["plus_1000"] * 1000
            + up["double"] * min(1200, current_price)
            + up["plus_600"] * 600
        )
        dn_power = (
            dn["minus_500"] * 500
            + dn["halve"] * (current_price // 2)
            + dn["minus_300"] * 300
            + dn["minus_100"] * 100
        )
        denom = max(1.0, up_power + dn_power)
        return (up_power - dn_power) / denom

    def estimate_crash_probability(
        self,
        company_id: str,
        price: int,
        opponents_before_next_turn: List[int],
    ) -> Tuple[float, int]:
        """
        Estimate probability that opponents acting before our next turn hold cards
        capable of crashing company_id (pushing raw price < 100) from price.
        Returns (crash_probability, min_attacks_needed).
        """
        if not opponents_before_next_turn or self.unknown_pool_size == 0:
            return 0.0, 99

        num_opps = len(opponents_before_next_turn)
        total_opp_cards = sum(opponents_before_next_turn)
        if total_opp_cards <= 0:
            return 0.0, 99

        dn = self.downward_cards_against(company_id)
        n500 = dn["minus_500"]
        nhalve = dn["halve"]
        n300 = dn["minus_300"]
        n100 = dn["minus_100"]
        N = self.unknown_pool_size

        # 1-card crash: raw < 100 in a single play
        one_card_killers = 0
        if price <= 100:
            one_card_killers = n500 + nhalve + n300 + n100
        elif price <= 300:
            one_card_killers = n500 + n300
        elif price <= 500:
            one_card_killers = n500

        if one_card_killers > 0:
            p1 = hypergeom_at_least_one(N, one_card_killers, total_opp_cards)
            if price <= 500:
                return p1, 1

        # 2-card coordinated crash (requires >= 2 opponents acting before us)
        if num_opps >= 2 and price <= 1000:
            p_two = 0.0
            if price <= 700:
                k_strong = n500 + nhalve + n300
                p_at_least_2_strong = _prob_at_least_r(N, k_strong, total_opp_cards, 2)
                if price == 700 and k_strong > 0:
                    p_only_dd = _prob_at_least_r(N, n300, total_opp_cards, 2) * (
                        1.0 - hypergeom_at_least_one(N, n500 + nhalve, total_opp_cards)
                    )
                    p_two = max(0.0, p_at_least_2_strong - p_only_dd)
                else:
                    p_two = p_at_least_2_strong
            elif price == 800:
                # 800 - 500 = 300 -> D/E crashes; 800/2 = 400 -> E crashes; 800 - 300 = 500 -> E crashes
                p_has_e = hypergeom_at_least_one(N, n500, total_opp_cards)
                p_has_second = hypergeom_at_least_one(
                    max(1, N - 1),
                    max(0, (n500 - 1) + nhalve + n300),
                    max(0, total_opp_cards - 1),
                )
                p_two = p_has_e * p_has_second
            else:
                # price 900 or 1000: halve->400..500 + E, or E + E
                p_has_e = hypergeom_at_least_one(N, n500, total_opp_cards)
                p_has_second = hypergeom_at_least_one(
                    max(1, N - 1),
                    max(0, (n500 - 1) + nhalve),
                    max(0, total_opp_cards - 1),
                )
                p_two = p_has_e * p_has_second

            if p_two > 0.0:
                coord = 0.65 if price <= 800 else 0.40
                return min(1.0, p_two * coord), 2

        # 3-card coordinated crash (requires >= 3 opponents acting before us, price 800..1500)
        if num_opps >= 3 and price <= 1500:
            k_heavy = n500 + nhalve + n300
            p3 = _prob_at_least_r(N, k_heavy, total_opp_cards, 3)
            if p3 > 0.0:
                return min(1.0, p3 * 0.12), 3

        return 0.0, 99


def _prob_at_least_r(pool_size: int, successes: int, draws: int, r: int) -> float:
    """Hypergeometric P(X >= r)."""
    if r <= 0:
        return 1.0
    if successes < r or draws < r or pool_size <= 0:
        return 0.0
    if draws >= pool_size:
        return 1.0 if successes >= r else 0.0
    total_ways = math.comb(pool_size, draws)
    failures = pool_size - successes
    prob_less = 0.0
    for x in range(0, r):
        if x <= successes and (draws - x) <= failures:
            prob_less += (math.comb(successes, x) * math.comb(failures, draws - x)) / total_ways
    return max(0.0, min(1.0, 1.0 - prob_less))
