"""Core data models for La Bolsa (lb-1) rules simulator and decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

COMPANIES: Tuple[str, ...] = ("slot-a", "slot-b", "slot-c", "slot-d")
CARD_KINDS: Tuple[str, ...] = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class Card:
    id: str
    company_id: str
    kind: str

    @property
    def face_id(self) -> str:
        return f"{self.company_id}:{self.kind}"

    @classmethod
    def from_id(cls, card_id: str) -> "Card":
        parts = card_id.split(":")
        if len(parts) < 2:
            raise ValueError(f"Invalid card id: {card_id}")
        company_id, kind = parts[0], parts[1]
        if company_id not in COMPANIES or kind not in CARD_KINDS:
            raise ValueError(f"Invalid card id components: {card_id}")
        return cls(id=card_id, company_id=company_id, kind=kind)


@dataclass(frozen=True)
class Trade:
    side: str  # "buy" | "sell"
    company_id: str
    shares: int

    def to_api_dict(self) -> Dict[str, Any]:
        return {
            "side": self.side,
            "companyId": self.company_id,
            "shares": int(self.shares),
        }


@dataclass(frozen=True)
class GameOptions:
    splits: bool = True
    purchase_limit: bool = True


@dataclass
class PlayerState:
    player_id: str
    display_name: str
    cash: int
    holdings: Dict[str, int]
    hand_size: int
    eliminated: bool = False
    hand: List[Card] = field(default_factory=list)

    def net_worth(self, prices: Dict[str, int]) -> int:
        if self.eliminated:
            return 0
        return self.cash + sum(self.holdings.get(c, 0) * prices[c] for c in COMPANIES)

    def clone(self) -> "PlayerState":
        return PlayerState(
            player_id=self.player_id,
            display_name=self.display_name,
            cash=self.cash,
            holdings=dict(self.holdings),
            hand_size=self.hand_size,
            eliminated=self.eliminated,
            hand=list(self.hand),
        )


@dataclass
class GameState:
    room_id: str
    revision: int
    options: GameOptions
    turn_order: List[str]
    players: Dict[str, PlayerState]
    prices: Dict[str, int]
    active_player_id: str
    viewer_id: str
    phase: str = "pre-trade"
    affected_companies: List[str] = field(default_factory=list)
    purchased_this_turn: int = 0
    company_symbols: Dict[str, str] = field(default_factory=lambda: {c: c for c in COMPANIES})

    def clone(self) -> "GameState":
        return GameState(
            room_id=self.room_id,
            revision=self.revision,
            options=self.options,
            turn_order=list(self.turn_order),
            players={pid: p.clone() for pid, p in self.players.items()},
            prices=dict(self.prices),
            active_player_id=self.active_player_id,
            viewer_id=self.viewer_id,
            phase=self.phase,
            affected_companies=list(self.affected_companies),
            purchased_this_turn=self.purchased_this_turn,
            company_symbols=dict(self.company_symbols),
        )

    def surviving_players(self) -> List[PlayerState]:
        return [self.players[pid] for pid in self.turn_order if not self.players[pid].eliminated]

    def rankings(self) -> List[Tuple[str, int]]:
        scores = [(pid, self.players[pid].net_worth(self.prices)) for pid in self.turn_order]
        scores.sort(key=lambda x: (-x[1], self.turn_order.index(x[0])))
        return scores

    def is_strict_leader(self, player_id: str) -> bool:
        me = self.players[player_id]
        if me.eliminated:
            return False
        my_nw = me.net_worth(self.prices)
        others = [
            p.net_worth(self.prices)
            for pid, p in self.players.items()
            if pid != player_id and not p.eliminated
        ]
        if not others:
            return True
        return my_nw > max(others)


@dataclass
class DividendEvent:
    company_id: str
    dividend_per_share: int
    payouts: Dict[str, int]


@dataclass
class SplitEvent:
    company_id: str
    reset_price: int
    holders_after: Dict[str, int]


@dataclass
class CrashEvent:
    company_id: str
    player_id: str
    outcome: str  # "paid" | "surrendered"
    charge: int
    shares_before: int
    shares_after: int


@dataclass
class TurnPlan:
    pre_trades: List[Trade] = field(default_factory=list)
    card_id: str = ""
    target_company_id: Optional[str] = None
    crash_priority_order: Optional[List[str]] = None
    post_trades: List[Trade] = field(default_factory=list)
    end_turn: bool = True
    chat: Optional[str] = None
    score: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_execute_turn_plan_dict(
        self,
        room_id: str,
        expected_revision: int,
        agent_identity: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "roomId": room_id,
            "expectedRevision": int(expected_revision),
            "preTrades": [t.to_api_dict() for t in self.pre_trades],
            "cardId": self.card_id,
            "targetCompanyId": self.target_company_id,
            "postTrades": [t.to_api_dict() for t in self.post_trades],
            "endTurn": self.end_turn,
        }
        if self.crash_priority_order:
            payload["crashPriorityOrder"] = list(self.crash_priority_order)
        if agent_identity:
            payload["agentIdentity"] = dict(agent_identity)
        if self.chat:
            payload["chat"] = self.chat
        return payload


@dataclass
class TurnOutcome:
    state: GameState
    dividends: List[DividendEvent] = field(default_factory=list)
    splits: List[SplitEvent] = field(default_factory=list)
    crashes: List[CrashEvent] = field(default_factory=list)
    eliminated_players: List[str] = field(default_factory=list)
    affected_companies: List[str] = field(default_factory=list)
    split_put_in_lead: bool = False


def parse_room_state(room_state: Dict[str, Any]) -> GameState:
    """Parse the exact JSON output of MCP get_room_state into a GameState."""
    snapshot = room_state.get("snapshot", room_state)
    game = snapshot["game"]
    opts_raw = game.get("options", snapshot.get("options", {}))
    options = GameOptions(
        splits=bool(opts_raw.get("splits", True)),
        purchase_limit=bool(opts_raw.get("purchaseLimit", False)),
    )

    name_map: Dict[str, str] = {}
    for p in room_state.get("players", []):
        name_map[p["playerId"]] = p.get("displayName", p["playerId"])
    for m in snapshot.get("members", []):
        pid = m.get("playerId") or m.get("id")
        if pid and pid not in name_map:
            name_map[pid] = m.get("displayName", pid)

    symbol_map: Dict[str, str] = {c: c for c in COMPANIES}
    for comp in room_state.get("companies", []):
        cid = comp.get("companyId")
        if cid in symbol_map:
            symbol_map[cid] = comp.get("symbol", cid)

    viewer_id = game.get("viewerId", "")
    viewer_hand: List[Card] = []
    raw_hand = game.get("hand") or []
    for item in raw_hand:
        if isinstance(item, str):
            viewer_hand.append(Card.from_id(item))
        elif isinstance(item, dict):
            viewer_hand.append(
                Card(
                    id=item["id"],
                    company_id=item["companyId"],
                    kind=item["kind"],
                )
            )
    if not viewer_hand and room_state.get("decodedHand"):
        for item in room_state["decodedHand"]:
            cid = item.get("id") or item.get("cardId")
            if cid:
                viewer_hand.append(Card.from_id(cid))

    players: Dict[str, PlayerState] = {}
    for gp in game["players"]:
        pid = gp["id"]
        holdings = {c: int(gp["holdings"].get(c, 0)) for c in COMPANIES}
        players[pid] = PlayerState(
            player_id=pid,
            display_name=name_map.get(pid, pid),
            cash=int(gp["cash"]),
            holdings=holdings,
            hand_size=int(gp["handSize"]),
            eliminated=bool(gp.get("eliminated", False)),
            hand=list(viewer_hand) if pid == viewer_id else [],
        )

    prices = {c: int(game["prices"][c]) for c in COMPANIES}
    return GameState(
        room_id=snapshot.get("roomId", ""),
        revision=int(snapshot.get("revision", 0)),
        options=options,
        turn_order=list(game["turnOrder"]),
        players=players,
        prices=prices,
        active_player_id=game.get("activePlayerId") or "",
        viewer_id=viewer_id,
        phase=game.get("phase", "pre-trade"),
        affected_companies=list(game.get("affectedCompanies", [])),
        purchased_this_turn=int(game.get("purchasedThisTurn", 0)),
        company_symbols=symbol_map,
    )
