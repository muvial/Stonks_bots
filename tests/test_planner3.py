"""Unit tests for the 3-player belief-based multi-turn planner (Planner3)."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from bolsa_bot.card_counter import CardCounter
from bolsa_bot.engine import BotConfig, DecisionEngine
from bolsa_bot.models import COMPANIES, Card, GameOptions, GameState, PlayerState
from bolsa_bot.planner3 import BeliefSampler3P, Planner3Engine
from bolsa_bot.profiles import load_profile
from bolsa_bot.rules import RulesEngine, build_full_deck

ROOT = Path(__file__).resolve().parent.parent


def _make_state(n_players: int, purchase_limit: bool = True, hand_size: int = 10) -> GameState:
    deck = build_full_deck()
    a_pool = [c for c in deck if c.kind == "A"]
    bc_pool = [c for c in deck if c.kind in ("B", "C")]
    de_pool = [c for c in deck if c.kind in ("D", "E")]
    pids = [f"P{i}" for i in range(n_players)]
    start_cash = 10000 if purchase_limit else 3000
    players = {}
    for i, pid in enumerate(pids):
        if n_players == 3 and hand_size == 10:
            hand = a_pool[i * 2 : (i + 1) * 2] + bc_pool[i * 3 : (i + 1) * 3] + de_pool[i * 5 : (i + 1) * 5]
        else:
            hand = deck[i * hand_size : (i + 1) * hand_size]
        players[pid] = PlayerState(
            pid, pid, start_cash, {c: 0 for c in COMPANIES}, len(hand), False, list(hand)
        )
    return GameState(
        "test-room",
        0,
        GameOptions(splits=True, purchase_limit=purchase_limit),
        pids,
        players,
        {c: 1000 for c in COMPANIES},
        pids[0],
        pids[0],
    )


class TestPlanner3(unittest.TestCase):
    def test_profile_loads_cleanly(self) -> None:
        cfg = load_profile("Planner3", ROOT / "profiles")
        self.assertEqual(cfg.profile, "Planner3")
        self.assertEqual(cfg.strategy, "planner3")
        self.assertGreater(cfg.planner3_worlds, 0)
        self.assertGreater(cfg.planner3_time_budget_s, 0.0)

    def test_belief_sampler_respects_3p_deal_quotas(self) -> None:
        st = _make_state(3, purchase_limit=True)
        # Suppose P1 has already played 2 A cards and 1 B card (so 0 A, 2 BC, 5 DE left -> hand_size=7)
        p1_played = ["slot-c:A:1", "slot-d:A:1", "slot-c:B:1"]
        st.players["P1"].hand = st.players["P1"].hand[:7]
        st.players["P1"].hand_size = 7
        # P2 played 1 D card (so 2 A, 3 BC, 4 DE left -> hand_size=9)
        p2_played = ["slot-d:D:1"]
        st.players["P2"].hand = st.players["P2"].hand[:9]
        st.players["P2"].hand_size = 9

        counter = CardCounter(
            played_card_ids=p1_played + p2_played,
            viewer_hand=st.players["P0"].hand,
            total_dealt=30,
            played_by_player={"P1": p1_played, "P2": p2_played},
        )
        sampler = BeliefSampler3P(st, "P0", counter)
        self.assertIsNotNone(sampler.quotas)
        self.assertEqual(sampler.quotas["P1"], (0, 2, 5))
        self.assertEqual(sampler.quotas["P2"], (2, 3, 4))

        import random
        rng = random.Random(123)
        for _ in range(10):
            hands = sampler.sample_hands(rng)
            self.assertEqual(len(hands["P1"]), 7)
            self.assertEqual(len(hands["P2"]), 9)
            self.assertEqual(sum(1 for c in hands["P1"] if c.kind == "A"), 0)
            self.assertEqual(sum(1 for c in hands["P1"] if c.kind in ("B", "C")), 2)
            self.assertEqual(sum(1 for c in hands["P1"] if c.kind in ("D", "E")), 5)
            self.assertEqual(sum(1 for c in hands["P2"] if c.kind == "A"), 2)
            # No overlap between sampled hands, viewer hand, or played cards
            ids1 = {c.id for c in hands["P1"]}
            ids2 = {c.id for c in hands["P2"]}
            self.assertTrue(ids1.isdisjoint(ids2))
            self.assertTrue(ids1.isdisjoint(counter.viewer_hand_ids))
            self.assertTrue(ids1.isdisjoint(counter.played_ids))

    def test_deterministic_with_fixed_seed(self) -> None:
        st = _make_state(3, purchase_limit=True)
        cfg = load_profile("Planner3", ROOT / "profiles")
        cfg.planner3_worlds = 8
        cfg.planner3_top_k = 6
        cfg.planner3_seed = 777
        cfg.planner3_time_budget_s = 10.0
        counter = CardCounter(played_card_ids=[], viewer_hand=st.players["P0"].hand, total_dealt=30)

        eng1 = DecisionEngine(cfg)
        eng2 = DecisionEngine(cfg)
        p1 = eng1.choose_turn(st.clone(), "P0", card_counter=counter)
        p2 = eng2.choose_turn(st.clone(), "P0", card_counter=counter)

        self.assertEqual(p1.card_id, p2.card_id)
        self.assertEqual(p1.target_company_id, p2.target_company_id)
        self.assertEqual([(t.side, t.company_id, t.shares) for t in p1.pre_trades], [(t.side, t.company_id, t.shares) for t in p2.pre_trades])
        self.assertEqual([(t.side, t.company_id, t.shares) for t in p1.post_trades], [(t.side, t.company_id, t.shares) for t in p2.post_trades])
        self.assertEqual(p1.diagnostics["planner3_win_prob"], p2.diagnostics["planner3_win_prob"])
        # Verify plan is legal
        out = RulesEngine.simulate_turn(st.clone(), "P0", p1)
        self.assertIsNotNone(out.state)

    def test_respects_time_budget(self) -> None:
        st = _make_state(3, purchase_limit=True)
        cfg = load_profile("Planner3", ROOT / "profiles")
        cfg.planner3_worlds = 500  # would take many seconds without budget
        cfg.planner3_top_k = 10
        cfg.planner3_time_budget_s = 0.25
        counter = CardCounter(played_card_ids=[], viewer_hand=st.players["P0"].hand, total_dealt=30)

        eng = DecisionEngine(cfg)
        t0 = time.perf_counter()
        plan = eng.choose_turn(st, "P0", card_counter=counter)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.0)
        self.assertLess(plan.diagnostics["planner3_worlds"], 500)
        # Plan must still be legal
        RulesEngine.simulate_turn(st.clone(), "P0", plan)

    def test_falls_back_to_aggro_outside_3p(self) -> None:
        for n in (2, 4, 6):
            st = _make_state(n, purchase_limit=True, hand_size=6)
            p3_cfg = load_profile("Planner3", ROOT / "profiles")
            agg_cfg = load_profile("Aggro", ROOT / "profiles")
            counter = CardCounter(played_card_ids=[], viewer_hand=st.players["P0"].hand, total_dealt=n * 6)
            p3_plan = DecisionEngine(p3_cfg).choose_turn(st.clone(), "P0", card_counter=counter)
            agg_plan = DecisionEngine(agg_cfg).choose_turn(st.clone(), "P0", card_counter=counter)

            self.assertNotIn("planner3_win_prob", p3_plan.diagnostics)
            self.assertEqual(p3_plan.card_id, agg_plan.card_id)
            self.assertEqual(p3_plan.target_company_id, agg_plan.target_company_id)
            self.assertEqual(
                [(t.side, t.company_id, t.shares) for t in p3_plan.pre_trades],
                [(t.side, t.company_id, t.shares) for t in agg_plan.pre_trades],
            )
            self.assertEqual(
                [(t.side, t.company_id, t.shares) for t in p3_plan.post_trades],
                [(t.side, t.company_id, t.shares) for t in agg_plan.post_trades],
            )

    def test_card_counter_from_events_tracks_played_by_player(self) -> None:
        events = [
            {"seq": 1, "kind": "card_played", "actorPlayerId": "P1", "payload": {"cardId": "slot-a:A:1"}},
            {"seq": 2, "kind": "card_played", "actorPlayerId": "P2", "payload": {"cardId": "slot-b:B:1"}},
            {"seq": 3, "kind": "card_played", "actorPlayerId": "P1", "payload": {"cardId": "slot-c:D:1"}},
        ]
        cc = CardCounter.from_events(events, viewer_hand=[])
        self.assertEqual(cc.played_by_player["P1"], ["slot-a:A:1", "slot-c:D:1"])
        self.assertEqual(cc.played_by_player["P2"], ["slot-b:B:1"])



    def test_3p_path_runs_lookahead_in_both_modes(self) -> None:
        for purchase_limit in (True, False):
            st = _make_state(3, purchase_limit=purchase_limit)
            cfg = load_profile("Planner3", ROOT / "profiles")
            cfg.planner3_worlds = 2
            cfg.planner3_top_k = 3
            plan = DecisionEngine(cfg).choose_turn(st, "P0")
            self.assertIn("planner3_win_prob", plan.diagnostics)
            self.assertEqual(plan.diagnostics["planner3_worlds"], 2)
            self.assertEqual(plan.diagnostics["profile"], "Planner3")
            RulesEngine.simulate_turn(st.clone(), "P0", plan)

    def test_falls_back_outside_3p_without_purchase_limit(self) -> None:
        for n in (4, 6):
            st = _make_state(n, purchase_limit=False, hand_size=6)
            p3 = DecisionEngine(load_profile("Planner3", ROOT / "profiles")).choose_turn(st.clone(), "P0")
            ag = DecisionEngine(load_profile("Aggro", ROOT / "profiles")).choose_turn(st.clone(), "P0")
            self.assertNotIn("planner3_win_prob", p3.diagnostics)
            self.assertEqual(p3.card_id, ag.card_id)
            self.assertEqual(p3.target_company_id, ag.target_company_id)
            self.assertEqual(list(p3.pre_trades), list(ag.pre_trades))
            self.assertEqual(list(p3.post_trades), list(ag.post_trades))

    def test_tiny_time_budget_returns_legal_fallback(self) -> None:
        st = _make_state(3, purchase_limit=True)
        cfg = load_profile("Planner3", ROOT / "profiles")
        cfg.planner3_time_budget_s = 0.000001
        plan = DecisionEngine(cfg).choose_turn(st, "P0")
        self.assertEqual(plan.diagnostics["planner3_worlds"], 0)
        RulesEngine.simulate_turn(st.clone(), "P0", plan)


if __name__ == "__main__":
    unittest.main()
