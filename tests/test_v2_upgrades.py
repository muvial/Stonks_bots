"""Unit tests for the v2 engine upgrades (shared splits, post-split dump risk,
halve/drop exposure, dynamic game progress, opponent trade lookahead) and for
Saboteur still taking a forcing crash on an insolvent holder with upgrades on."""

from __future__ import annotations

import unittest

from bolsa_bot.card_counter import CardCounter
from bolsa_bot.engine import BotConfig, DecisionEngine
from bolsa_bot.models import COMPANIES, Card, GameOptions, GameState, PlayerState, TurnPlan
from bolsa_bot.profiles import load_profile
from bolsa_bot.rules import RulesEngine


def build(prices, players, hands_bot, order=None, splits=True, purchase_limit=True, opp_hand=5):
    """players: list of (pid, cash, holdings). First entry is the bot unless order says otherwise."""
    ps = {}
    ids = []
    for i, (pid, cash, hold) in enumerate(players):
        ids.append(pid)
        hand = [Card.from_id(c) for c in hands_bot] if pid == "bot" else []
        ps[pid] = PlayerState(
            pid, pid, cash, {c: hold.get(c, 0) for c in COMPANIES},
            len(hand) if pid == "bot" else opp_hand, False, hand,
        )
    order = order or ids
    return GameState("t", 1, GameOptions(splits, purchase_limit), order, ps, dict(prices), "bot", "bot")


def outcome_of(st, pre, card, target, post=()):
    plan = TurnPlan(
        pre_trades=list(pre), card_id=card, target_company_id=target,
        post_trades=list(post), end_turn=True,
    )
    return RulesEngine.simulate_turn(st, "bot", plan)


def cfg(**kw):
    c = BotConfig()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class TestGameProgress(unittest.TestCase):
    def test_legacy_default_is_60(self):
        c = CardCounter(played_card_ids=[f"slot-a:A:{i}" for i in (1, 2, 3)])
        self.assertAlmostEqual(c.game_progress, 3 / 60)

    def test_three_player_match_uses_30_dealt(self):
        played = ["slot-a:A:1", "slot-a:A:2", "slot-b:B:1", "slot-c:C:1", "slot-d:D:1", "slot-d:E:1"]
        c = CardCounter(played_card_ids=played)
        c.set_match_players(3)
        self.assertEqual(c.dealt_cards, 30)
        self.assertAlmostEqual(c.game_progress, 6 / 30)

    def test_four_and_six_players(self):
        c = CardCounter(played_card_ids=["slot-a:A:1"] * 0 + ["slot-a:A:1", "slot-b:A:1"])
        c.set_match_players(4)
        self.assertEqual(c.dealt_cards, 40)
        self.assertAlmostEqual(c.game_progress, 2 / 40)
        c.set_match_players(6)
        self.assertEqual(c.dealt_cards, 60)

    def test_engine_sets_dealt_from_player_count_only_when_enabled(self):
        st = build({"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000},
                   [("bot", 10000, {}), ("x", 10000, {}), ("y", 10000, {})], ["slot-a:A:1"])
        c = CardCounter(played_card_ids=[], viewer_hand=st.players["bot"].hand)
        DecisionEngine(cfg(dynamic_game_progress=True)).choose_turn(st, "bot", card_counter=c)
        self.assertEqual(c.total_dealt, 30)
        c2 = CardCounter(played_card_ids=[], viewer_hand=st.players["bot"].hand)
        DecisionEngine(cfg(dynamic_game_progress=False)).choose_turn(st, "bot", card_counter=c2)
        self.assertIsNone(c2.total_dealt)


class TestSharedSplitAndDumpRisk(unittest.TestCase):
    def split_state(self, opp_shares, my_shares):
        # slot-a at 2200; bot plays slot-c:E (slot-c -500, target +600) on slot-a -> raw 2800 -> split.
        prices = {"slot-a": 2200, "slot-b": 1000, "slot-c": 1200, "slot-d": 1000}
        return build(prices, [
            ("bot", 5000, {"slot-a": my_shares}),
            ("opp", 5000, {"slot-a": opp_shares}),
            ("z", 5000, {}),
        ], ["slot-c:E:1", "slot-b:D:1"])

    def test_shared_split_penalizes_only_excess_opponent_gain(self):
        eng = DecisionEngine(cfg(shared_split_penalty_weight=1.0))
        # Opponent holds more than we do: excess gift is penalized.
        st = self.split_state(opp_shares=30, my_shares=5)
        oc = outcome_of(st, [], "slot-c:E:1", "slot-a")
        self.assertTrue(oc.splits)
        counter = CardCounter(viewer_hand=st.players["bot"].hand)
        ra = eng._split_risk_adjustments(st, oc, "bot", counter)
        self.assertGreater(ra["shared_split"], 0.0)
        # We hold more than the opponent: no relative gift.
        st2 = self.split_state(opp_shares=5, my_shares=30)
        oc2 = outcome_of(st2, [], "slot-c:E:1", "slot-a")
        ra2 = eng._split_risk_adjustments(st2, oc2, "bot", counter)
        self.assertEqual(ra2["shared_split"], 0.0)

    def test_shared_split_zero_when_weight_zero(self):
        eng = DecisionEngine(cfg(shared_split_penalty_weight=0.0))
        st = self.split_state(opp_shares=30, my_shares=5)
        oc = outcome_of(st, [], "slot-c:E:1", "slot-a")
        ra = eng._split_risk_adjustments(st, oc, "bot", CardCounter())
        self.assertEqual(ra["shared_split"], 0.0)

    def test_post_split_dump_risk_when_opponent_holds_large_stack(self):
        eng = DecisionEngine(cfg(post_split_dump_weight=1.0))
        st = self.split_state(opp_shares=30, my_shares=30)
        oc = outcome_of(st, [], "slot-c:E:1", "slot-a")
        self.assertEqual(oc.state.players["bot"].holdings["slot-a"], 60)
        counter = CardCounter(viewer_hand=st.players["bot"].hand)
        counter.set_match_players(3)
        ra = eng._split_risk_adjustments(st, oc, "bot", counter)
        self.assertGreater(ra["dump_risk"], 0.0)

    def test_no_dump_risk_if_we_do_not_hold_the_split_stock(self):
        eng = DecisionEngine(cfg(post_split_dump_weight=1.0))
        st = self.split_state(opp_shares=30, my_shares=0)
        oc = outcome_of(st, [], "slot-c:E:1", "slot-a")
        ra = eng._split_risk_adjustments(st, oc, "bot", CardCounter())
        self.assertEqual(ra["dump_risk"], 0.0)

    def test_no_dump_risk_if_opponent_stack_is_small(self):
        eng = DecisionEngine(cfg(post_split_dump_weight=1.0))
        # opponent 2 shares -> 4 after split, and fewer than our 60: not a dump threat
        st = self.split_state(opp_shares=2, my_shares=30)
        oc = outcome_of(st, [], "slot-c:E:1", "slot-a")
        ra = eng._split_risk_adjustments(st, oc, "bot", CardCounter())
        self.assertEqual(ra["dump_risk"], 0.0)


class TestDownsideExposure(unittest.TestCase):
    def test_exposure_grows_with_remaining_halve_drop_cards(self):
        eng = DecisionEngine(cfg(downside_exposure_weight=1.0))
        prices = {"slot-a": 2000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = build(prices, [("bot", 5000, {"slot-a": 20}), ("opp", 5000, {}), ("z", 5000, {})],
                   ["slot-b:D:1", "slot-c:D:1"])
        # play slot-b D targeting slot-d: does not touch slot-a
        oc = outcome_of(st, [], "slot-b:D:1", "slot-d")
        full = CardCounter(viewer_hand=st.players["bot"].hand)
        full.set_match_players(3)
        ra_full = eng._split_risk_adjustments(st, oc, "bot", full)
        self.assertGreater(ra_full["exposure"], 0.0)
        # Remove every card that can halve or drop slot-a: own C and E, other companies' B.
        played = [f"slot-a:C:{i}" for i in (1, 2, 3)] + [f"slot-a:E:{i}" for i in (1, 2, 3, 4)]
        for comp in ("slot-b", "slot-c", "slot-d"):
            played += [f"{comp}:B:{i}" for i in (1, 2, 3)] + [f"{comp}:D:{i}" for i in (1, 2, 3, 4)]
        depleted = CardCounter(played_card_ids=played, viewer_hand=st.players["bot"].hand)
        depleted.set_match_players(3)
        ra_dep = eng._split_risk_adjustments(st, oc, "bot", depleted)
        self.assertLess(ra_dep["exposure"], ra_full["exposure"])

    def test_exposure_zero_without_holdings(self):
        eng = DecisionEngine(cfg(downside_exposure_weight=1.0))
        prices = {"slot-a": 2000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = build(prices, [("bot", 5000, {}), ("opp", 5000, {"slot-a": 20})], ["slot-b:D:1"])
        oc = outcome_of(st, [], "slot-b:D:1", "slot-d")
        ra = eng._split_risk_adjustments(st, oc, "bot", CardCounter())
        self.assertEqual(ra["exposure"], 0.0)


class TestOpponentTradeLookahead(unittest.TestCase):
    def test_opponent_sells_post_split_stack_before_drop(self):
        prices = {"slot-a": 1300, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = build(prices, [
            ("bot", 5000, {"slot-b": 5}),
            ("opp", 1000, {"slot-a": 60}),
            ("z", 5000, {"slot-c": 5}),
        ], ["slot-b:D:1", "slot-c:D:1"])
        counter = CardCounter(viewer_hand=st.players["bot"].hand)
        base = DecisionEngine(cfg(opponent_trade_lookahead=False))
        look = DecisionEngine(cfg(opponent_trade_lookahead=True))
        _, _, _, cash0, hold0 = base._simulate_expected_round_full(st, "bot", counter)
        _, _, _, cash1, hold1 = look._simulate_expected_round_full(st, "bot", counter)
        self.assertEqual(hold0["opp"]["slot-a"], 60)
        self.assertLess(hold1["opp"]["slot-a"], 60)
        self.assertGreater(cash1["opp"], cash0["opp"])

    def test_lookahead_changes_saboteur_expected_damage_inputs(self):
        prices = {"slot-a": 1300, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = build(prices, [
            ("bot", 5000, {"slot-b": 5}),
            ("opp", 1000, {"slot-a": 60}),
        ], ["slot-b:D:1", "slot-c:D:1"])
        counter = CardCounter(viewer_hand=st.players["bot"].hand)
        a = DecisionEngine(cfg(opponent_trade_lookahead=False))._simulate_expected_round_all(st, "bot", counter)
        b = DecisionEngine(cfg(opponent_trade_lookahead=True))._simulate_expected_round_all(st, "bot", counter)
        self.assertNotAlmostEqual(a[1], b[1])


class TestSaboteurCrashRuleSurvives(unittest.TestCase):
    def test_saboteur_still_crashes_non_leader_with_upgrades_on(self):
        prices = {"slot-a": 2000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}
        st = build(prices, [
            ("bot", 5000, {"slot-b": 5}),
            ("lead", 0, {"slot-a": 30}),
            ("weak", 0, {"slot-c": 10}),
        ], ["slot-d:D:1", "slot-b:D:1", "slot-a:A:1"])
        prof = load_profile("Saboteur")
        # Force every upgrade on, even those tuned off for Saboteur.
        prof.dynamic_game_progress = True
        prof.opponent_trade_lookahead = True
        prof.shared_split_penalty_weight = 1.0
        prof.post_split_dump_weight = 1.5
        prof.downside_exposure_weight = 0.6
        plan = DecisionEngine(prof).choose_turn(st, "bot", events=[])
        self.assertFalse(plan.diagnostics["saboteur_forced_crash"])
        self.assertIn("weak", plan.diagnostics["crashed_opponents"])
        self.assertTrue(plan.diagnostics["forcing_crash"])

    def test_profile_skill_tags_stay_lowercase(self):
        self.assertEqual(load_profile("Aggro").agent_identity["skillTag"], "aggro")
        self.assertEqual(load_profile("Saboteur").agent_identity["skillTag"], "saboteur")


if __name__ == "__main__":
    unittest.main()
