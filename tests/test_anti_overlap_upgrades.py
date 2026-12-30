"""Unit tests for anti-overlap (any opponent + conservative majority discount),
multi-turn hand-synergy (snowball), and idle-cash upgrades."""

import unittest

from bolsa_bot.card_counter import CardCounter
from bolsa_bot.engine import BotConfig, CrashRiskReport, DecisionEngine
from bolsa_bot.models import COMPANIES, Card, GameOptions, GameState, PlayerState, TurnPlan
from bolsa_bot.rules import RulesEngine


class TestAntiOverlapUpgrades(unittest.TestCase):
    def _make_3p_state(
        self,
        my_cash,
        my_hold,
        opp1_cash,
        opp1_hold,
        opp2_cash,
        opp2_hold,
        prices,
        my_hand_ids,
        opp1_hand=5,
        opp2_hand=5,
        pl=True,
    ):
        hand = [Card.from_id(cid) for cid in my_hand_ids]
        players = {
            "me": PlayerState("me", "Me", my_cash, dict(my_hold), len(hand), False, hand),
            "lead": PlayerState("lead", "Leader", opp1_cash, dict(opp1_hold), opp1_hand, False, []),
            "tail": PlayerState("tail", "Trailer", opp2_cash, dict(opp2_hold), opp2_hand, False, []),
        }
        return GameState(
            "test-room",
            1,
            GameOptions(splits=True, purchase_limit=pl),
            ["me", "lead", "tail"],
            players,
            dict(prices),
            "me",
            "me",
        )

    def test_max_opponent_shares_respects_purchase_limit_and_liquidation(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        # opp1 has 5 slot-a, 20k cash, 10 slot-b (10k) -> liquid 30k -> 30 shares uncapped, 10 capped
        # opp2 has 2 slot-a, 3k cash, 2 slot-c (2k) -> liquid 5k -> 5 shares
        st_pl = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 25, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=20000,
            opp1_hold={"slot-a": 5, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp2_cash=3000,
            opp2_hold={"slot-a": 2, "slot-b": 0, "slot-c": 2, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        eng = DecisionEngine(BotConfig(majority_safety_ratio=1.5, majority_safety_min_lead=3))
        worst, per_opp = eng.max_opponent_shares_next_turn(st_pl, "me", "slot-a")
        self.assertEqual(per_opp["lead"], 15)  # 5 + 10 cap
        self.assertEqual(per_opp["tail"], 7)   # 2 + 5
        self.assertEqual(worst, 15)
        # 25 >= 15 * 1.5 (22.5) and 25 >= 15 + 3 (18) -> safe!
        self.assertTrue(eng.has_safe_superior_majority(st_pl, "me", "slot-a"))

        # Now without purchase limit: opp1 can reach 5 + 30 = 35 -> NOT safe!
        st_nopl = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 25, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=20000,
            opp1_hold={"slot-a": 5, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp2_cash=3000,
            opp2_hold={"slot-a": 2, "slot-b": 0, "slot-c": 2, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=False,
        )
        worst_nopl, per_opp_nopl = eng.max_opponent_shares_next_turn(st_nopl, "me", "slot-a")
        self.assertEqual(per_opp_nopl["lead"], 35)
        self.assertEqual(worst_nopl, 35)
        self.assertFalse(eng.has_safe_superior_majority(st_nopl, "me", "slot-a"))

    def test_safe_majority_false_when_within_margin(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        # opp1 has 5 slot-a + 10 cap = 15 max. We have 20: > 15, but 20 < 15 * 1.5 (22.5) -> False
        st = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 20, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=15000,
            opp1_hold={"slot-a": 5, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp2_cash=0,
            opp2_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        eng = DecisionEngine(BotConfig(majority_safety_ratio=1.5, majority_safety_min_lead=3))
        self.assertFalse(eng.has_safe_superior_majority(st, "me", "slot-a"))

    def test_overlap_penalizes_any_opponent_including_trailer_and_discounts_safe_majority(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        # Leader holds slot-d (50k), Trailer holds 5 slot-a (non-leader!).
        # Case 1: We hold 10 slot-a, Trailer has 5k cash (can reach 10) -> NOT safe majority -> full penalty.
        st_unsafe = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 10, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 50},
            opp2_cash=5000,
            opp2_hold={"slot-a": 5, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        eng = DecisionEngine(
            BotConfig(
                any_opp_overlap_weight=0.20,
                majority_safety_ratio=1.5,
                majority_safety_min_lead=3,
                majority_penalty_scale=0.4,
            )
        )
        pen_unsafe, _ = eng._holding_overlap_terms(st_unsafe, "me")
        # other_frac = 5 / 15 = 1/3, val = 10000 -> 10000 * 0.20 * (1/3) = 666.67
        self.assertAlmostEqual(pen_unsafe, 10000 * 0.20 * (5 / 15), places=2)

        # Case 2: Same 10 vs 5 ratio? No, give us 30 shares, Trailer has 5 shares + 0 cash (max 5),
        # Leader has 0 slot-a + 10k cash (max 10). Worst opp max = 10. 30 >= 15 and 30 >= 13 -> SAFE!
        st_safe = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 30, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=10000,
            opp1_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 50},
            opp2_cash=0,
            opp2_hold={"slot-a": 5, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        self.assertTrue(eng.has_safe_superior_majority(st_safe, "me", "slot-a"))
        pen_safe, _ = eng._holding_overlap_terms(st_safe, "me")
        # val = 30000, other_frac = 5/35, scale = 0.4 -> 30000 * 0.20 * (5/35) * 0.4
        expected_safe = 30000 * 0.20 * (5 / 35) * 0.4
        self.assertAlmostEqual(pen_safe, expected_safe, places=2)
        # Discounted penalty is strictly > 0 and strictly < undiscounted
        self.assertGreater(pen_safe, 0.0)
        self.assertLess(pen_safe, expected_safe / 0.4)

    def test_any_opp_help_penalty_avoids_pumping_non_leader_stock(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        # Leader holds slot-d (50 shares). Trailer holds 15 slot-a (non-leader!).
        # We hold 10 slot-a and 10 slot-b, with cards slot-a:D:1 and slot-b:D:1.
        st = self._make_3p_state(
            my_cash=4000,
            my_hold={"slot-a": 10, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 50},
            opp2_cash=0,
            opp2_hold={"slot-a": 15, "slot-b": 0, "slot-c": 20, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1", "slot-b:D:1"],
            pl=True,
        )
        # Direct check on _any_opp_help_penalty: pumping slot-a helps trailer (+9k),
        # pumping slot-b helps nobody (0).
        cfg = BotConfig(
            strategy="aggro",
            any_opp_help_penalty_weight=1.0,
            any_opp_overlap_weight=0.25,
            majority_penalty_scale=0.4,
        )
        eng = DecisionEngine(cfg)
        out_a = RulesEngine.simulate_turn(st, "me", TurnPlan([], "slot-a:D:1", "slot-d", [], end_turn=True))
        out_b = RulesEngine.simulate_turn(st, "me", TurnPlan([], "slot-b:D:1", "slot-d", [], end_turn=True))
        self.assertAlmostEqual(eng._any_opp_help_penalty(st, out_a, "me"), 9000.0, places=2)
        self.assertAlmostEqual(eng._any_opp_help_penalty(st, out_b, "me"), 0.0, places=2)
        # End-to-end choose_turn prefers solo slot-b over pumping trailer's slot-a
        plan = eng.choose_turn(st, "me", card_counter=CardCounter([], st.players["me"].hand))
        self.assertEqual(plan.card_id, "slot-b:D:1")

        # Majority discount check: if we hold 30 slot-a vs trailer's 5 (max next turn 5)
        # and leader has 0 cash & 0 slot-a (cannot reach us), help penalty is discounted by 0.4!
        st_maj = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 30, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 10},
            opp2_cash=0,
            opp2_hold={"slot-a": 5, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        out_maj = RulesEngine.simulate_turn(st_maj, "me", TurnPlan([], "slot-a:D:1", "slot-d", [], end_turn=True))
        # Trailer gains 5 * 600 = 3000; leader can liquidate 10 slot-d @ 700 = 7000 -> buy 4 @ 1600 -> max 4.
        # Trailer max 5. Our 30 >= 5 * 1.5 and >= 5 + 3 -> safe superior majority -> scale 0.4!
        self.assertTrue(eng.has_safe_superior_majority(out_maj.state, "me", "slot-a"))
        self.assertAlmostEqual(eng._any_opp_help_penalty(st_maj, out_maj, "me"), 3000.0 * 0.4, places=2)

    def test_hand_synergy_prefers_solo_future_pump_stock(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        # Remaining hand has slot-a:A:1 (+1000).
        st_solo = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 10, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 0, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp2_cash=0,
            opp2_hold={"slot-a": 0, "slot-b": 0, "slot-c": 10, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:A:1"],
            pl=True,
        )
        st_crowded = self._make_3p_state(
            my_cash=0,
            my_hold={"slot-a": 10, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 10, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp2_cash=0,
            opp2_hold={"slot-a": 0, "slot-b": 0, "slot-c": 10, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:A:1"],
            pl=True,
        )
        eng = DecisionEngine(BotConfig(hand_synergy_weight=0.2))
        b_solo = eng._hand_synergy_bonus(st_solo, "me")
        b_crowded = eng._hand_synergy_bonus(st_crowded, "me")
        self.assertGreater(b_solo, 0.0)
        self.assertGreater(b_solo, b_crowded * 4.0)

    def test_idle_cash_penalty_respects_crash_buffer_and_final_turn(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = self._make_3p_state(
            my_cash=5000,
            my_hold={"slot-a": 5, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            opp1_cash=0,
            opp1_hold={"slot-a": 0, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp2_cash=0,
            opp2_hold={"slot-a": 0, "slot-b": 0, "slot-c": 10, "slot-d": 0},
            prices=prices,
            my_hand_ids=["slot-a:D:1"],
            pl=True,
        )
        eng = DecisionEngine(BotConfig(idle_cash_penalty_weight=0.10, idle_cash_target_ratio=0.08))
        # NW = 10000, target = 800. No crash buffer needed -> excess = 4200 -> pen = 420
        cr_safe = CrashRiskReport(False, 0.0, [], 0.0, needed_crash_buffer=0.0)
        self.assertAlmostEqual(eng._idle_cash_penalty(st, "me", cr_safe), 420.0, places=2)

        # If crash buffer of 4000 is needed -> allowed = 4000 -> excess = 1000 -> pen = 100
        cr_buf = CrashRiskReport(False, 0.2, [], 200.0, needed_crash_buffer=4000.0)
        self.assertAlmostEqual(eng._idle_cash_penalty(st, "me", cr_buf), 100.0, places=2)

        # Final turn (hand_size == 0) -> no idle cash penalty
        st.players["me"].hand_size = 0
        self.assertEqual(eng._idle_cash_penalty(st, "me", cr_safe), 0.0)


if __name__ == "__main__":
    unittest.main()
