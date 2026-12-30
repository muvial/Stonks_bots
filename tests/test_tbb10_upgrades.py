
import unittest
from pathlib import Path

from bolsa_bot.engine import BotConfig, DecisionEngine
from bolsa_bot.models import Card, GameOptions, GameState, PlayerState
from bolsa_bot.card_counter import CardCounter

ROOT = Path(__file__).resolve().parent.parent


class TestTBB10Upgrades(unittest.TestCase):
    def _make_state(self, my_cash, my_hold, opp_cash, opp_hold, prices, my_hand_ids, opp_hand_size=5, pl=True):
        hand = [Card.from_id(cid) for cid in my_hand_ids]
        players = {
            "me": PlayerState("me", "Mike", my_cash, dict(my_hold), len(hand), False, hand),
            "lead": PlayerState("lead", "PoZocrates", opp_cash, dict(opp_hold), opp_hand_size, False, []),
        }
        return GameState(
            "test", 1, GameOptions(splits=True, purchase_limit=pl),
            ["me", "lead"], players, dict(prices), "me", "me"
        )

    def test_aggro_leader_help_penalty_avoids_pumping_leader_stock(self):
        # Leader holds 30 slot-a; we hold 10 slot-a and 10 slot-b.
        # Card 1 pumps slot-a (+600, hurts slot-c): +6k to us, +18k to leader (bad relative!).
        # Card 2 pumps slot-b (+600, hurts slot-c): +6k to us, 0 to leader (great relative!).
        st = self._make_state(
            my_cash=0,
            my_hold={"slot-a": 10, "slot-b": 10, "slot-c": 0, "slot-d": 0},
            opp_cash=5000,
            opp_hold={"slot-a": 30, "slot-b": 0, "slot-c": 0, "slot-d": 0},
            prices={"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000},
            my_hand_ids=["slot-a:D:1", "slot-b:D:1"],
        )
        cfg = BotConfig(strategy="aggro", leader_help_penalty_weight=0.6, net_dividend_bonus=True)
        eng = DecisionEngine(cfg)
        plan = eng.choose_turn(st, "me", card_counter=CardCounter([], st.players["me"].hand))
        self.assertEqual(plan.card_id, "slot-b:D:1")

    def test_endgame_relative_boost_prefers_relative_gain_on_final_turn(self):
        # Final turn (hand size 1 each, opponent already at 0).
        # We hold 10 slot-d, leader holds 30 slot-d. Playing slot-d:D:1 with target slot-a vs buying more slot-d.
        # Better: two cards, one pumps leader's 30 slot-d (+600), one pumps our solo 8 slot-b (+600).
        st = self._make_state(
            my_cash=0,
            my_hold={"slot-a": 0, "slot-b": 8, "slot-c": 0, "slot-d": 10},
            opp_cash=10000,
            opp_hold={"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 30},
            prices={"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000},
            my_hand_ids=["slot-d:D:1", "slot-b:D:1"],
            opp_hand_size=0,
        )
        # Force 1-card final turn test by evaluating directly with endgame_relative_boost
        cfg = BotConfig(strategy="aggro", leader_help_penalty_weight=0.6, endgame_relative_boost=0.8)
        eng = DecisionEngine(cfg)
        plan = eng.choose_turn(st, "me", card_counter=CardCounter([], st.players["me"].hand))
        self.assertEqual(plan.card_id, "slot-b:D:1")

    def test_profiles_load_with_tbb10_fields(self):
        a = BotConfig.from_file(ROOT / "profiles" / "Aggro.json")
        s = BotConfig.from_file(ROOT / "profiles" / "Saboteur.json")
        self.assertAlmostEqual(a.leader_help_penalty_weight, 0.6)
        self.assertTrue(a.net_dividend_bonus)
        self.assertAlmostEqual(a.endgame_relative_boost, 0.8)
        self.assertAlmostEqual(s.saboteur_exp_own_weight, 0.65)
        self.assertAlmostEqual(s.saboteur_upside_weight, 0.12)
        self.assertTrue(s.net_dividend_bonus)
        self.assertAlmostEqual(s.endgame_relative_boost, 0.8)


if __name__ == "__main__":
    unittest.main()
