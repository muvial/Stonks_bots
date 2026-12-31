import unittest
from dataclasses import replace

from bolsa_bot.card_counter import CardCounter
from bolsa_bot.engine import DecisionEngine
from bolsa_bot.models import COMPANIES, Card, GameOptions, GameState, PlayerState, TurnPlan
from bolsa_bot.profiles import load_profile
from bolsa_bot.rules import RulesEngine


def make_state(n=3, pl=True, hand_ids=None, cash=8000):
    hand = [Card.from_id(c) for c in (hand_ids or ["slot-a:D:1", "slot-b:C:1", "slot-c:E:1", "slot-d:B:1"])]
    pids = [f"P{i}" for i in range(n)]
    players = {}
    for i, pid in enumerate(pids):
        players[pid] = PlayerState(
            pid, pid, cash,
            {"slot-a": 6, "slot-b": 4, "slot-c": 0, "slot-d": 2},
            len(hand) if i == 0 else 6,
            False,
            list(hand) if i == 0 else [],
        )
    return GameState(
        "t", 1, GameOptions(True, pl), pids, players,
        {c: 1000 for c in COMPANIES}, "P0", "P0",
    )


class TestFlexibleCardOrder(unittest.TestCase):
    def test_mapping(self):
        aggro = DecisionEngine(load_profile("Aggro"))
        sab = DecisionEngine(load_profile("Saboteur"))
        self.assertEqual(aggro._flexible_card_kinds(), ("C", "E"))
        self.assertEqual(sab._flexible_card_kinds(), ("B", "D"))

    def test_hold_bonus_counts_only_flexible_cards_and_decays(self):
        cfg = replace(load_profile("Aggro"), flexible_card_hold_weight=900.0)
        eng = DecisionEngine(cfg)
        st = make_state()
        # hand: D fixed boost, C flexible boost, E flexible boost, B fixed boost
        bonus = eng._flexible_hold_bonus(st, "P0")
        self.assertAlmostEqual(bonus, 900.0 * 2 * (4 / 9.0))
        st.players["P0"].hand_size = 0
        self.assertEqual(eng._flexible_hold_bonus(st, "P0"), 0.0)

    def test_playing_flexible_card_reduces_hold_bonus(self):
        cfg = replace(load_profile("Aggro"), flexible_card_hold_weight=1500.0)
        eng = DecisionEngine(cfg)
        st = make_state()
        fixed = RulesEngine.simulate_turn(st, "P0", TurnPlan([], "slot-a:D:1", "slot-c", [], end_turn=True))
        flex = RulesEngine.simulate_turn(st, "P0", TurnPlan([], "slot-b:C:1", "slot-d", [], end_turn=True))
        self.assertGreater(
            eng._flexible_hold_bonus(fixed.state, "P0"),
            eng._flexible_hold_bonus(flex.state, "P0"),
        )

    def test_saboteur_counts_flexible_dumps(self):
        cfg = replace(load_profile("Saboteur"), flexible_card_hold_weight=900.0)
        eng = DecisionEngine(cfg)
        st = make_state()
        # B and D are flexible dumps
        self.assertAlmostEqual(eng._flexible_hold_bonus(st, "P0"), 900.0 * 2 * (4 / 9.0))

    def test_gate_disables_hold_bonus_in_four_player_no_limit(self):
        cfg = replace(load_profile("Aggro"), flexible_card_hold_weight=5000.0)
        eng = DecisionEngine(cfg)
        st = make_state(n=4, pl=False)
        self.assertTrue(eng._use_legacy_strategy(st))
        legacy = eng._legacy_engine()
        self.assertEqual(legacy.config.flexible_card_hold_weight, 0.0)
        base = DecisionEngine(replace(cfg, flexible_card_hold_weight=0.0))
        a = eng.choose_turn(st.clone(), "P0")
        b = base.choose_turn(st.clone(), "P0")
        self.assertEqual(
            (a.card_id, a.target_company_id, [(t.side, t.company_id, t.shares) for t in a.pre_trades],
             [(t.side, t.company_id, t.shares) for t in a.post_trades]),
            (b.card_id, b.target_company_id, [(t.side, t.company_id, t.shares) for t in b.pre_trades],
             [(t.side, t.company_id, t.shares) for t in b.post_trades]),
        )

    def test_large_weight_does_not_override_when_disabled(self):
        st = make_state(n=3, pl=True)
        off = DecisionEngine(replace(load_profile("Aggro"), flexible_card_hold_weight=0.0))
        plan = off.choose_turn(st, "P0")
        self.assertTrue(plan.card_id)


if __name__ == "__main__":
    unittest.main()
