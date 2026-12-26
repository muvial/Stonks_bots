"""Comprehensive unit tests for La Bolsa (lb-1) rules simulator, card counter, and decision engine."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from bolsa_bot import (
    COMPANIES,
    BotConfig,
    Card,
    CardCounter,
    DecisionEngine,
    GameOptions,
    GameState,
    PlayerState,
    RulesEngine,
    Trade,
    TurnPlan,
    parse_room_state,
)
from bolsa_bot.backtest import (
    SAMPLE_ALPHA_EVENTS,
    SAMPLE_ALPHA_STATE,
    SAMPLE_BOT_PLAYER_ID,
    SAMPLE_CRASH_EVENTS,
    SAMPLE_CRASH_STATE,
    SAMPLE_CRASH_UNPLAYED,
    backtest_room,
    verify_replay_matches_final,
)
from bolsa_bot.rules import RuleViolation, build_full_deck, round_displayed_price

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def make_state(
    prices=None,
    p1_cash=10000,
    p1_holdings=None,
    p1_hand=None,
    p2_cash=10000,
    p2_holdings=None,
    splits=True,
    purchase_limit=True,
) -> GameState:
    prices = prices or {"slot-a": 1000, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
    h1 = {"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 0, **(p1_holdings or {})}
    h2 = {"slot-a": 0, "slot-b": 0, "slot-c": 0, "slot-d": 0, **(p2_holdings or {})}
    hand1 = [Card.from_id(c) for c in (p1_hand or ["slot-a:A:1", "slot-b:D:1"])]
    return GameState(
        room_id="test-room",
        revision=1,
        options=GameOptions(splits=splits, purchase_limit=purchase_limit),
        turn_order=["p1", "p2"],
        players={
            "p1": PlayerState("p1", "Bot", p1_cash, h1, len(hand1), False, hand1),
            "p2": PlayerState("p2", "Rival", p2_cash, h2, 5, False, []),
        },
        prices=dict(prices),
        active_player_id="p1",
        viewer_id="p1",
    )


class TestRulesSimulator(unittest.TestCase):
    def test_deck_composition_68_cards(self):
        deck = build_full_deck()
        self.assertEqual(len(deck), 68)
        for comp in COMPANIES:
            comp_cards = [c for c in deck if c.company_id == comp]
            self.assertEqual(len(comp_cards), 17)

    def test_price_rounding_floor_100(self):
        self.assertEqual(round_displayed_price(750), 700)   # 1500 / 2 -> 700
        self.assertEqual(round_displayed_price(150), 100)   # 300 / 2 -> 100
        self.assertEqual(round_displayed_price(50), 100)    # 100 / 2 -> clamped 100
        self.assertEqual(round_displayed_price(3000), 2500) # clamped 2500

    def test_all_five_card_kinds(self):
        # Kind A: own +1000, others -100
        st = make_state(p1_hand=["slot-a:A:1", "slot-b:D:1"])
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:A:1"))
        self.assertEqual(out.state.prices, {"slot-a": 2000, "slot-b": 900, "slot-c": 900, "slot-d": 900})

        # Kind B: own x2, target /2 (with floor rounding 1500/2 -> 700)
        st = make_state(prices={"slot-a": 1000, "slot-b": 1500, "slot-c": 1000, "slot-d": 1000}, p1_hand=["slot-a:B:1", "slot-b:D:1"])
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:B:1", target_company_id="slot-b"))
        self.assertEqual(out.state.prices["slot-a"], 2000)
        self.assertEqual(out.state.prices["slot-b"], 700)

        # Kind C: target x2, own /2
        st = make_state(prices={"slot-a": 1500, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}, p1_hand=["slot-a:C:1", "slot-b:D:1"])
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:C:1", target_company_id="slot-b"))
        self.assertEqual(out.state.prices["slot-a"], 700)
        self.assertEqual(out.state.prices["slot-b"], 2000)

        # Kind D: own +600, target -300
        st = make_state(p1_hand=["slot-a:D:1", "slot-b:D:1"])
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:D:1", target_company_id="slot-c"))
        self.assertEqual(out.state.prices["slot-a"], 1600)
        self.assertEqual(out.state.prices["slot-c"], 700)

        # Kind E: target +600, own -500
        st = make_state(p1_hand=["slot-a:E:1", "slot-b:D:1"])
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:E:1", target_company_id="slot-d"))
        self.assertEqual(out.state.prices["slot-a"], 500)
        self.assertEqual(out.state.prices["slot-d"], 1600)

    def test_dividends_splits_and_q4_ordering(self):
        # Q4: Dividends paid BEFORE crash charges!
        # p1 has $0 cash, 5 shares of slot-a (at 2000) and 5 shares of slot-b (at 200).
        # Plays slot-a:D:1 targeting slot-b -> slot-a goes to 2600 (div $100/sh = $500, split -> 10 sh @ 1300);
        # slot-b goes to -100 (crash! charge = 5 * 200 = $1000). Cash is only $500 -> surrenders slot-b, survives!
        st = make_state(
            prices={"slot-a": 2000, "slot-b": 200, "slot-c": 1000, "slot-d": 1000},
            p1_cash=0,
            p1_holdings={"slot-a": 5, "slot-b": 5},
            p1_hand=["slot-a:D:1", "slot-c:D:1"],
            splits=True,
        )
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-a:D:1", target_company_id="slot-b"))
        self.assertEqual(out.state.prices["slot-a"], 1300)
        self.assertEqual(out.state.players["p1"].holdings["slot-a"], 10)
        self.assertEqual(out.state.players["p1"].holdings["slot-b"], 0)
        self.assertEqual(out.state.players["p1"].cash, 500)
        self.assertFalse(out.state.players["p1"].eliminated)

        # Now test when dividend IS enough to pay crash charge ($1000 div >= $1000 charge)
        st2 = make_state(
            prices={"slot-a": 2100, "slot-b": 200, "slot-c": 1000, "slot-d": 1000},
            p1_cash=0,
            p1_holdings={"slot-a": 5, "slot-b": 5},
            p1_hand=["slot-a:D:1", "slot-c:D:1"],
            splits=False,
        )
        out2 = RulesEngine.simulate_turn(st2, "p1", TurnPlan(card_id="slot-a:D:1", target_company_id="slot-b"))
        # slot-a raw = 2700 -> div $200/sh * 5 = $1000, no split -> price 2500, holdings 5.
        # slot-b crash charge = 5 * 200 = $1000 -> paid in full! Keeps all 5 shares of slot-b!
        self.assertEqual(out2.state.prices["slot-a"], 2500)
        self.assertEqual(out2.state.players["p1"].holdings["slot-a"], 5)
        self.assertEqual(out2.state.players["p1"].holdings["slot-b"], 5)
        self.assertEqual(out2.state.players["p1"].cash, 0)

    def test_purchase_limit_and_post_trade_locks(self):
        st = make_state(p1_cash=50000, p1_hand=["slot-a:D:1", "slot-b:D:1"], purchase_limit=True)
        # 6 pre-buy + 5 post-buy = 11 > 10 -> violates PURCHASE_LIMIT
        with self.assertRaises(RuleViolation):
            RulesEngine.simulate_turn(
                st,
                "p1",
                TurnPlan(
                    pre_trades=[Trade("buy", "slot-a", 6)],
                    card_id="slot-a:D:1",
                    target_company_id="slot-b",
                    post_trades=[Trade("buy", "slot-c", 5)],
                ),
            )
        # Post-trade on affected company violates AFFECTED_COMPANY
        with self.assertRaises(RuleViolation):
            RulesEngine.simulate_turn(
                st,
                "p1",
                TurnPlan(
                    card_id="slot-a:D:1",
                    target_company_id="slot-b",
                    post_trades=[Trade("buy", "slot-a", 1)],
                ),
            )
        # Final card skips post-trade
        st_last = make_state(p1_cash=5000, p1_hand=["slot-a:D:1"])
        with self.assertRaises(RuleViolation):
            RulesEngine.simulate_turn(
                st_last,
                "p1",
                TurnPlan(
                    card_id="slot-a:D:1",
                    target_company_id="slot-b",
                    post_trades=[Trade("buy", "slot-c", 1)],
                ),
            )

    def test_crash_elimination(self):
        st = make_state(
            prices={"slot-a": 1000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000},
            p1_cash=10000,
            p1_hand=["slot-c:E:1", "slot-a:A:1"],
            p2_cash=0,
            p2_holdings={"slot-c": 23},
        )
        out = RulesEngine.simulate_turn(st, "p1", TurnPlan(card_id="slot-c:E:1", target_company_id="slot-a"))
        self.assertTrue(out.state.players["p2"].eliminated)
        self.assertEqual(out.state.players["p2"].holdings["slot-c"], 0)
        self.assertEqual(out.state.players["p2"].hand_size, 0)
        self.assertIn("p2", out.eliminated_players)


class TestEngineAndCardCounting(unittest.TestCase):
    def test_chat_rule_split_into_strict_lead(self):
        # Bot buys slot-a and splits it to take strict #1 -> must emit "Suck it, bitches!"
        st = make_state(
            prices={"slot-a": 1600, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000},
            p1_cash=10000,
            p1_holdings={"slot-a": 5},
            p1_hand=["slot-a:A:1", "slot-b:D:1"],
            p2_cash=15000,
        )
        engine = DecisionEngine(BotConfig())
        plan = engine.choose_turn(st, "p1", events=[])
        self.assertEqual(plan.card_id, "slot-a:A:1")
        self.assertEqual(plan.chat, "Suck it, bitches!")

    def test_chat_rule_silent_without_split_lead(self):
        # Rival way ahead ($100,000), so even if bot splits it is NOT #1 -> chat must be None
        st = make_state(
            prices={"slot-a": 1600, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000},
            p1_cash=5000,
            p1_holdings={"slot-a": 5},
            p1_hand=["slot-a:A:1", "slot-b:D:1"],
            p2_cash=100000,
        )
        engine = DecisionEngine(BotConfig())
        plan = engine.choose_turn(st, "p1", events=[])
        self.assertIsNone(plan.chat)

    def test_exact_replay_sample_rooms(self):
        s1 = json.loads((DATA_DIR / SAMPLE_ALPHA_STATE).read_text(encoding="utf-8"))
        e1 = json.loads((DATA_DIR / SAMPLE_ALPHA_EVENTS).read_text(encoding="utf-8"))
        ok1, mm1, _ = verify_replay_matches_final(s1, e1)
        self.assertTrue(ok1, f"Sample alpha replay mismatches: {mm1}")

        s2 = json.loads((DATA_DIR / SAMPLE_CRASH_STATE).read_text(encoding="utf-8"))
        e2 = json.loads((DATA_DIR / SAMPLE_CRASH_EVENTS).read_text(encoding="utf-8"))
        ok2, mm2, _ = verify_replay_matches_final(s2, e2)
        self.assertTrue(ok2, f"Sample crash replay mismatches: {mm2}")

    def test_crash_guard_flags_reckless_turn_and_avoids_it(self):
        s2 = json.loads((DATA_DIR / SAMPLE_CRASH_STATE).read_text(encoding="utf-8"))
        e2 = json.loads((DATA_DIR / SAMPLE_CRASH_EVENTS).read_text(encoding="utf-8"))
        extra = json.loads((DATA_DIR / SAMPLE_CRASH_UNPLAYED).read_text(encoding="utf-8"))
        rep = backtest_room(
            room_label="Sample Crash Guard",
            room_state_json=s2,
            events=e2,
            target_player_id=SAMPLE_BOT_PLAYER_ID,
            extra_unplayed_cards=extra,
        )
        t3 = rep["turns"][2]
        # The recorded turn-3 play leaves a crash-vulnerable pile and must be flagged.
        self.assertTrue(t3["actual"]["crash_guard_flagged"])
        self.assertGreaterEqual(t3["actual"]["max_crash_prob"], 0.5)
        # Bot choice on turn 3 must be crash-safe.
        self.assertFalse(t3["bot"]["crash_guard_flagged"])


if __name__ == "__main__":
    unittest.main()
