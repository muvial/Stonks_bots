"""Saboteur crash handling: no blanket crash override (value-aware crashes)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_profiles_saboteur import build  # noqa: E402

from bolsa_bot import TurnPlan, RulesEngine  # noqa: E402
from bolsa_bot.engine import DecisionEngine  # noqa: E402
from bolsa_bot.models import COMPANIES  # noqa: E402
from bolsa_bot.profiles import load_profile  # noqa: E402


def legacy_saboteur():
    cfg = load_profile("Saboteur")
    cfg.saboteur_crash_value_aware = False
    return cfg


def crashes_of(st, plan, pid="bot"):
    out = RulesEngine.simulate_turn(
        st,
        pid,
        TurnPlan(
            pre_trades=list(plan.pre_trades),
            card_id=plan.card_id,
            target_company_id=plan.target_company_id,
            post_trades=list(plan.post_trades),
            end_turn=True,
        ),
    )
    return out, [(c.player_id, c.company_id, c.outcome) for c in out.crashes]


class TestAffordableCrashNotForced(unittest.TestCase):
    def scenario(self, purchase_limit):
        # opp holds 10 slot-c at 300 with $50,000: charge 2,000 is easily payable.
        # The bot can crash slot-c with a D/E card, but doubling slot-b is far better.
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}
        return build(
            prices,
            [("bot", 20000, {"slot-a": 10}), ("opp", 50000, {"slot-c": 10})],
            ["slot-d:D:1", "slot-a:A:1", "slot-b:B:1"],
            purchase_limit=purchase_limit,
        )

    def test_legacy_override_crashes_solvent_holder(self):
        for pl in (True, False):
            st = self.scenario(pl)
            plan = DecisionEngine(legacy_saboteur()).choose_turn(st, "bot", events=[])
            _, crs = crashes_of(st, plan)
            self.assertIn(("opp", "slot-c", "paid"), crs, (pl, crs))
            self.assertTrue(plan.diagnostics["saboteur_forced_crash"])

    def test_value_aware_prefers_better_normal_move(self):
        for pl in (True, False):
            st = self.scenario(pl)
            plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
            _, crs = crashes_of(st, plan)
            self.assertEqual([c for c in crs if c[0] != "bot"], [], (pl, crs))
            self.assertFalse(plan.diagnostics["saboteur_forced_crash"])
            # A crash on the solvent holder was available, it just wasn't the best move.
            self.assertGreater(plan.diagnostics["crash_plans_available"], 0)


class TestForcingCrashTakenWhenCompetitive(unittest.TestCase):
    def test_forcing_crash_on_insolvent_holder(self):
        # opp holds 10 slot-c at 300 with $500 < 2,000 charge: crashing forces surrender.
        prices = {"slot-a": 1500, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}
        st = build(
            prices,
            [("bot", 10000, {"slot-a": 5}), ("opp", 500, {"slot-c": 10}), ("other", 5000, {"slot-b": 3})],
            ["slot-d:D:1", "slot-a:A:1", "slot-b:B:1"],
            purchase_limit=True,
        )
        plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        _, crs = crashes_of(st, plan)
        self.assertIn(("opp", "slot-c", "surrendered"), crs, crs)
        self.assertTrue(plan.diagnostics["forcing_crash"])
        self.assertIn("opp", plan.diagnostics["forced_surrender_opponents"])
        self.assertEqual(plan.diagnostics["crash_surrendered_value"], 1000)
        self.assertFalse(plan.diagnostics["saboteur_forced_crash"])

    def test_paid_crash_gets_no_forcing_bonus(self):
        prices = {"slot-a": 1000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}
        st = build(
            prices,
            [("bot", 20000, {"slot-a": 10}), ("opp", 50000, {"slot-c": 10})],
            ["slot-d:D:1"],
        )
        eng = DecisionEngine(load_profile("Saboteur"))
        plan = eng.choose_turn(st, "bot", events=[])
        self.assertEqual(plan.diagnostics["forcing_crash_bonus"], 0.0)


class TestNoCrashLoopOnSolventHolder(unittest.TestCase):
    HANDS = {
        "bot": ["slot-a:D:1", "slot-b:D:1", "slot-d:E:1", "slot-a:E:1", "slot-c:D:1", "slot-b:E:1", "slot-d:D:1", "slot-c:E:1"],
        "opp": ["slot-b:A:1", "slot-d:A:1", "slot-b:B:1", "slot-d:B:1", "slot-a:A:2", "slot-b:A:2", "slot-d:A:2", "slot-a:B:1"],
    }

    def play(self, cfg, purchase_limit):
        """Play a scripted game; return the list of bot turns that crashed the solvent opp."""
        from bolsa_bot import Card, GameOptions, GameState, PlayerState

        ps, order = {}, []
        players = [("bot", 15000, {"slot-a": 5}), ("opp", 40000, {"slot-c": 12})]
        for pid, cash, hold in players:
            order.append(pid)
            hand = [Card.from_id(c) for c in self.HANDS[pid]]
            ps[pid] = PlayerState(pid, pid, cash, {c: hold.get(c, 0) for c in COMPANIES}, len(hand), False, hand)
        st = GameState("t", 1, GameOptions(True, purchase_limit), order, ps,
                       {"slot-a": 1000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}, order[0], "bot")
        eng = DecisionEngine(cfg)
        bot_crashes = []
        for _ in range(8):
            pid = st.active_player_id
            me = st.players[pid]
            if not me.hand:
                break
            if pid == "bot":
                plan = eng.choose_turn(st, "bot", events=[])
            else:
                c = me.hand[0]
                tgt = None if c.kind == "A" else max((x for x in COMPANIES if x != c.company_id), key=lambda x: st.prices[x])
                plan = TurnPlan(card_id=c.id, target_company_id=tgt, end_turn=True)
            out, crs = crashes_of(st, plan, pid)
            if pid == "bot":
                # The opponent stays solvent throughout: every crash on it is "paid".
                paid = [c for c in crs if c[0] == "opp" and c[2] == "paid"]
                bot_crashes.append(bool(paid))
                self.assertFalse(any(c[0] == "opp" and c[2] == "surrendered" for c in crs))
            st = out.state
            if st.active_player_id == pid:
                RulesEngine.advance_turn(st)
        return bot_crashes

    def test_legacy_repeats_crash_on_solvent_holder(self):
        for pl in (True, False):
            seq = self.play(legacy_saboteur(), pl)
            self.assertGreaterEqual(sum(seq), 3, (pl, seq))
            self.assertTrue(seq[-1], (pl, seq))  # still crashing on its last turn

    def test_value_aware_stops_repeating(self):
        for pl in (True, False):
            seq = self.play(load_profile("Saboteur"), pl)
            self.assertLess(sum(seq), 3, (pl, seq))
            self.assertFalse(seq[-1], (pl, seq))
            # once it has stopped crashing the solvent holder it does not go back to it
            first_stop = seq.index(False)
            self.assertFalse(any(seq[first_stop:]), (pl, seq))


class TestAggroUnaffected(unittest.TestCase):
    def test_aggro_profile_flag_off(self):
        self.assertFalse(load_profile("Aggro").saboteur_crash_value_aware)
        self.assertTrue(load_profile("Saboteur").saboteur_crash_value_aware)


if __name__ == "__main__":
    unittest.main()
