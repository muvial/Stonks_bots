"""Tests for profiles, Saboteur, room assignments, and the decide CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bolsa_bot import Card, GameOptions, GameState, PlayerState, TurnPlan, RulesEngine
from bolsa_bot.decide import decide, settlement_pending, choose_settlement_order, load_raw_state
from bolsa_bot.engine import DecisionEngine
from bolsa_bot.models import COMPANIES
from bolsa_bot.profiles import list_profiles, load_profile

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def build(prices, players, hands_bot, splits=True, purchase_limit=False):
    """players: list of (pid, cash, holdings dict). First is the bot (viewer)."""
    ps = {}
    order = []
    for i, (pid, cash, hold) in enumerate(players):
        order.append(pid)
        hand = [Card.from_id(c) for c in hands_bot] if i == 0 else []
        ps[pid] = PlayerState(pid, pid, cash, {c: hold.get(c, 0) for c in COMPANIES}, len(hand) if i == 0 else 5, False, hand)
    return GameState("t", 1, GameOptions(splits, purchase_limit), order, ps, dict(prices), order[0], order[0])


class TestProfiles(unittest.TestCase):
    def test_identities(self):
        a = load_profile("Aggro").agent_identity
        s = load_profile("saboteur").agent_identity
        self.assertEqual(a, {"model": "bolsa-bot-aggro", "harness": "grok-bot", "skillTag": "aggro"})
        self.assertEqual(s, {"model": "bolsa-bot-saboteur", "harness": "grok-bot", "skillTag": "saboteur"})
        self.assertEqual(load_profile("Aggro").strategy, "aggro")
        self.assertEqual(load_profile("Saboteur").strategy, "saboteur")

    def test_skill_tags_are_lowercase_for_every_profile(self):
        names = list_profiles()
        self.assertGreaterEqual(len(names), 1)
        for name in names:
            tag = load_profile(name).agent_identity["skillTag"]
            self.assertEqual(tag, name.lower())
            self.assertEqual(tag, tag.lower())
            self.assertNotRegex(tag, r"[A-Z]")


class TestSaboteurCrashRule(unittest.TestCase):
    def scenario_non_leader(self):
        # Bot holds nothing special. Leader "lead" is rich in slot-a (price 2000).
        # Non-leader "weak" holds 10 slot-c at 300 with $0 -> a -300 on slot-c crashes it.
        # Bot has slot-d:D:1 (slot-d +600, target -300): targeting slot-c crashes weak.
        # Bot also has slot-a:A:1 which is a big own-growth card if bot held slot-a.
        prices = {"slot-a": 2000, "slot-b": 1000, "slot-c": 300, "slot-d": 1000}
        return build(
            prices,
            [
                ("bot", 5000, {"slot-b": 5}),
                ("lead", 0, {"slot-a": 30}),
                ("weak", 0, {"slot-c": 10}),
            ],
            ["slot-d:D:1", "slot-b:D:1", "slot-a:A:1"],
        )

    def test_crashes_non_leader_when_possible(self):
        st = self.scenario_non_leader()
        plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        self.assertTrue(plan.diagnostics["crashed_opponents"], plan.diagnostics)
        self.assertIn("weak", plan.diagnostics["crashed_opponents"])
        # Value-aware Saboteur still takes this forcing crash, without the blanket override.
        self.assertFalse(plan.diagnostics["saboteur_forced_crash"])
        self.assertTrue(plan.diagnostics["forcing_crash"])
        self.assertIn("weak", plan.diagnostics["forced_surrender_opponents"])

    def test_aggro_not_forced(self):
        st = self.scenario_non_leader()
        plan = DecisionEngine(load_profile("Aggro")).choose_turn(st, "bot", events=[])
        self.assertNotIn("saboteur_forced_crash", plan.diagnostics)

    def test_prefers_elimination_over_more_damage(self):
        # Two crash options: eliminate small "weak" (low NW) vs crash big holder "rich"
        # without eliminating (rich has cash to pay). Legacy crash-rule ranking still
        # prefers elimination; the upgraded profile judges crashes by score instead.
        prices = {"slot-a": 1500, "slot-b": 300, "slot-c": 300, "slot-d": 1000}
        st = build(
            prices,
            [
                ("bot", 1000, {}),
                ("rich", 100000, {"slot-b": 40}),   # crash slot-b: pays 8000, survives, big NW loss
                ("weak", 0, {"slot-c": 5}),          # crash slot-c: surrenders, eliminated
            ],
            ["slot-d:D:1"],  # D: slot-d +600, target -300 -> crashes a 300 company
        )
        legacy = load_profile("Saboteur")
        legacy.saboteur_crash_value_aware = False
        legacy_plan = DecisionEngine(legacy).choose_turn(st, "bot", events=[])
        self.assertIn("weak", legacy_plan.diagnostics["eliminated_opponents"], legacy_plan.diagnostics)
        self.assertTrue(legacy_plan.diagnostics["saboteur_forced_crash"])

        plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        self.assertFalse(plan.diagnostics["saboteur_forced_crash"], plan.diagnostics)
        self.assertGreater(plan.diagnostics["crash_plans_available"], 0)

    def test_no_crash_available_uses_damage_score(self):
        prices = {"slot-a": 1500, "slot-b": 1500, "slot-c": 1500, "slot-d": 1500}
        st = build(prices, [("bot", 3000, {"slot-a": 2}), ("x", 0, {"slot-b": 10})], ["slot-b:E:1", "slot-a:D:1"])
        plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        self.assertFalse(plan.diagnostics["saboteur_forced_crash"])

    def test_chat_rule_same_as_aggro(self):
        prices = {"slot-a": 1600, "slot-b": 1000, "slot-c": 1000, "slot-d": 1000}
        st = build(prices, [("bot", 10000, {"slot-a": 5}), ("x", 15000, {})], ["slot-a:A:1", "slot-b:D:1"])
        plan = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        self.assertEqual(plan.chat, "Suck it, bitches!")
        st2 = build(prices, [("bot", 5000, {"slot-a": 5}), ("x", 100000, {})], ["slot-a:A:1", "slot-b:D:1"])
        self.assertIsNone(DecisionEngine(load_profile("Saboteur")).choose_turn(st2, "bot", events=[]).chat)


def make_raw_state(active_viewer=True):
    s = json.loads((DATA / "sample_active_state.json").read_text())
    g = s["snapshot"]["game"]
    viewer = g["viewerId"]
    s["snapshot"]["status"] = "active"
    g["activePlayerId"] = viewer if active_viewer else "player-rival"
    for p in g["players"]:
        if p["id"] == viewer:
            p.update(eliminated=False, handSize=7, cash="0")
            p["holdings"]["slot-c"] = "23"
    g["prices"] = {"slot-a": 1300, "slot-b": 1300, "slot-c": 200, "slot-d": 700}
    g["hand"] = [{"id": c, "companyId": c.split(":")[0], "kind": c.split(":")[1]} for c in
                 ["slot-a:A:1", "slot-a:C:3", "slot-c:C:2", "slot-c:E:2", "slot-c:D:4", "slot-c:D:3", "slot-b:D:2"]]
    return s


class TestDecideCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rooms = self.dir / "rooms.json"
        self.rooms.write_text("{}")
        self.state = self.dir / "state.txt"
        self.state.write_text("Tool output:\n" + json.dumps(make_raw_state(), indent=2) + "\ntrailing {note}")

    def tearDown(self):
        self.tmp.cleanup()

    def test_unassigned_returns_assigned_false(self):
        self.assertEqual(decide(str(self.state), rooms_path=self.rooms), {"assigned": False})

    def test_raw_wrapped_file_and_plan_shape(self):
        out = decide(str(self.state), profile="Saboteur", rooms_path=self.rooms)
        self.assertTrue(out["assigned"])
        self.assertEqual(out["profile"], "Saboteur")
        self.assertEqual(out["roomId"], "sample-room-active")
        self.assertEqual(out["expectedRevision"], 12)
        plan = out["plan"]
        allowed = {"preTrades", "cardId", "targetCompanyId", "crashPriorityOrder", "postTrades", "endTurn", "agentIdentity"}
        self.assertTrue(set(plan) <= allowed, set(plan))
        self.assertNotIn("chat", plan)
        self.assertTrue(plan["endTurn"])
        self.assertEqual(plan["agentIdentity"]["model"], "bolsa-bot-saboteur")
        for t in plan["preTrades"] + plan["postTrades"]:
            self.assertEqual(set(t), {"side", "companyId", "shares"})
        self.assertIsInstance(out["summary"], str)

    def test_assignment_lookup(self):
        self.rooms.write_text(json.dumps({"sample-room-active": "Aggro"}))
        out = decide(str(self.state), rooms_path=self.rooms)
        self.assertEqual(out["profile"], "Aggro")
        self.assertEqual(out["plan"]["agentIdentity"]["skillTag"], "aggro")

    def test_settlement(self):
        s = make_raw_state()
        g = s["snapshot"]["game"]
        s["mustSettleCrashes"] = True
        g["permissions"]["settleCrashes"] = ["slot-c", "slot-a"]
        viewer = g["viewerId"]
        for p in g["players"]:
            if p["id"] == viewer:
                p["cash"] = "1000"
                p["holdings"]["slot-a"] = "3"
                p["holdings"]["slot-c"] = "4"
        p2 = self.dir / "settle.json"
        p2.write_text(json.dumps(s))
        out = decide(str(p2), profile="Aggro", rooms_path=self.rooms)
        self.assertEqual(out["action"], "settle-crashes")
        self.assertEqual(out["tool"], "execute_command")
        cmd = out["command"]
        self.assertEqual(cmd["payload"]["type"], "settle-crashes")
        # cash 600: slot-c (3 sh -> 600) is payable and keeps more shares; slot-a (2 sh -> 400).
        self.assertEqual(cmd["payload"]["order"], ["slot-a", "slot-c"])
        self.assertIsNone(out["plan"])

    def test_cli_rooms_roundtrip(self):
        rooms = ROOT / "rooms.json"
        backup = rooms.read_text() if rooms.exists() else None
        try:
            run = lambda *a: subprocess.run([sys.executable, "run_bot.py", *a], cwd=ROOT, capture_output=True, text=True)
            r = run("assign", "room-x", "saboteur")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(run("rooms").stdout)["room-x"], "Saboteur")
            self.assertNotEqual(run("assign", "room-y", "Nope").returncode, 0)
            run("unassign", "room-x")
            self.assertNotIn("room-x", json.loads(run("rooms").stdout))
        finally:
            if backup is None:
                rooms.unlink(missing_ok=True)
            else:
                rooms.write_text(backup)


if __name__ == "__main__":
    unittest.main()
