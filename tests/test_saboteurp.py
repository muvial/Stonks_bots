"""Target-focused SaboteurP profile."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_profiles_saboteur import build  # noqa: E402

from bolsa_bot import Card, TurnPlan, RulesEngine, parse_room_state  # noqa: E402
from bolsa_bot.engine import DecisionEngine  # noqa: E402
from bolsa_bot.models import COMPANIES  # noqa: E402
from bolsa_bot.profiles import list_profiles  # noqa: E402
from bolsa_bot.profiles import load_profile as _load_profile  # noqa: E402


def load_profile(name):
    """Load a profile; SaboteurP gets a test target since the shipped profile has none."""
    cfg = _load_profile(name)
    if name.lower() == "saboteurp" and not cfg.target_display_names:
        cfg.target_display_names = ["TargetPlayer"]
    return cfg
from bolsa_bot.rules import compute_raw_price_changes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def prices():
    return {c: 1000 for c in COMPANIES}


def modes():
    return [(3, True), (3, False), (4, True), (4, False), (6, True), (6, False)]


def scenario(n=3, pl=True, hands=None):
    players = [
        ("bot", 10000, {"slot-a": 8}),
        ("opp", 10000, {"slot-a": 16}),
        ("other", 6000, {"slot-b": 8}),
    ]
    for i in range(3, n):
        players.append((f"extra{i}", 4000, {"slot-d": 2}))
    st = build(
        prices(),
        players,
        hands or ["slot-a:A:1", "slot-c:C:1", "slot-c:D:1", "slot-b:B:1"],
        purchase_limit=pl,
    )
    st.players["opp"].display_name = "  targetplayer "
    return st


def signature(plan):
    return (
        list(plan.pre_trades),
        plan.card_id,
        plan.target_company_id,
        list(plan.post_trades),
        plan.score,
    )


def simulate(st, plan):
    return RulesEngine.simulate_turn(
        st,
        "bot",
        TurnPlan(
            pre_trades=list(plan.pre_trades),
            card_id=plan.card_id,
            target_company_id=plan.target_company_id,
            crash_priority_order=plan.crash_priority_order,
            post_trades=list(plan.post_trades),
            end_turn=True,
        ),
    )


class TestSaboteurP(unittest.TestCase):
    def test_profile_loads_and_engine_is_generic(self):
        self.assertIn("SaboteurP", list_profiles())
        cfg = _load_profile("saboteurp")
        self.assertEqual(cfg.profile, "SaboteurP")
        self.assertEqual(cfg.strategy, "saboteur")
        self.assertEqual(cfg.target_display_names, [])
        self.assertEqual(load_profile("Saboteur").target_display_names, [])
        self.assertEqual(load_profile("Aggro").target_display_names, [])
        source = (ROOT / "bolsa_bot" / "engine.py").read_text(encoding="utf-8")
        self.assertNotIn("targetplayer", source.casefold())

    def test_flexible_card_hold_is_only_enabled_for_aggro(self):
        self.assertEqual(load_profile("Aggro").flexible_card_hold_weight, 1500)
        self.assertEqual(load_profile("Saboteur").flexible_card_hold_weight, 0)
        self.assertEqual(load_profile("SaboteurP").flexible_card_hold_weight, 0)

    def test_detection_is_case_insensitive_and_configurable(self):
        st = scenario()
        eng = DecisionEngine(load_profile("SaboteurP"))
        self.assertEqual(eng._target_player_id(st, "bot"), "opp")

        cfg = load_profile("SaboteurP")
        cfg.target_display_names = ["OTHER"]
        self.assertEqual(DecisionEngine(cfg)._target_player_id(st, "bot"), "other")

        # Never target ourselves, and don't match partial names.
        st.players["bot"].display_name = "targetplayer"
        st.players["opp"].display_name = "targetplayer2"
        self.assertIsNone(eng._target_player_id(st, "bot"))

    def test_detection_from_parsed_room(self):
        raw = {
            "players": [
                {"playerId": "x", "displayName": "Me"},
                {"playerId": "y", "displayName": "targetplayer"},
            ],
            "game": {
                "viewerId": "x",
                "players": [
                    {"id": "x", "cash": 3000, "holdings": {}, "handSize": 1},
                    {"id": "y", "cash": 3000, "holdings": {}, "handSize": 1},
                ],
                "prices": prices(),
                "turnOrder": ["x", "y"],
                "activePlayerId": "x",
            },
        }
        st = parse_room_state(raw)
        self.assertEqual(
            DecisionEngine(load_profile("SaboteurP"))._target_player_id(st, "x"), "y"
        )

    def test_fallback_when_target_absent_or_eliminated(self):
        for n, pl in modes():
            for case in ("absent", "eliminated"):
                with self.subTest(n=n, pl=pl, case=case):
                    st = scenario(n, pl)
                    if case == "absent":
                        st.players["opp"].display_name = "Someone else"
                    else:
                        p = st.players["opp"]
                        p.eliminated = True
                        p.cash = 0
                        p.hand_size = 0
                        p.holdings = {c: 0 for c in COMPANIES}
                    targeted = DecisionEngine(load_profile("SaboteurP")).choose_turn(
                        st, "bot", events=[]
                    )
                    normal = DecisionEngine(load_profile("Saboteur")).choose_turn(
                        st, "bot", events=[]
                    )
                    self.assertEqual(signature(targeted), signature(normal))
                    self.assertNotIn("target_player", targeted.diagnostics)

    def test_targets_in_all_modes_and_avoids_pumping_target(self):
        for n, pl in modes():
            with self.subTest(n=n, pl=pl):
                st = scenario(n, pl)
                plan = DecisionEngine(load_profile("SaboteurP")).choose_turn(
                    st, "bot", events=[]
                )
                self.assertEqual(plan.diagnostics.get("target_player"), "opp")
                out = simulate(st, plan)
                target = st.players["opp"]
                raw, _ = compute_raw_price_changes(
                    st.prices, Card.from_id(plan.card_id), plan.target_company_id
                )
                for c in COMPANIES:
                    if target.holdings[c] > 0 and c in raw:
                        self.assertLessEqual(raw[c], st.prices[c], (c, plan))
                self.assertLessEqual(
                    out.state.players["opp"].net_worth(out.state.prices),
                    target.net_worth(st.prices),
                )
                buys = [
                    t.company_id
                    for t in list(plan.pre_trades) + list(plan.post_trades)
                    if t.side == "buy"
                ]
                self.assertNotIn("slot-a", buys)

    def test_targets_configured_player_instead_of_richest(self):
        # Two symmetric opponents; the configured target should take the damage.
        for chosen in ("opp", "other"):
            with self.subTest(chosen=chosen):
                st = build(
                    prices(),
                    [
                        ("bot", 20000, {}),
                        ("opp", 2000, {"slot-a": 12}),
                        ("other", 2000, {"slot-b": 12}),
                    ],
                    ["slot-c:D:1", "slot-d:E:1"],
                    purchase_limit=True,
                )
                cfg = load_profile("SaboteurP")
                cfg.target_display_names = [chosen]
                plan = DecisionEngine(cfg).choose_turn(st, "bot", events=[])
                out = simulate(st, plan)
                rival = "other" if chosen == "opp" else "opp"
                loss = lambda pid: (
                    st.players[pid].net_worth(st.prices)
                    - out.state.players[pid].net_worth(out.state.prices)
                )
                self.assertGreater(loss(chosen), loss(rival))

    def test_eliminates_vulnerable_target(self):
        p = prices()
        p["slot-a"] = 300
        st = build(
            p,
            [
                ("bot", 5000, {"slot-b": 2}),
                ("opp", 0, {"slot-a": 20}),
                ("other", 3000, {"slot-c": 8}),
            ],
            ["slot-d:D:1", "slot-b:A:1"],
            purchase_limit=True,
        )
        st.players["opp"].display_name = "targetplayer"
        plan = DecisionEngine(load_profile("SaboteurP")).choose_turn(st, "bot", events=[])
        self.assertTrue(simulate(st, plan).state.players["opp"].eliminated)

    def test_fades_toward_normal_saboteur_when_target_far_behind(self):
        st = scenario()
        st.players["opp"].cash = 1000
        st.players["opp"].holdings = {c: 0 for c in COMPANIES}
        st.players["other"].cash = 30000
        targeted = DecisionEngine(load_profile("SaboteurP")).choose_turn(
            st, "bot", events=[]
        )
        normal = DecisionEngine(load_profile("Saboteur")).choose_turn(st, "bot", events=[])
        self.assertEqual(targeted.diagnostics["target_strength"], 0.0)
        self.assertEqual(signature(targeted), signature(normal))

    def test_optional_gate(self):
        cfg = load_profile("SaboteurP")
        cfg.target_respect_gate = True
        eng = DecisionEngine(cfg)
        self.assertIsNone(eng._target_player_id(scenario(4, False), "bot"))
        self.assertEqual(eng._target_player_id(scenario(4, True), "bot"), "opp")
        self.assertEqual(eng._target_player_id(scenario(3, False), "bot"), "opp")

    def test_cli_assign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(ROOT / "run_bot.py", root / "run_bot.py")
            shutil.copytree(
                ROOT / "bolsa_bot",
                root / "bolsa_bot",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            shutil.copytree(ROOT / "profiles", root / "profiles")
            proc = subprocess.run(
                [sys.executable, str(root / "run_bot.py"), "assign", "test-room", "SaboteurP"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc.stdout)["profile"], "SaboteurP")
            rooms = json.loads((root / "rooms.json").read_text(encoding="utf-8"))
            self.assertEqual(rooms, {"test-room": "SaboteurP"})


if __name__ == "__main__":
    unittest.main()
