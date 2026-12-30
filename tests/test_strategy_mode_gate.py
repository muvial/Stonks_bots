"""The strategy upgrade is disabled in 4+ player rooms without a purchase limit."""

import copy
import importlib
import importlib.util
import json
import os
import random
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from bolsa_bot.card_counter import CardCounter
from bolsa_bot.engine import DecisionEngine
from bolsa_bot.models import COMPANIES, Card, GameOptions, GameState, PlayerState, TurnPlan
from bolsa_bot.profiles import load_profile
from bolsa_bot.rules import RulesEngine, build_full_deck


PROFILES = ("Aggro", "Saboteur")


def make_state(n=4, pl=False, seed=0):
    rng = random.Random(seed)
    deck = build_full_deck()
    rng.shuffle(deck)
    pids = [f"P{i}" for i in range(n)]
    players = {}
    for i, pid in enumerate(pids):
        hand = deck[i * 10:i * 10 + 3]
        if seed == 0:
            cash = 10000 if pl else 3000
            holdings = {c: 0 for c in COMPANIES}
        else:
            cash = rng.choice([0, 1000, 3000, 8000])
            holdings = {c: rng.choice([0, 0, 1, 2, 4, 8]) for c in COMPANIES}
        players[pid] = PlayerState(
            pid, pid, cash, holdings, len(hand), False,
            list(hand) if i == 0 else [],
        )
    prices = {
        c: 1000 if seed == 0 else rng.choice([500, 800, 1000, 1300, 1600, 2100])
        for c in COMPANIES
    }
    return GameState(
        "test-room", 1, GameOptions(splits=True, purchase_limit=pl),
        pids, players, prices, pids[0], pids[0],
    )


def legacy_config(name):
    return replace(
        load_profile(name),
        any_opp_overlap_weight=0.0,
        any_opp_help_penalty_weight=0.0,
        exclusivity_bonus_weight=0.0,
        hand_synergy_weight=0.0,
        idle_cash_penalty_weight=0.0,
        majority_penalty_scale=1.0,
        no_purchase_limit_overlap_scale=1.0,
    )


def load_reference():
    """Load an optional separate checkout of the previous bots."""
    root = os.environ.get("BOLSA_REFERENCE_BOT")
    if not root:
        return None
    pkg = "reference_bolsa_bot"
    if pkg not in sys.modules:
        base = Path(root) / "bolsa_bot"
        spec = importlib.util.spec_from_file_location(
            pkg, str(base / "__init__.py"), submodule_search_locations=[str(base)]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg] = mod
        spec.loader.exec_module(mod)
    return pkg


SAMPLES = [
    (4, 0, False),
    (4, 1, False),
    (4, 2, False),
    (4, 3, False),
    (4, 4, True),
    (4, 5, False),
    (6, 0, False),
    (6, 2, True),
]


def sample_state(n, seed, eliminate):
    st = make_state(n, False, seed)
    if eliminate:
        # Eliminate players until only three remain.
        for pid in st.turn_order[3:]:
            p = st.players[pid]
            p.eliminated = True
            p.cash = 0
            p.hand_size = 0
            p.holdings = {c: 0 for c in COMPANIES}
    return st


def action(plan):
    return {
        "pre_trades": [[t.side, t.company_id, t.shares] for t in plan.pre_trades],
        "card_id": plan.card_id,
        "target_company_id": plan.target_company_id,
        "post_trades": [[t.side, t.company_id, t.shares] for t in plan.post_trades],
        "crash_priority_order": plan.crash_priority_order,
        "end_turn": plan.end_turn,
    }


def score(engine, st, card=None, target=None):
    card = card or st.players["P0"].hand[0]
    if card.kind == "A":
        target = None
    elif target is None:
        target = next(c for c in COMPANIES if c != card.company_id)
    plan = TurnPlan(pre_trades=[], card_id=card.id, target_company_id=target, end_turn=True)
    out = RulesEngine.simulate_turn(st, "P0", plan)
    counter = CardCounter([], st.players["P0"].hand)
    if engine.config.strategy == "saboteur":
        result = engine._score_outcome_saboteur(st, out, "P0", counter)
    else:
        result = engine._score_outcome(st, out, "P0", counter)
    return out, result


# Actions recorded from the bots before this upgrade.
RECORDED_LIVE = {
    "Aggro:0": {
        "pre_trades": [
            [
                "buy",
                "slot-a",
                3
            ]
        ],
        "card_id": "slot-c:E:1",
        "target_company_id": "slot-a",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:1": {
        "pre_trades": [],
        "card_id": "slot-b:C:1",
        "target_company_id": "slot-c",
        "post_trades": [
            [
                "sell",
                "slot-d",
                2
            ]
        ],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:2": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-b",
                2
            ],
            [
                "sell",
                "slot-d",
                1
            ],
            [
                "buy",
                "slot-c",
                13
            ]
        ],
        "card_id": "slot-a:C:3",
        "target_company_id": "slot-c",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:3": {
        "pre_trades": [
            [
                "sell",
                "slot-c",
                1
            ],
            [
                "sell",
                "slot-d",
                4
            ],
            [
                "buy",
                "slot-a",
                3
            ]
        ],
        "card_id": "slot-a:B:3",
        "target_company_id": "slot-b",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:4": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-d",
                2
            ],
            [
                "buy",
                "slot-b",
                13
            ]
        ],
        "card_id": "slot-b:D:3",
        "target_company_id": "slot-c",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:5": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                2
            ],
            [
                "sell",
                "slot-b",
                2
            ],
            [
                "buy",
                "slot-c",
                4
            ]
        ],
        "card_id": "slot-a:E:4",
        "target_company_id": "slot-c",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:6": {
        "pre_trades": [
            [
                "buy",
                "slot-a",
                3
            ]
        ],
        "card_id": "slot-c:E:1",
        "target_company_id": "slot-a",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Aggro:7": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-c",
                2
            ],
            [
                "sell",
                "slot-d",
                1
            ],
            [
                "buy",
                "slot-b",
                47
            ]
        ],
        "card_id": "slot-a:C:3",
        "target_company_id": "slot-b",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:0": {
        "pre_trades": [
            [
                "buy",
                "slot-a",
                3
            ]
        ],
        "card_id": "slot-c:E:1",
        "target_company_id": "slot-a",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:1": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                2
            ],
            [
                "sell",
                "slot-d",
                2
            ],
            [
                "buy",
                "slot-c",
                5
            ]
        ],
        "card_id": "slot-b:C:1",
        "target_company_id": "slot-c",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:2": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-b",
                2
            ],
            [
                "sell",
                "slot-d",
                1
            ],
            [
                "buy",
                "slot-c",
                13
            ]
        ],
        "card_id": "slot-a:C:3",
        "target_company_id": "slot-c",
        "post_trades": [
            [
                "buy",
                "slot-d",
                2
            ]
        ],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:3": {
        "pre_trades": [
            [
                "sell",
                "slot-d",
                4
            ],
            [
                "buy",
                "slot-c",
                9
            ]
        ],
        "card_id": "slot-c:D:2",
        "target_company_id": "slot-d",
        "post_trades": [
            [
                "buy",
                "slot-a",
                1
            ]
        ],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:4": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-d",
                2
            ],
            [
                "buy",
                "slot-b",
                13
            ]
        ],
        "card_id": "slot-b:D:3",
        "target_company_id": "slot-a",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:5": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                2
            ]
        ],
        "card_id": "slot-a:E:4",
        "target_company_id": "slot-d",
        "post_trades": [
            [
                "buy",
                "slot-c",
                3
            ]
        ],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:6": {
        "pre_trades": [
            [
                "buy",
                "slot-a",
                3
            ]
        ],
        "card_id": "slot-c:E:1",
        "target_company_id": "slot-a",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    },
    "Saboteur:7": {
        "pre_trades": [
            [
                "sell",
                "slot-a",
                8
            ],
            [
                "sell",
                "slot-c",
                2
            ],
            [
                "sell",
                "slot-d",
                1
            ],
            [
                "buy",
                "slot-b",
                47
            ]
        ],
        "card_id": "slot-a:C:3",
        "target_company_id": "slot-b",
        "post_trades": [],
        "crash_priority_order": None,
        "end_turn": True
    }
}


class TestStrategyModeGate(unittest.TestCase):
    def test_large_room_without_limit_matches_previous_actions(self):
        for name in PROFILES:
            engine = DecisionEngine(load_profile(name))
            for idx, (n, seed, eliminate) in enumerate(SAMPLES):
                with self.subTest(profile=name, n=n, seed=seed, eliminated=eliminate):
                    st = sample_state(n, seed, eliminate)
                    before = copy.deepcopy(engine.config)
                    plan = engine.choose_turn(st.clone(), "P0")
                    self.assertEqual(action(plan), RECORDED_LIVE[f"{name}:{idx}"])
                    self.assertEqual(engine.config, before)

                    legacy = DecisionEngine(legacy_config(name))
                    legacy_plan = legacy.choose_turn(st.clone(), "P0")
                    self.assertEqual(asdict(plan), asdict(legacy_plan))
                    counter = CardCounter([], st.players["P0"].hand)
                    self.assertEqual(
                        engine._generate_post_trades(st, "P0", counter),
                        legacy._generate_post_trades(st, "P0", counter),
                    )
                    out, result = score(engine, st)
                    self.assertEqual(result, score(legacy, st)[1])
                    self.assertEqual(engine._holding_overlap_terms(st, "P0"), (0.0, 0.0))
                    self.assertEqual(engine._any_opp_help_penalty(st, out, "P0"), 0.0)
                    self.assertEqual(engine._hand_synergy_bonus(out.state, "P0"), 0.0)
                    risk = engine.assess_crash_risk(st, "P0", counter)
                    self.assertEqual(engine._idle_cash_penalty(st, "P0", risk), 0.0)

    def test_gate_counts_eliminated_players(self):
        st = sample_state(4, 2, True)
        self.assertTrue(DecisionEngine._use_legacy_strategy(st))
        for n, pl, expected in [
            (2, False, False), (3, False, False), (3, True, False),
            (4, True, False), (4, False, True), (5, False, True),
            (6, False, True), (6, True, False),
        ]:
            self.assertEqual(
                DecisionEngine._use_legacy_strategy(make_state(n, pl, 1)), expected
            )

    def test_large_room_disables_majority_discount_for_legacy_crowding(self):
        for name in PROFILES:
            cfg = load_profile(name)
            cfg.crowded_holding_penalty_weight = 0.1
            st = make_state(4, False, 1)
            for pid, p in st.players.items():
                p.cash = 0
                p.holdings = {c: 0 for c in COMPANIES}
            st.players["P0"].holdings["slot-a"] = 30
            st.players["P1"].holdings["slot-a"] = 3
            engine = DecisionEngine(cfg)
            self.assertTrue(engine.has_safe_superior_majority(st, "P0", "slot-a"))
            expected = 30 * st.prices["slot-a"] * 0.1 * (3 / 33)
            self.assertAlmostEqual(engine._holding_overlap_terms(st, "P0")[0], expected)

    def test_upgrade_remains_active_in_three_player_and_limited_rooms(self):
        for name in PROFILES:
            for n, pl in [(3, False), (3, True), (4, True), (6, True)]:
                with self.subTest(profile=name, n=n, purchase_limit=pl):
                    cfg = load_profile(name)
                    engine = DecisionEngine(cfg)
                    st = make_state(n, pl, 1)
                    st.players["P0"].hand = [
                        Card.from_id("slot-a:D:1"),
                        Card.from_id("slot-b:A:1"),
                        Card.from_id("slot-b:D:2"),
                    ]
                    st.players["P0"].hand_size = 3
                    st.prices = {c: 1000 for c in COMPANIES}
                    for p in st.players.values():
                        p.cash = 0
                        p.holdings = {c: 0 for c in COMPANIES}
                    st.players["P0"].cash = 5000
                    st.players["P0"].holdings["slot-a"] = 10
                    st.players["P0"].holdings["slot-b"] = 5
                    st.players["P1"].holdings["slot-a"] = 3

                    card = st.players["P0"].hand[0]
                    out = RulesEngine.simulate_turn(
                        st, "P0",
                        TurnPlan(pre_trades=[], card_id=card.id,
                                 target_company_id="slot-d", end_turn=True),
                    )
                    after = out.state
                    crowd, exclusive = engine._holding_overlap_terms(after, "P0")
                    self.assertGreater(crowd, 0.0)
                    self.assertGreater(exclusive, 0.0)
                    undiscounted = DecisionEngine(replace(cfg, majority_penalty_scale=1.0))
                    if engine.has_safe_superior_majority(after, "P0", "slot-a"):
                        self.assertAlmostEqual(
                            crowd,
                            undiscounted._holding_overlap_terms(after, "P0")[0]
                            * cfg.majority_penalty_scale,
                        )
                    else:
                        self.fail("Expected a safe majority in this test state")

                    help_pen = engine._any_opp_help_penalty(st, out, "P0")
                    if cfg.any_opp_help_penalty_weight > 0:
                        self.assertGreater(help_pen, 0.0)
                    else:
                        self.assertEqual(help_pen, 0.0)
                    synergy = engine._hand_synergy_bonus(after, "P0")
                    cash_pen = engine._idle_cash_penalty(
                        after, "P0",
                        engine.assess_crash_risk(
                            after, "P0", CardCounter([], after.players["P0"].hand)
                        ),
                    )
                    if pl:
                        self.assertGreater(synergy, 0.0)
                        self.assertGreater(cash_pen, 0.0)
                    else:
                        self.assertEqual(synergy, 0.0)
                        self.assertEqual(cash_pen, 0.0)
                    self.assertNotEqual(
                        score(engine, st, card, "slot-d")[1][0],
                        score(DecisionEngine(legacy_config(name)), st, card, "slot-d")[1][0],
                    )



    def test_direct_comparison_with_reference_checkout(self):
        pkg = load_reference()
        if pkg is None:
            self.skipTest("BOLSA_REFERENCE_BOT is not set")
        profiles = importlib.import_module(pkg + ".profiles")
        engine = importlib.import_module(pkg + ".engine")
        models = importlib.import_module(pkg + ".models")

        def convert(st):
            players = {}
            for pid, p in st.players.items():
                players[pid] = models.PlayerState(
                    p.player_id, p.display_name, p.cash, dict(p.holdings),
                    p.hand_size, p.eliminated,
                    [models.Card.from_id(c.id) for c in p.hand],
                )
            return models.GameState(
                st.room_id, st.revision,
                models.GameOptions(st.options.splits, st.options.purchase_limit),
                list(st.turn_order), players, dict(st.prices),
                st.active_player_id, st.viewer_id,
            )

        for name in PROFILES:
            new = DecisionEngine(load_profile(name))
            live = engine.DecisionEngine(profiles.load_profile(name))
            for n, seed, eliminate in SAMPLES:
                with self.subTest(profile=name, n=n, seed=seed, eliminated=eliminate):
                    st = sample_state(n, seed, eliminate)
                    self.assertEqual(
                        json.loads(json.dumps(asdict(new.choose_turn(st.clone(), "P0")))),
                        json.loads(json.dumps(asdict(live.choose_turn(convert(st), "P0")))),
                    )



if __name__ == "__main__":
    unittest.main()
