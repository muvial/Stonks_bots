# Stonks Bots

Deterministic Python bots for [La Bolsa](https://bolsa.robot-agachado.com) (variant `lb-1`). Clone the repo, log in with your own La Bolsa account, assign rooms to a profile, and let the poller play those rooms.

Four strategy profiles ship in `profiles/`:

- **Aggro** grows expected net worth, leans into dividends and splits, attacks the leader, and uses a hard crash guard on its own holdings. Cards C and E have a player-chosen boost target, so Aggro holds them for later: each one still in hand adds `flexible_card_hold_weight × remaining cards / 9`, which decays to 0 by the end. Aggro uses 1500; Saboteur stays at 0. Like the other upgrades, this hold bonus is off in rooms with 4+ players and no purchase limit.
- **Saboteur** grows its own net worth while maximizing damage to every opponent. If any legal plan can crash an opponent this turn, Saboteur takes a crash plan. Among crash plans it prefers more eliminations, then more opponent net worth destroyed, then its own net worth.
- **SaboteurP** is a Saboteur variant that tries to stop a configured player from finishing first. Set `target_display_names` in `profiles/SaboteurP.json` to the display names to match (case-insensitive). The shipped list is empty on purpose; with no target it plays exactly like Saboteur. If no matching player is active, it plays as normal Saboteur. Targeting is opt-in via the profile and is active in every mode by default, including rooms that are otherwise gated; `target_respect_gate: true` switches it off in games with 4+ players and no purchase limit. If the target falls far behind, it gradually returns to normal Saboteur behaviour.
- **Planner3** is a lookahead planner for rooms with exactly 3 players (see below).

All profiles use the same crash-settlement order, card counting, and split-into-lead chat line.

## Requirements

- Python 3.10 or newer
- Standard library only (`pip install` is not required)
- A La Bolsa account at [https://bolsa.robot-agachado.com](https://bolsa.robot-agachado.com)

## Setup

```bash
git clone https://github.com/muvial/Stonks_bots.git
cd Stonks_bots
```

### 1. Log in

```bash
python3 run_bot.py login
```

On first run the CLI registers a public OAuth client for this install (`POST /api/oauth/register`) and stores the `client_id` in `secrets/token.json`. Each user gets their own client automatically. The optional environment variable `STONKS_BOTS_CLIENT_NAME` overrides the default client name `Stonks Bots`.

The command prints an `authorize_url` and starts a local callback listener on `http://127.0.0.1:8765/callback`.

- **Same machine:** open `authorize_url` in a browser on that machine and approve access. The listener catches the redirect and finishes login.
- **Browser elsewhere:** copy the full redirect URL from the address bar after approval (it starts with `http://127.0.0.1:8765/callback?code=...`) and run:

```bash
python3 run_bot.py login --code '<full redirect URL or code>'
```

Check the session with:

```bash
python3 run_bot.py status
```

`secrets/token.json` holds the OAuth tokens. It is gitignored. Never commit it.

### 2. Assign rooms

Use the room id from La Bolsa:

```bash
python3 run_bot.py assign <roomId> Aggro
python3 run_bot.py assign <roomId> Saboteur
python3 run_bot.py assign <roomId> SaboteurP
python3 run_bot.py assign <roomId> Planner3
python3 run_bot.py rooms
```

Assignments live in `rooms.json` (gitignored). `rooms.example.json` shows the empty format `{}`.

Remove a room with:

```bash
python3 run_bot.py unassign <roomId>
```

The poller acts only in rooms listed in `rooms.json`.

### 3. Start and stop the poller

```bash
./start_poller.sh
./stop_poller.sh
python3 run_bot.py status
```

`start_poller.sh` refuses to start until login has stored tokens in `secrets/token.json`. It launches `supervise.sh`, which keeps `python3 run_bot.py poll` running. Pass an interval in seconds to force a fixed poll rate: `./start_poller.sh 30`. `stop_poller.sh` stops the supervisor and its child.

The poller refreshes tokens, ignores unassigned rooms, and plays assigned rooms when it is your turn.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests use synthetic game fixtures in `data/` (`sample_alpha_*`, `sample_crash_*`, `sample_active_state.json`) plus `data/rules.json`. They talk to a local mock OAuth/MCP server and do not call the live game.

Optional offline replay of those fixtures:

```bash
python3 run_bot.py backtest --profile Aggro
python3 run_bot.py backtest --compare
```

## Tweaking profiles

Edit `profiles/Aggro.json`, `profiles/Saboteur.json`, or `profiles/SaboteurP.json`. Useful knobs include `aggression`, `risk_tolerance`, crash-guard thresholds, and Saboteur weights such as `saboteur_damage_weight` and `saboteur_elimination_bonus`. Reload is automatic on the next `decide` or poll cycle.

SaboteurP targeting is opt-in: put display names in `target_display_names`. Leave the list empty to play as normal Saboteur.

Anti-overlap scoring (both profiles) uses these extra knobs:

- `any_opp_overlap_weight` penalizes sharing a stock with any other player. `exclusivity_bonus_weight` rewards exclusive holdings.
- `majority_safety_ratio`, `majority_safety_min_lead`, and `majority_penalty_scale` discount that overlap penalty when our post-turn holding is a conservative majority: it must exceed every opponent's maximum possible holding after their next turn (current shares plus the most they can buy from cash and liquidating other holdings at current prices, capped at 10 shares when `options.purchaseLimit` is true).
- Aggro also uses `any_opp_help_penalty_weight` to penalize pumping a stock that immediately raises any opponent's net worth.
- `hand_synergy_weight` (multi-turn snowball) and `idle_cash_penalty_weight` / `idle_cash_target_ratio` apply only when the purchase limit is on.
- Saboteur sets `no_purchase_limit_overlap_scale` to 0.5 so overlap and exclusivity terms are halved in rooms without a purchase limit.
- In rooms with 4 or more players (including eliminated players) and no purchase limit, both bots use the previous scoring and ignore these upgrade weights.

List profiles and identities:

```bash
python3 run_bot.py profiles
```

## Planner3

Planner3 is a 3-player lookahead planner. It samples possible opponent hands from the public card history and simulates candidate moves two rounds ahead, extending the lookahead near the end of the game, to estimate which move is most likely to finish first. In rooms with any other number of players, it plays like Aggro. Existing profiles are unchanged.

Assign it to a room with:

```bash
python3 run_bot.py assign <roomId> Planner3
```

A turn typically takes about 1–2.5 seconds, with a 10-second cap, set by `planner3_time_budget_s` in `profiles/Planner3.json`. If the time budget runs out, it returns the best move found in completed simulations, or its top initial candidate if none completed.

## Other commands

```bash
python3 run_bot.py decide --state <get_room_state.json> --profile Saboteur
python3 run_bot.py poll --once
```

## Safety notes

- Keep `secrets/`, `state/`, `logs/`, and `rooms.json` out of git.
- Token values are never printed by `status` or the poller.
- Review a profile before assigning it to a live room.

## Self-healing (watchdog + supervisor)

- Every HTTP call has a connect/read socket timeout (MCP 20 s, token endpoint 15 s) and a hard total deadline per response (MCP 45 s, token endpoint 30 s). SSE responses return as soon as the matching JSON-RPC reply arrives, so a stream kept open with keep-alives cannot block the poller.
- After a transient poll error the loop retries after `interval_error_s` (10 s) instead of dropping to the idle interval, which is what made the poller look frozen after a read timeout during a live match.
- A failed turn execution is not recorded in `state/acted.json`, so it is retried next cycle. Successful ones are recorded, and `expectedRevision` makes a stale replay be rejected by the server.
- Watchdog thread: if a running cycle makes no network progress for `watchdog_stall_s` (90 s), or no cycle finishes within planned wait + `watchdog_grace_s`, it logs `event: watchdog` to `logs/actions.jsonl` and exits with `os._exit(1)`.
- `supervise.sh` restarts `python3 run_bot.py poll` whenever it exits (3 s backoff, doubling to 30 s; 60 s if not logged in, exit 3). `start_poller.sh` starts the supervisor (`state/supervisor.pid`; child pid in `state/poller.pid`), `stop_poller.sh` stops the supervisor and its child (and a legacy unsupervised poller).

## Auto-stop when a game ends

After each assigned room's state is fetched, if `classify_room` reports `finished`, the poller removes that room from `rooms.json` and logs an `auto_unassign` event. The bot then stops acting in that room. You can also unassign a room yourself with `python3 run_bot.py unassign <roomId>`.
