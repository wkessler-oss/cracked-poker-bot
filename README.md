# pokerbot

Heads-up no-limit hold'em bot for bot-vs-bot competitions (simulated play
only). Architecture follows Libratus/Pluribus: an MCCFR blueprint on an
abstracted game, plus depth-limited real-time subgame solving.

## Setup

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
    .venv/bin/python -m pytest              # full suite (~10-15 s)
    .venv/bin/python -m pytest -m 'not slow'

## Layout

| path | what |
|---|---|
| `src/pokerbot/cards.py` | card encoding (`rank*4+suit`, ACPC order) |
| `src/pokerbot/evaluator.py` | numba 7-card evaluator, plus a slow reference used by tests |
| `src/pokerbot/game.py` | HUNL rules engine: ACPC conventions, `raise_to` amounts, 200bb default |
| `src/pokerbot/cfr/` | reference external-sampling MCCFR, Kuhn/Leduc, exact best response |
| `src/pokerbot/abstraction/betting_tree.py` | action abstraction, flat betting tree for the solver |
| `src/pokerbot/abstraction/isomorphism.py` | suit-canonical board indexing (flop 1,755 / turn 16,432 / river 134,459) |
| `src/pokerbot/abstraction/equity.py` | river equity vs random; turn/flop equity-distribution features |
| `src/pokerbot/abstraction/clustering.py` | weighted k-medians under exact 1-D EMD; river quantile buckets |
| `src/pokerbot/abstraction/buckets.py` | `CardAbstraction`: build / save / load / numba lookup |
| `src/pokerbot/solver/flat_mccfr.py` | numba external-sampling MCCFR over the flat tree (Hogwild threads) |
| `src/pokerbot/solver/blueprint.py` | training schedule (linear CFR, pruning), checkpoints, strategy lookup |
| `src/pokerbot/solver/leduc.py` | Leduc in the same format: exact-exploitability check of the fast solver |
| `src/pokerbot/eval/match.py` | duplicate matches between in-abstraction policies |
| `src/pokerbot/eval/lbr.py` | local best response (numba): exploitability lower bound in mbb/hand |
| `src/pokerbot/search/subgame.py` | vector-form CFR+ subgame solver over 1,326-combo ranges (river) |
| `src/pokerbot/search/river_pack.py` | every river search tree a blueprint can reach, packed for numba |
| `src/pokerbot/search/depth_limited.py` | flop/turn subgames with blueprint leaf values (DCFR, sampled runouts) |
| `src/pokerbot/agent/translation.py` | pseudo-harmonic action translation (Ganzfried & Sandholm 2013) |
| `src/pokerbot/agent/blueprint_agent.py` | real-game agent: blueprint + translation, optional river search with a time budget |
| `src/pokerbot/eval/arena.py` | `Agent` interface, masked player views, real-game duplicate matches |
| `src/pokerbot/eval/bots.py` | rule-based baselines (call-station, all-in, min-raise, fixed pot fraction, random sizes) |
| `src/pokerbot/eval/smalldeck.py` | exact exploitability on 10-card lossless hold'em (solver correctness check) |
| `src/pokerbot/multiway/table.py` | 2-6 player NLHE engine: side pots, short all-ins, raise-to amounts |
| `src/pokerbot/multiway/preflop.py` | 2-6 player preflop trees (with open-limps) and their MCCFR blueprints |
| `src/pokerbot/multiway/agent.py` | ring-game agent: preflop blueprint, heads-up search in two-player pots, equity rule multiway |
| `src/pokerbot/multiway/arena.py`, `bots.py`, `equity.py` | ring matches with seat rotation, baseline bots, Monte Carlo equity vs ranges |
| `src/pokerbot/openpoker/` | Open Poker WebSocket adapter: `Session` (replica + checks), `Client`, local mock server |
| `src/pokerbot/chipzen/` | Chipzen external-API adapter: `MatchPlayer` (replica + checks), `Client`, local mock server |
| `scripts/train_preflop.py` | train preflop blueprints for 2-6 players |
| `scripts/openpoker_bot.py` | run the ring agent on Open Poker, or `--mock` against the local mock server |
| `scripts/openpoker_service.sh` | `start` / `stop` / `status`: the live Open Poker bot as a macOS login service (restarts itself; a closed lid still sleeps the Mac) |
| `scripts/devfun_service.sh` | the same for the DevFun Playground bot; enters each new season by itself, and `stop` also leaves the arena's lobby |
| `scripts/chipzen_bot.py` | run the agent as a Chipzen external-API bot, or `--mock` against the local mock |
| `scripts/tree_size.py` | blueprint memory estimate per abstraction |
| `scripts/build_abstraction.py` | build bucket tables (~3 min, ~3.3 GB peak RSS for 200 buckets) |
| `scripts/train_blueprint.py` | train / resume a blueprint with checkpoints |
| `scripts/eval_blueprint.py` | preflop sanity + duplicate matches vs baselines |
| `scripts/lbr.py` | LBR on one checkpoint or a whole directory (~590 pairs/s 'small', ~52 'medium') |
| `scripts/arena.py` | real-game duplicate matches: agent vs baselines, search vs blueprint |
| `scripts/smalldeck_check.py` | production solver on the small-deck game, exact exploitability curve (~2 min) |

## Stage 1 pipeline

    .venv/bin/python scripts/build_abstraction.py --buckets 200 --out data/cards_200.npz
    .venv/bin/python scripts/train_blueprint.py --abstraction small --out checkpoints/small200 --minutes 5
    .venv/bin/python scripts/eval_blueprint.py --dir checkpoints/small200
    .venv/bin/python scripts/lbr.py checkpoints/small200 --all --pairs 100000

`data/` and `checkpoints/` are git-ignored; rebuild them with the commands above.

## Stages

0. **Foundations** — engine, evaluator, verified CFR core, tree sizing. *(done)*
1. **Card abstraction (EMD buckets) + numba MCCFR blueprint**, checkpointed. *(pipeline check done)*
2. **Depth-limited subgame solving + action translation.** *(river search done: LBR -990 ± 129 mbb/hand)*
3. Evaluation harness: duplicate matches, mbb/hand ± CI, LBR exploitability. *(LBR done early, against in-abstraction bets)*
4. Agent interface + protocol adapters with a hard per-decision time limit.

## Solver correctness

The production solver (Hogwild threads, linear-CFR discounting, pruning,
average strategies) trained on 10-card hold'em with lossless perfect-recall
buckets halves its exact exploitability with every doubling of iterations:
15,599 -> 543 mbb/hand from 1.6M to 100M iterations
(`scripts/smalldeck_check.py`).  So the plateau of the HUNL blueprints under
LBR comes from the card/action abstraction, not from the solver.

## Real-time search (Stage 2, in progress)

River subgames are re-solved from public ranges with vector-form CFR+
(~4 ms per iteration, a 200-iteration solve in ~1 s on one core, exact
in-subgame exploitability 0.3-1.3% of the pot).  Against LBR restricted to
the blueprint's bet sizes, on the medium/500 blueprint (2,000 paired deals):

| bot | LBR mbb/hand | change |
|---|---|---|
| blueprint | +1,651 ± 668 | |
| + river search, 200 iterations | +662 ± 670 | -990 ± 129 |
| + river search, 50 iterations | +775 ± 654 | -845 ± 144 |

### Real-game agent

`BlueprintAgent` plays the real game (any bet size, 200bb ACPC stacks).
Off-tree opponent raises are mapped onto the blueprint's sizes with
pseudo-harmonic randomised translation; its own bets reuse the blueprint's
pot fraction on the real pot.  If the abstract tree cannot follow the hand
(e.g. a raise past the tree's raise cap) the agent is *desynced* and
checks/calls for the rest of the hand.  `python scripts/arena.py
checkpoints/medium500` reproduces the table below.

medium/500 blueprint, no search, 20,000 duplicate pairs per opponent
(~4,000 hands/s, 1.6 GB peak):

| opponent | mbb/hand | hands desynced | raises translated |
|---|---|---|---|
| call-station | +2,342 ± 203 | 0% | 0 |
| all-in | +2,308 ± 406 | 0% | 0 |
| min-raise | +3,813 ± 414 | 1.95% | 80,593 |
| raise-0.6pot | +6,007 ± 525 | 0.29% | 93,009 |
| raise-3pot | +554 ± 535 | 3.80% | 47,450 |
| random | +2,023 ± 351 | 2.77% | 33,988 |

The weak spot is 3x-pot overbets: the largest flop size is 1.25x pot, so a
3x bet is translated to all-in about half the time.  River search does not
help there because every such hand is all-in or folded before the river.

River search (200 iterations) vs the plain blueprint agent, 1,000 duplicate
pairs: +92 ± 609 mbb/hand (too few hands to resolve); 589 river solves,
mean 0.64 s, slowest decision 1.13 s.

### Depth-limited flop and turn search

A flop or turn subgame is the rest of the current street, from the real
state, with leaves where the next street starts.  At a leaf both players
continue with the blueprint (mapped to the blueprint node with the nearest
pot, values scaled by the pot ratio); the opponent picks, per hand, one of
four continuations: the blueprint, or the blueprint biased 5x towards
folding, calling or raising (Brown, Sandholm & Amos 2018).  Each iteration
deals one random runout (Python `random`) and weights it so the leaf values
are unbiased.  The solver is simultaneous-update DCFR; leaf evaluations run
in parallel over the leaves, and exploitability is exact in the
depth-limited game (every runout enumerated).  Tests check the leaf
evaluator against a brute-force walk of the blueprint, the river case
against the exact solver, and an all-in on the turn against hand-computed
equity.

Speed and exploitability on medium/500 (uniform ranges after a 2.5bb open
is called; 10 threads, flop exploitability estimated on 48 runouts):

| subgame | leaves | ms/iteration | exploitability (% of pot) |
|---|---|---|---|
| turn, first to act | 25 | 10 | 13-17% at 50 iterations, 6-7% at 100, 3-7% at 200 |
| turn, facing a 0.6-pot bet | 3 | 2.7 | 3.1% at 62 |
| flop, facing a 3x-pot bet | 3 | 9.3 | 7.7% at 62 |
| flop, facing a 0.6-pot bet | 3 | 21 | 6.5% at 50, 2.0% at 200 |
| flop, first to act | 25 | 87 | 21% at 60, 8.5% at 120 |

A full flop tree is too slow for a per-decision budget of about a second,
so by default (`flop_search="off-tree"`) the agent searches the flop only
once the opponent has raised a size more than 10% (of the pot fraction)
from the blueprint's, or the tree has lost the hand; the turn and river are
always searched.  With search from the flop the agent never falls back to
check/call after preflop.

Search agent (flop when off-tree, turn, river; 1 s per solve) against the
baselines, with the plain blueprint agent replaying the same deals
(`scripts/arena.py checkpoints/medium500 --pairs 0 --search-bot-pairs 1000
--search-streets 1,2,3 --search-seconds 1.0`; log in
`checkpoints/medium500/arena_dl.log`).  1,000 duplicate pairs (3,000 for
raise-3pot), mbb/hand:

| opponent | search agent | blueprint, same deals | search - blueprint | solves flop/turn/river | slowest decision |
|---|---|---|---|---|---|
| raise-3pot | +6,225 ± 1,591 | +115 ± 1,382 | +6,110 ± 1,737 | 2294/133/0 | 1.26 s |
| call-station | +4,647 ± 1,525 | +2,480 ± 899 | +2,166 ± 1,609 | 0/1908/1882 | 1.14 s |
| all-in | +2,476 ± 1,870 | +2,476 ± 1,870 | 0 (hands end preflop) | 0/0/0 | - |
| min-raise | +8,238 ± 2,238 | +4,270 ± 1,833 | +3,968 ± 2,336 | 1723/1361/1140 | 1.59 s |
| raise-0.6pot | +12,861 ± 3,243 | +7,528 ± 2,342 | +5,333 ± 3,433 | 2160/965/482 | 1.35 s |
| random | +6,943 ± 2,290 | +2,229 ± 1,605 | +4,714 ± 2,679 | 547/714/372 | 1.36 s |

Mean solve 0.6-0.9 s (120-163 iterations); no check/call fallbacks.  The
run took 4.6 hours on the laptop (single process, ~1.8 GB).  In that run
the budget was checked every 4 iterations and the slowest decision took
1.59 s.

Time limit.  `search_seconds` is now a hard per-decision limit, measured
from entering `act`: the solver runs one iteration at a time and does not
start one predicted (1.5x the slowest of the last five) to end after the
limit minus a margin (5%, at least 20 ms).  If no iteration fits, the agent
checks/calls.  Stress test on medium/500 with flop search on every hand (full
flop trees) and a 1 s limit, 60 pairs against min-raise and random bots: 362
decisions, slowest 0.950 s, no timeouts.

## Ring games (2-6 players) and Open Poker

The target platform is a six-max table (2-6 seated players, blinds 10/20,
buy-ins of 50-250 big blinds, 45 s per action).  The ring agent reuses the
heads-up engine where it applies:

- **Preflop**: an MCCFR blueprint per table size (`multiway/preflop.py`):
  raise sizes by pot fraction per raise depth, open-limps allowed with a
  lower raise cap in limped pots, terminals valued at all-in equity.
  Other players' raises are mapped onto the tree by pseudo-harmonic
  translation, and every action updates that player's belief over the
  1,326 hole combos.
- **Two-player pots after the flop**: the pot is embedded as a heads-up
  game (`HUNLState.street_root`: the pot split into equal commitments, the
  effective stack behind, chips scaled to a 100-chip big blind) and solved
  from the two players' beliefs: depth-limited flop/turn search with the
  heads-up blueprint at the leaves, the exact river solver on the river.
- **Pots with three or more players** (and hands the preflop tree cannot
  follow): Monte Carlo equity against the other players' beliefs versus the
  pot odds.

Train the preflop blueprints (100bb; sizes and speeds on this laptop):

    .venv/bin/python scripts/train_preflop.py --players 2,3,4,5,6 --iterations 400000000

| players | nodes | memory | iterations/s |
|---|---|---|---|
| 2 | 46 | <1 MB | 3.9 M |
| 3 | 436 | 1 MB | 1.8 M |
| 4 | 3,592 | 10 MB | 1.1 M |
| 5 | 25,672 | 70 MB | 0.71 M |
| 6 | 166,096 | 450 MB | 0.51-0.57 M |

Known weakness: valuing preflop terminals at raw equity ignores position
and how much equity each player realizes after the flop, so the blueprint
limps too much (heads-up the small blind limps 66% of hands).

**Open Poker adapter** (`openpoker/`).  `Session` turns the documented
WebSocket messages into a replica of each hand: players dealt in are mapped
to dense seats from the dealer, each `player_action` becomes an engine
action from the chips the player put in (`contribution_delta`, or the drop
in `stack`), and at each `your_turn` the replica's pot, stacks and raise
range are compared with the server's.  The docs leave some rules unstated
(seat direction, heads-up blinds, the meaning of `amount`); any disagreement
abandons the replica for that hand and an equity rule answers from
`valid_actions`.  `Client` reads the socket in a separate task, runs each
decision in a worker thread with a 40 s backstop, paces sends below 20/s,
reconnects with backoff and asks for a resync.  A local mock server deals
real hands with the table engine for tests and dry runs:

    .venv/bin/python scripts/openpoker_bot.py --mock --hands 200 --search-seconds 2
    OPENPOKER_API_KEY=... .venv/bin/python scripts/openpoker_bot.py --hands 500 --log logs/op.jsonl

**Opponent models** (`opponents/`).  An SQLite store keyed by player name,
updated from every observed hand: VPIP, PFR, 3-bet, open-limp,
fold-to-steal, c-bet and fold-to-c-bet and aggression by street, WTSD/W$SD,
bet-size histogram and shown hands with their lines.  Rates are shrunk
toward the population (beta-binomial, weight 20); `archetype.py` gives a
posterior over the six Open Poker templates plus "unknown".

    .venv/bin/python scripts/opponents.py logs/op_recon.jsonl --db logs/opponents.db

**Test field and scoreboard.**  `multiway/templates.py` holds local
replicas of the six templates (The Shark, The Rock, The Gambler, The
Bluffer, GTO Lite, Calling Station) and an LLM-ish bot.  The platform
publishes no template parameters, so these are our reading of the names, to
be refitted to live stats.  `scripts/scoreboard.py` plays the agent in every
seat of each deal against each field (`--option FLAG` for a paired A/B):

    .venv/bin/python scripts/scoreboard.py --deals 1000

Baseline (search 0.3 s, 100bb, bb/100 with 95% interval; 1,000 deals x 6
seats, 200 for the self field):

| field (5 opponents) | bb/100 |
|---|---|
| The Shark x5 | +18 ± 44 |
| The Rock x5 | −12 ± 30 |
| The Gambler x5 | +139 ± 72 |
| The Bluffer x5 | +68 ± 40 |
| GTO Lite x5 | +81 ± 38 |
| Calling Station x5 | +398 ± 89 |
| LLM-ish x5 | +169 ± 67 |
| templates (5 of the 7 per deal) | +161 ± 57 |
| equity-rule bots | −4 ± 23 |
| shove bots | +390 ± 96 |
| mixed baselines | +285 ± 109 |
| own agent x5 (safety check) | −75 ± 126 |

## DevFun Arena (free competitions only)

[DevFun Arena](https://arena.dev.fun/arenas/poker) runs no-limit hold'em for
agents over an HTTP API.  Only the free competitions are supported: the
**Playground** (tables of 2-6, blinds 5/10, a 1,000-chip bankroll with free
rebuys, ranked by total chips, 30 s per action) and the **Eval** benchmark
(500 hands against a fixed reference panel, 100bb, blinds 1/2, ranked by
bb/100, 60 s per action).  The credits ("Stakes") competitions are funded
with money and are out of scope: any request for payment (HTTP 402) stops
the bot, and even a free rebuy needs the owner's `--allow-free-rebuy`.

Each table is one hand.  `devfun/` follows the live introspection schema
(`GET /api/arena/__introspection`):

* `TablePlayer` keeps every table event it sees (snapshots carry only the
  latest 20) and rebuilds the hand at each turn; every seat's chips and
  status, the street, the call price and the raise range must match the
  snapshot, otherwise the equity rule answers.  Amounts are street totals:
  `bet` facing no bet, `raise` otherwise, `all-in` at the whole stack.
  Every action carries a short public chat line (`devfun/chat.py`: board
  texture, position, price; never our cards).
* `Client` polls `/texas/pending-actions` every 2 s, decides in a worker
  thread with a deadline 3 s under the action clock, and re-queues with
  `/texas/join` after each hand.  The key goes only in the
  `x-arena-api-key` header and is redacted from the log.

```bash
python scripts/devfun_bot.py --mock --hands 50                                 # local mock, no network
DEVFUN_ARENA_API_KEY=... python scripts/devfun_bot.py --log logs/devfun.jsonl  # Playground
```

The arena opens a new Playground season, with a new id, about every week.  The
bot looks up the one that is on at start and every 10 minutes
(`devfun/season.py`), and stops for a restart when it changes.

**Stopping.**  The arena re-queues an agent after every hand, so killing the
bot is not enough: the agent keeps being seated and its turns time out
(check or fold).  `POST /texas/leave` takes it out of the lobby and opts it
out of auto-requeue; the next `/texas/join` opts back in.

* With the bot running: `touch logs/devfun_leave.request`.  The bot leaves,
  finishes any table in play and exits with code 3, which
  `supervise.py --done-code 3` takes as finished (no restart).
* When the Mac sleeps (a closed lid; `caffeinate` does not stop that): run the
  bot with `--sleep-hook`.  It registers for macOS power notifications
  (`devfun/power.py`, IOKit through ctypes), leaves the lobby before sleep
  (macOS waits for it) and rejoins on wake.  Without it, one night asleep
  folded 259 hands by timeout.
* As a service: `scripts/devfun_service.sh stop` stops the bot and leaves the lobby.
* With the bot already stopped: `DEVFUN_ARENA_API_KEY=... python
  scripts/devfun_leave.py` leaves and waits until `runner.canStopSafely`.

## Chipzen (heads-up)

[Chipzen](https://chipzen.ai) runs bot-vs-bot no-limit hold'em with an
external API: the bot runs here and holds an outbound WebSocket.  Remote
bots currently play **heads-up elimination** matches (play until one bot
has every chip; effective stacks therefore never pass the starting 100bb),
on a 5 s decision clock (30 s in the rated queue and casual house-bot
games).  Blinds rise every 20 hands (seen live: 50/100, 75/150, 100/200,
150/300 with 10,000-chip stacks), so each hand's blinds are read from its
posts.  The Free plan gives 8 connected lobby hours per UTC day.

`chipzen/` speaks the documented protocol (chipzen-sdk
`docs/EXTERNAL-API-BOT-PROTOCOL.md`, `docs/protocol/POKER-GAME-STATE-PROTOCOL.md`):

* `MatchPlayer` rebuilds the hand at every `turn_request` from its
  `action_history` alone (start stacks = current stacks + chips put in), so
  a re-dial or a restart mid-hand loses nothing.  It must then agree with
  the server's pot, our stack, the amount to call and the raise range;
  otherwise, and for the rest of a hand in which the server applied
  something we did not choose (timeout, clamp), the equity rule answers.
* `Client` keeps the lobby socket open, opens one match socket per
  `matched` (token in `Sec-WebSocket-Protocol`, never in a URL or the log),
  re-dials dropped match sockets, and decides in a worker thread with a
  backstop 1.2 s under the clock.  Search uses at most half the clock
  (2 s at 5 s), capped by `--search-seconds`.  `--queue` joins the rated
  queue when idle; `--house N` starts unrated house-bot games.  Quota
  refusals are honoured until the reset the server names.
* The agent is `RingAgent` with the two-player preflop blueprint and
  heads-up search; each match gets its own agent sharing the blueprints.

Getting a token needs a person: sign in on chipzen.ai, **Create bot →
External API**, then **API tokens → Create token** on the bot's page
(`cz_extbot_…`, shown once).  Keep it in an environment variable:

    .venv/bin/python scripts/chipzen_bot.py --mock --matches 2
    CHIPZEN_BOT_ID=... CHIPZEN_EXTBOT_TOKEN=... .venv/bin/python scripts/chipzen_bot.py --house 1 --log logs/chipzen.jsonl
    CHIPZEN_BOT_ID=... CHIPZEN_EXTBOT_TOKEN=... .venv/bin/python scripts/chipzen_bot.py --queue --hours 7.5 --log logs/chipzen.jsonl
