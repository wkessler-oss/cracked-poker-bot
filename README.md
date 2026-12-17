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
| `src/pokerbot/agent/translation.py` | pseudo-harmonic action translation (Ganzfried & Sandholm 2013) |
| `src/pokerbot/agent/blueprint_agent.py` | real-game agent: blueprint + translation, optional river search with a time budget |
| `src/pokerbot/eval/arena.py` | `Agent` interface, masked player views, real-game duplicate matches |
| `src/pokerbot/eval/bots.py` | rule-based baselines (call-station, all-in, min-raise, fixed pot fraction, random sizes) |
| `src/pokerbot/eval/smalldeck.py` | exact exploitability on 10-card lossless hold'em (solver correctness check) |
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
