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
| `src/pokerbot/eval/smalldeck.py` | exact exploitability on 10-card lossless hold'em (solver correctness check) |
| `scripts/tree_size.py` | blueprint memory estimate per abstraction |
| `scripts/build_abstraction.py` | build bucket tables (~3 min, ~3.3 GB peak RSS for 200 buckets) |
| `scripts/train_blueprint.py` | train / resume a blueprint with checkpoints |
| `scripts/eval_blueprint.py` | preflop sanity + duplicate matches vs baselines |
| `scripts/lbr.py` | LBR on one checkpoint or a whole directory (~590 pairs/s 'small', ~52 'medium') |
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
2. Depth-limited subgame solving + action translation.
3. Evaluation harness: duplicate matches, mbb/hand ± CI, LBR exploitability. *(LBR done early, against in-abstraction bets)*
4. Agent interface + protocol adapters with a hard per-decision time limit.

## Solver correctness

The production solver (Hogwild threads, linear-CFR discounting, pruning,
average strategies) trained on 10-card hold'em with lossless perfect-recall
buckets halves its exact exploitability with every doubling of iterations:
15,599 -> 543 mbb/hand from 1.6M to 100M iterations
(`scripts/smalldeck_check.py`).  So the plateau of the HUNL blueprints under
LBR comes from the card/action abstraction, not from the solver.
