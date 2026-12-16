# pokerbot

Heads-up no-limit hold'em bot for bot-vs-bot competitions (simulated play
only). Architecture follows Libratus/Pluribus: an MCCFR blueprint on an
abstracted game, plus depth-limited real-time subgame solving.

## Setup

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
    .venv/bin/python -m pytest              # full suite (~15 s)
    .venv/bin/python -m pytest -m 'not slow'

## Layout

| path | what |
|---|---|
| `src/pokerbot/cards.py` | card encoding (`rank*4+suit`, ACPC order) |
| `src/pokerbot/evaluator.py` | numba 7-card evaluator, plus a slow reference used by tests |
| `src/pokerbot/game.py` | HUNL rules engine: ACPC conventions, `raise_to` amounts, 200bb default |
| `src/pokerbot/cfr/` | reference external-sampling MCCFR, Kuhn/Leduc, exact best response |
| `src/pokerbot/abstraction/betting_tree.py` | action abstraction, flat betting tree for the solver |
| `scripts/tree_size.py` | blueprint memory estimate per abstraction |

## Stages

0. **Foundations** — engine, evaluator, verified CFR core, tree sizing. *(done)*
1. Card abstraction (EMD buckets) + numba MCCFR blueprint, checkpointed.
2. Depth-limited subgame solving + action translation.
3. Evaluation harness: duplicate matches, mbb/hand ± CI, LBR exploitability.
4. Agent interface + protocol adapters with a hard per-decision time limit.
