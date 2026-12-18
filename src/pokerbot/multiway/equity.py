"""Monte Carlo equity against weighted opponent ranges (any number of opponents).

Opponent hands are drawn from per-player weights over the 1,326 hole combos
(uniform when None), rejecting draws that collide with known cards or each
other, and the board is completed at random.  All random draws use Python's
``random``; the showdowns are evaluated in one numba call.
"""
from __future__ import annotations

import random

import numba as nb
import numpy as np

from ..abstraction.equity import HOLE_CARDS
from ..evaluator import evaluate

NUM_HOLES = len(HOLE_CARDS)


@nb.njit(cache=True)
def _shares(hands):
    """hands: (samples, players, 7); share of the pot won by player 0 per sample."""
    s, k, _ = hands.shape
    out = np.zeros(s)
    for i in range(s):
        mine = evaluate(hands[i, 0])
        best, ties, lost = mine, 1, False
        for j in range(1, k):
            v = evaluate(hands[i, j])
            if v > mine:
                lost = True
                break
            if v == mine:
                ties += 1
        out[i] = 0.0 if lost else 1.0 / ties
    return out


def equity(hole, board, opp_weights, samples: int, rng: random.Random) -> float:
    """Expected pot share of ``hole`` against len(opp_weights) opponents."""
    known = set(hole) | set(c for c in board if c >= 0)
    board = [c for c in board if c >= 0]
    k = len(opp_weights)
    pools = []
    for w in opp_weights:
        w = np.ones(NUM_HOLES) if w is None else np.asarray(w, np.float64).copy()
        clash = np.isin(HOLE_CARDS, list(known)).any(axis=1)
        w[clash] = 0.0
        if w.sum() <= 0:
            w = (~clash).astype(np.float64)
        pools.append(np.cumsum(w).tolist())
    hands = np.empty((samples, k + 1, 7), np.int64)
    deck = [c for c in range(52) if c not in known]
    filled = 0
    tries = 0
    while filled < samples and tries < samples * 50:
        tries += 1
        used = set()
        opp = []
        ok = True
        for cum in pools:
            h = rng.choices(range(NUM_HOLES), cum_weights=cum)[0]
            a, b = int(HOLE_CARDS[h, 0]), int(HOLE_CARDS[h, 1])
            if a in used or b in used:
                ok = False
                break
            used.update((a, b))
            opp.append((a, b))
        if not ok:
            continue
        rest = rng.sample([c for c in deck if c not in used], 5 - len(board))
        full = board + rest
        hands[filled, 0, :2] = hole
        hands[filled, :, 2:] = full
        for j, (a, b) in enumerate(opp):
            hands[filled, j + 1, 0], hands[filled, j + 1, 1] = a, b
        filled += 1
    if filled == 0:
        return 0.5
    return float(_shares(hands[:filled]).mean())
