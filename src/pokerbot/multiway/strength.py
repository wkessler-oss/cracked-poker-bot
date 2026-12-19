"""Hand strength on a board, and a generic model of what post-flop actions say.

``board_strength(board)`` gives every hole combo's equity against one random
hand, averaged over every way the board can still run out (so draws count):
exact enumeration, about 30 ms on a flop, cached per board.

``action_likelihood(q, kind, frac, facing)`` is the probability of an
action given a combo's strength percentile ``q`` within the actor's own
range.  It is a deliberately simple prior for players we know nothing about
(bigger bets come from stronger hands, calls from medium ones, checks
rarely from the very strongest), with floors so no holding is ever ruled
out.  Per-opponent models fitted from observed hands are meant to replace
it.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache

import numpy as np

from ..abstraction.equity import HOLE_CARDS, river_equities_for_board
from ..abstraction.isomorphism import preflop_class

_HOLES = np.asarray(HOLE_CARDS, np.int64)
NUM_HOLES = len(_HOLES)


@lru_cache(maxsize=256)
def board_strength(board: tuple[int, ...]) -> np.ndarray:
    """float64[1326]: equity vs a random hand over all runouts; -1 where a combo uses a board card."""
    if not 3 <= len(board) <= 5:
        raise ValueError("board must have 3-5 cards")
    rest = [c for c in range(52) if c not in board]
    total = np.zeros(NUM_HOLES)
    count = np.zeros(NUM_HOLES)
    full = np.empty(5, np.int64)
    full[: len(board)] = board
    for extra in itertools.combinations(rest, 5 - len(board)):
        full[len(board):] = extra
        eq = river_equities_for_board(full, _HOLES)
        ok = eq >= 0
        total[ok] += eq[ok]
        count[ok] += 1
    out = np.full(NUM_HOLES, -1.0)
    has = count > 0
    out[has] = total[has] / count[has]
    used = np.zeros(52, bool)
    used[list(board)] = True
    out[used[_HOLES[:, 0]] | used[_HOLES[:, 1]]] = -1.0
    return out


def range_percentile(strength: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Each combo's strength percentile within a weighted range (0 weakest, 1 strongest)."""
    valid = (strength >= 0) & (weights > 0)
    q = np.zeros(NUM_HOLES)
    if not valid.any():
        return q
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(strength[idx], kind="stable")]
    w = weights[order]
    cum = np.cumsum(w)
    q[order] = (cum - 0.5 * w) / cum[-1]
    return q


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bet_threshold(frac: float, facing: bool) -> float:
    """Percentile above which a bet of ``frac`` pot is mostly value: grows with the size."""
    t = 0.55 + 0.15 * min(frac, 2.0) + (0.04 * min(frac - 2.0, 3.0) if frac > 2.0 else 0.0)
    if facing:
        t += 0.08  # raising over a bet takes more
    return min(t, 0.93)


def action_likelihood(q: np.ndarray, kind: str, frac: float = 0.0, facing: bool = False) -> np.ndarray:
    """P(action | percentile q) for kind in {"bet", "call", "check"}."""
    if kind == "bet":
        floor = 0.08 if frac <= 1.2 else 0.04 if frac <= 3.0 else 0.02  # bluffs, rarer as bets grow
        return floor + (1 - floor) * _sigmoid((q - bet_threshold(frac, facing)) / 0.06)
    if kind == "call":
        t = 0.3 + 0.12 * min(frac, 2.0)  # calling a bigger bet takes more
        return 0.15 + 0.85 * _sigmoid((q - t) / 0.1)
    if kind == "check":
        return 1.0 - 0.6 * _sigmoid((q - 0.85) / 0.05)  # strong hands sometimes check
    raise ValueError(kind)


@lru_cache(maxsize=1)
def preflop_rank() -> list[float]:
    """Rank in [0, 1] of each of the 169 preflop classes by equity vs one
    random hand (1 = the strongest), weighted by combo counts."""
    from .equity import equity

    rng = random.Random(0)
    rep, combos = {}, {}
    for a in range(52):
        for b in range(a + 1, 52):
            c = preflop_class(a, b)
            rep.setdefault(c, (a, b))
            combos[c] = combos.get(c, 0) + 1
    eq = {c: equity(h, (), [None], 3000, rng) for c, h in rep.items()}
    order = sorted(eq, key=eq.get)  # weakest first
    rank, seen, total = [0.0] * 169, 0, sum(combos.values())
    for c in order:
        seen += combos[c]
        rank[c] = seen / total  # share of combos at or below this class
    return rank
