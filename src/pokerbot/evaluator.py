"""Hand evaluation.

``evaluate7`` (numba) maps 5-7 cards to an int where larger is stronger and
equal means a split.  Encoding: ``category << 20 | r1 << 16 | ... | r5``, with
categories::

    0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
    5 flush, 6 full house, 7 quads, 8 straight flush

The algorithm works on per-suit 13-bit rank masks, so it needs no lookup
tables (nothing to generate, nothing to load).  ``reference_rank5`` is a slow,
obviously-correct 5-card evaluator used only by the tests.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import numba as nb
import numpy as np

from .cards import rank_of, suit_of

CATEGORY_NAMES = (
    "high card", "pair", "two pair", "trips", "straight",
    "flush", "full house", "quads", "straight flush",
)


@nb.njit(cache=True, inline="always")
def _straight_high(mask: int) -> int:
    """Highest rank of a 5-straight inside a 13-bit rank mask, or -1."""
    for hi in range(12, 3, -1):
        need = 0x1F << (hi - 4)
        if mask & need == need:
            return hi
    if mask & 0x100F == 0x100F:  # A-2-3-4-5 wheel
        return 3
    return -1


@nb.njit(cache=True, inline="always")
def _top_bits(mask: int, n: int) -> int:
    """Pack the ``n`` highest set ranks of ``mask`` into 4-bit fields."""
    out = 0
    taken = 0
    for r in range(12, -1, -1):
        if taken == n:
            break
        if mask >> r & 1:
            out = out << 4 | r
            taken += 1
    return out << (4 * (5 - n))


@nb.njit(cache=True)
def evaluate(cards) -> int:
    """Strength of a 5-7 card hand given as an int array/tuple of cards."""
    suit_mask = np.zeros(4, np.int64)
    counts = np.zeros(13, np.int64)
    for c in cards:
        r = c >> 2
        suit_mask[c & 3] |= 1 << r
        counts[r] += 1

    # Flush / straight flush.  With at most 7 cards a flush cannot coexist with
    # quads or a full house, so it is safe to return early.
    for s in range(4):
        m = suit_mask[s]
        n = 0
        x = m
        while x:
            x &= x - 1
            n += 1
        if n >= 5:
            sh = _straight_high(m)
            if sh >= 0:
                return 8 << 20 | sh << 16
            return 5 << 20 | _top_bits(m, 5)

    quad = -1
    trip1 = -1
    trip2 = -1
    pair1 = -1
    pair2 = -1
    singles = 0
    all_mask = 0
    for r in range(12, -1, -1):
        k = counts[r]
        if k:
            all_mask |= 1 << r
        if k == 4:
            quad = r
        elif k == 3:
            if trip1 < 0:
                trip1 = r
            elif trip2 < 0:
                trip2 = r
        elif k == 2:
            if pair1 < 0:
                pair1 = r
            elif pair2 < 0:
                pair2 = r
        elif k == 1:
            singles |= 1 << r

    if quad >= 0:
        kick = all_mask & ~(1 << quad)
        return 7 << 20 | quad << 16 | (_top_bits(kick, 1) >> 4)
    if trip1 >= 0 and (trip2 >= 0 or pair1 >= 0):
        pr = trip2 if trip2 > pair1 else pair1
        return 6 << 20 | trip1 << 16 | pr << 12
    sh = _straight_high(all_mask)
    if sh >= 0:
        return 4 << 20 | sh << 16
    if trip1 >= 0:
        return 3 << 20 | trip1 << 16 | (_top_bits(singles, 2) >> 4)
    if pair2 >= 0:
        kick = all_mask & ~(1 << pair1) & ~(1 << pair2)
        return 2 << 20 | pair1 << 16 | pair2 << 12 | (_top_bits(kick, 1) >> 8)
    if pair1 >= 0:
        return 1 << 20 | pair1 << 16 | (_top_bits(singles, 3) >> 4)
    return _top_bits(singles, 5)


def category(strength: int) -> str:
    return CATEGORY_NAMES[strength >> 20]


# --------------------------------------------------------------------------
# Batch helpers
# --------------------------------------------------------------------------

@nb.njit(cache=True, parallel=True)
def evaluate_batch(hands: np.ndarray) -> np.ndarray:
    """Evaluate each row of an (N, k) int array of cards, k in 5..7."""
    out = np.empty(hands.shape[0], np.int64)
    for i in nb.prange(hands.shape[0]):
        out[i] = evaluate(hands[i])
    return out


@nb.njit(cache=True, parallel=True)
def count_all_7card_categories() -> np.ndarray:
    """Enumerate all C(52,7) hands and count categories (exhaustive check)."""
    per_first = np.zeros((52, 9), np.int64)
    for a in nb.prange(52):
        hand = np.empty(7, np.int64)
        hand[0] = a
        for b in range(a + 1, 52):
            hand[1] = b
            for c in range(b + 1, 52):
                hand[2] = c
                for d in range(c + 1, 52):
                    hand[3] = d
                    for e in range(d + 1, 52):
                        hand[4] = e
                        for f in range(e + 1, 52):
                            hand[5] = f
                            for g in range(f + 1, 52):
                                hand[6] = g
                                per_first[a, evaluate(hand) >> 20] += 1
    return per_first.sum(axis=0)


# --------------------------------------------------------------------------
# Slow reference (tests only)
# --------------------------------------------------------------------------

def reference_rank5(cards) -> tuple:
    """Comparable tuple for exactly 5 cards; written for clarity, not speed."""
    ranks = sorted((rank_of(c) for c in cards), reverse=True)
    flush = len({suit_of(c) for c in cards}) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_hi = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_hi = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight_hi = 3
    # Group by (count, rank) descending: e.g. full house -> trips rank first.
    groups = sorted(Counter(ranks).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [n for _, n in groups]
    ordered = [r for r, _ in groups]
    if straight_hi is not None and flush:
        return (8, straight_hi)
    if shape == [4, 1]:
        return (7, *ordered)
    if shape == [3, 2]:
        return (6, *ordered)
    if flush:
        return (5, *ranks)
    if straight_hi is not None:
        return (4, straight_hi)
    if shape == [3, 1, 1]:
        return (3, *ordered)
    if shape == [2, 2, 1]:
        return (2, *ordered)
    if shape == [2, 1, 1, 1]:
        return (1, *ordered)
    return (0, *ranks)


def reference_rank(cards) -> tuple:
    """Best 5-card reference tuple out of 5-7 cards."""
    return max(reference_rank5(c) for c in combinations(cards, 5))
