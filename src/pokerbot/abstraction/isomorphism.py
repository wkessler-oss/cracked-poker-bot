"""Suit isomorphism and compact indexing of boards and hole cards.

Strategically, (hole, board) situations that differ only by a relabelling of
suits are identical.  We exploit this on the *board*: each raw board is
mapped to a canonical representative together with the suit permutation
that produces it.  Applying the same permutation to the hole cards yields a
hole index into a table stored per canonical board:

    table[canonical_board_id, hole_index(permuted hole)]

Tables are (num_canonical_boards, 1326).  Some rows hold duplicate entries
when a board has suit symmetry; that wastes a little memory but keeps lookup
O(1) and trivially correct.

Counts: flop 22,100 raw -> 1,755 canonical; turn 270,725 -> 16,432;
river 2,598,960 -> 134,459.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numba as nb
import numpy as np

NUM_HOLES = 1326  # C(52, 2)
NUM_PREFLOP_CLASSES = 169

SUIT_PERMS = np.array(list(permutations(range(4))), np.int8)  # (24, 4)

# BINOM[n, k] = C(n, k) for n <= 52, k <= 7
BINOM = np.zeros((53, 8), np.int64)
for _n in range(53):
    BINOM[_n, 0] = 1
    for _k in range(1, min(_n, 7) + 1):
        BINOM[_n, _k] = BINOM[_n - 1, _k - 1] + (BINOM[_n - 1, _k] if _k <= _n - 1 else 0)


@nb.njit(cache=True, inline="always")
def hole_index(a: int, b: int) -> int:
    """Index of an unordered card pair in [0, 1326)."""
    if a > b:
        a, b = b, a
    return b * (b - 1) // 2 + a


def hole_from_index(idx: int) -> tuple[int, int]:
    b = int((1 + np.sqrt(1 + 8 * idx)) // 2)
    while b * (b - 1) // 2 > idx:
        b -= 1
    return idx - b * (b - 1) // 2, b


@nb.njit(cache=True, inline="always")
def preflop_class(a: int, b: int) -> int:
    """Lossless preflop class in [0, 169): pairs, then suited, then offsuit."""
    ra, rb = a >> 2, b >> 2
    if ra == rb:
        return ra
    hi, lo = (ra, rb) if ra > rb else (rb, ra)
    tri = hi * (hi - 1) // 2 + lo  # 0..77
    if (a & 3) == (b & 3):
        return 13 + tri
    return 91 + tri


@nb.njit(cache=True)
def colex_rank(cards, binom) -> int:
    """Colexicographic rank of a set of distinct cards (any order).

    Each card's position in sorted order is the number of smaller cards, so
    no sort (and no allocation) is needed for these tiny sets.
    """
    k = len(cards)
    r = 0
    for i in range(k):
        pos = 0
        for j in range(k):
            if cards[j] < cards[i]:
                pos += 1
        r += binom[cards[i], pos + 1]
    return r


@nb.njit(cache=True)
def _build_canonical(k, binom, perms):
    n_raw = binom[52, k]
    canon_raw = np.empty(n_raw, np.int64)
    perm_of = np.empty(n_raw, np.int8)
    board = np.empty(k, np.int64)
    permuted = np.empty(k, np.int64)
    # enumerate all k-subsets in colex order; position == colex rank
    idx = np.arange(k)
    for r in range(n_raw):
        for i in range(k):
            board[i] = idx[i]
        best = np.int64(1) << 62
        best_p = 0
        for p in range(perms.shape[0]):
            for i in range(k):
                c = board[i]
                permuted[i] = (c & ~3) | perms[p, c & 3]
            pr = colex_rank(permuted, binom)
            if pr < best:
                best = pr
                best_p = p
        canon_raw[r] = best
        perm_of[r] = best_p
        # next subset in colex order
        j = 0
        while j < k - 1 and idx[j] + 1 == idx[j + 1]:
            idx[j] = j
            j += 1
        idx[j] += 1
    return canon_raw, perm_of


@nb.njit(cache=True)
def _unrank_colex(r, k, binom, out):
    for i in range(k - 1, -1, -1):
        c = i
        while binom[c + 1, i + 1] <= r:
            c += 1
        out[i] = c
        r -= binom[c, i + 1]


@dataclass
class BoardIndex:
    """Canonicalisation tables for one street (k board cards)."""

    k: int
    canon_id: np.ndarray  # (C(52,k),) raw colex rank -> canonical id
    perm_of: np.ndarray  # (C(52,k),) raw colex rank -> suit permutation id
    boards: np.ndarray  # (n_canon, k) representative cards, sorted
    weight: np.ndarray  # (n_canon,) number of raw boards in the class

    @property
    def num_canonical(self) -> int:
        return len(self.boards)

    @staticmethod
    def build(k: int) -> "BoardIndex":
        canon_raw, perm_of = _build_canonical(k, BINOM, SUIT_PERMS)
        uniq, canon_id, weight = np.unique(canon_raw, return_inverse=True, return_counts=True)
        boards = np.empty((len(uniq), k), np.int64)
        for i, r in enumerate(uniq):
            _unrank_colex(int(r), k, BINOM, boards[i])
        return BoardIndex(k, canon_id.astype(np.int32), perm_of, boards, weight.astype(np.int64))


@nb.njit(cache=True)
def canonical_lookup(hole_a, hole_b, board, canon_id, perm_of, binom, perms):
    """(canonical board id, hole index after the board's suit permutation)."""
    r = colex_rank(board, binom)
    p = perm_of[r]
    a = (hole_a & ~3) | perms[p, hole_a & 3]
    b = (hole_b & ~3) | perms[p, hole_b & 3]
    return canon_id[r], hole_index(a, b)
