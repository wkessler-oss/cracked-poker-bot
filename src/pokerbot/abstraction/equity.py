"""Hand-strength features used for bucketing.

* River: exact equity against a uniformly random opponent hand (with card
  removal), stored as uint16 per (canonical river board, hole).
* Turn:  the 46 river equities a hand can reach, sorted.  A sorted sample is
  the quantile function of the equity distribution, so the L1 distance between
  two such vectors (divided by their length) is exactly the 1-D earth mover's
  distance between the distributions.
* Flop:  50 evenly spaced quantiles of the 1,081 turn+river runout equities
  (distribution-aware, as in Johanson et al. 2013).

Features are quantised to uint8 (0..255 = equity 0..1) to keep memory low:
the turn feature table is ~1 GB at uint8.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from ..evaluator import evaluate
from .isomorphism import BINOM, NUM_HOLES, SUIT_PERMS, BoardIndex, canonical_lookup, hole_index

EQ_SCALE = 65535  # river equity uint16 scale
TURN_SAMPLES = 46
FLOP_QUANTILES = 50


@nb.njit(cache=True)
def _hole_cards_table():
    t = np.empty((NUM_HOLES, 2), np.int64)
    for b in range(52):
        for a in range(b):
            t[hole_index(a, b), 0] = a
            t[hole_index(a, b), 1] = b
    return t


HOLE_CARDS = _hole_cards_table()


@nb.njit(cache=True)
def river_equities_for_board(board, hole_cards):
    """Equity vs a uniform random opponent for every hole on a 5-card board.

    Returns float64[1326]; holes overlapping the board get -1.
    Sort-and-sweep with per-card counters handles card removal in O(n log n).
    """
    used = np.zeros(52, np.bool_)
    for c in board:
        used[c] = True
    strength = np.full(NUM_HOLES, -1, np.int64)
    seven = np.empty(7, np.int64)
    seven[2:] = board
    for h in range(NUM_HOLES):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        if used[a] or used[b]:
            continue
        seven[0] = a
        seven[1] = b
        strength[h] = evaluate(seven)
    order = np.argsort(strength)
    eq = np.full(NUM_HOLES, -1.0)
    below_total = 0
    below_card = np.zeros(52, np.int64)
    group_card = np.zeros(52, np.int64)
    n_opp = 990.0  # C(45, 2) opponent hands disjoint from board + hole
    i = 0
    while i < NUM_HOLES:
        if strength[order[i]] < 0:
            i += 1
            continue
        j = i
        while j < NUM_HOLES and strength[order[j]] == strength[order[i]]:
            j += 1
        group_total = j - i
        for m in range(i, j):
            h = order[m]
            group_card[hole_cards[h, 0]] += 1
            group_card[hole_cards[h, 1]] += 1
        for m in range(i, j):
            h = order[m]
            a, b = hole_cards[h, 0], hole_cards[h, 1]
            wins = below_total - below_card[a] - below_card[b]
            ties = group_total - group_card[a] - group_card[b] + 1
            eq[h] = (wins + 0.5 * ties) / n_opp
        for m in range(i, j):
            h = order[m]
            a, b = hole_cards[h, 0], hole_cards[h, 1]
            group_card[a] -= 1
            group_card[b] -= 1
            below_card[a] += 1
            below_card[b] += 1
        below_total += group_total
        i = j
    return eq


@nb.njit(cache=True, parallel=True)
def river_equity_table(boards, hole_cards):
    """uint16 equity (scaled by 65535) for every (canonical river board, hole)."""
    out = np.zeros((boards.shape[0], NUM_HOLES), np.uint16)
    for d in nb.prange(boards.shape[0]):
        eq = river_equities_for_board(boards[d], hole_cards)
        for h in range(NUM_HOLES):
            if eq[h] >= 0:
                out[d, h] = np.uint16(round(eq[h] * EQ_SCALE))
    return out


@nb.njit(cache=True, parallel=True)
def turn_features(turn_boards, hole_cards, river_eq, r_canon, r_perm, binom, perms):
    """Sorted 46 reachable river equities per (canonical turn board, hole), uint8."""
    n = turn_boards.shape[0]
    out = np.zeros((n, NUM_HOLES, TURN_SAMPLES), np.uint8)
    for t in nb.prange(n):
        used = np.zeros(52, np.bool_)
        for c in turn_boards[t]:
            used[c] = True
        buf = np.empty((NUM_HOLES, TURN_SAMPLES), np.float64)
        cnt = np.zeros(NUM_HOLES, np.int64)
        river = np.empty(5, np.int64)
        river[:4] = turn_boards[t]
        for r in range(52):
            if used[r]:
                continue
            river[4] = r
            for h in range(NUM_HOLES):
                a, b = hole_cards[h, 0], hole_cards[h, 1]
                if used[a] or used[b] or a == r or b == r:
                    continue
                d, hi = canonical_lookup(a, b, river, r_canon, r_perm, binom, perms)
                buf[h, cnt[h]] = river_eq[d, hi]
                cnt[h] += 1
        for h in range(NUM_HOLES):
            if cnt[h] == TURN_SAMPLES:
                s = np.sort(buf[h])
                for i in range(TURN_SAMPLES):
                    out[t, h, i] = np.uint8(round(s[i] * 255.0 / EQ_SCALE))
    return out


@nb.njit(cache=True, parallel=True)
def flop_features(flop_boards, hole_cards, river_eq, r_canon, r_perm, binom, perms):
    """50 quantiles of runout equity per (canonical flop, hole), uint8."""
    n = flop_boards.shape[0]
    n_runouts = 1081  # C(47, 2)
    out = np.zeros((n, NUM_HOLES, FLOP_QUANTILES), np.uint8)
    for f in nb.prange(n):
        used = np.zeros(52, np.bool_)
        for c in flop_boards[f]:
            used[c] = True
        buf = np.empty((NUM_HOLES, n_runouts), np.float64)
        cnt = np.zeros(NUM_HOLES, np.int64)
        river = np.empty(5, np.int64)
        river[:3] = flop_boards[f]
        for tc in range(52):
            if used[tc]:
                continue
            for rc in range(tc + 1, 52):
                if used[rc]:
                    continue
                river[3] = tc
                river[4] = rc
                for h in range(NUM_HOLES):
                    a, b = hole_cards[h, 0], hole_cards[h, 1]
                    if used[a] or used[b] or a == tc or b == tc or a == rc or b == rc:
                        continue
                    d, hi = canonical_lookup(a, b, river, r_canon, r_perm, binom, perms)
                    buf[h, cnt[h]] = river_eq[d, hi]
                    cnt[h] += 1
        for h in range(NUM_HOLES):
            if cnt[h] == n_runouts:
                s = np.sort(buf[h])
                for i in range(FLOP_QUANTILES):
                    q = s[int((i + 0.5) * n_runouts / FLOP_QUANTILES)]
                    out[f, h, i] = np.uint8(round(q * 255.0 / EQ_SCALE))
    return out


def valid_mask(boards: np.ndarray) -> np.ndarray:
    """(n_boards, 1326) bool: hole does not overlap the board."""
    used = np.zeros((len(boards), 52), bool)
    np.put_along_axis(used, boards, True, axis=1)
    return ~(used[:, HOLE_CARDS[:, 0]] | used[:, HOLE_CARDS[:, 1]])


def compute_all(river_idx: BoardIndex, turn_idx: BoardIndex, flop_idx: BoardIndex, log=print):
    """Compute river equities and turn/flop features (the expensive part)."""
    import time

    t = time.time()
    river_eq = river_equity_table(river_idx.boards, HOLE_CARDS)
    log(f"river equity table {river_eq.shape} {river_eq.nbytes / 1e6:.0f} MB in {time.time() - t:.1f}s")
    args = (HOLE_CARDS, river_eq, river_idx.canon_id, river_idx.perm_of, BINOM, SUIT_PERMS)
    t = time.time()
    turn_f = turn_features(turn_idx.boards, *args)
    log(f"turn features {turn_f.shape} {turn_f.nbytes / 1e6:.0f} MB in {time.time() - t:.1f}s")
    t = time.time()
    flop_f = flop_features(flop_idx.boards, *args)
    log(f"flop features {flop_f.shape} {flop_f.nbytes / 1e6:.0f} MB in {time.time() - t:.1f}s")
    return river_eq, turn_f, flop_f
