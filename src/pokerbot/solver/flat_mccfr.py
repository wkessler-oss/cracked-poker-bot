"""Fast external-sampling MCCFR over a flat betting tree (numba).

Game-agnostic core: ``traverse`` sees only the flattened betting tree (see
``abstraction.betting_tree``) plus, for one sampled deal,

* ``buckets[player, street]``: each player's card bucket per street
* ``sd``: showdown result for seat 0 (+1 win, -1 loss, 0 split)

so the same compiled code solves Leduc (checked against exact exploitability
in the tests) and HUNL.  Update rules are exactly those of the reference
solver in ``cfr/mccfr.py``.  Linear-CFR weighting is applied by the caller
as periodic discounting (Pluribus style), which keeps float32 tables bounded.

Table layout: decision node ``n`` owns ``num_buckets(street) * num_children``
consecutive float32 slots starting at ``offset[n]``; the slot for bucket
``b`` and action ``a`` is ``offset[n] + b * num_children[n] + a``.  Average
strategy sums use their own offsets (``avg_offset[n] == -1`` means not
tracked; Pluribus tracked them preflop only, we default to all streets).

Parallelism: one batch of iterations runs across numba threads that update
the shared tables without locks ("Hogwild"), as in most MCCFR
implementations.  The serial build of the same function is deterministic
and is what the tests use.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from ..abstraction.betting_tree import DECISION, FOLD, BettingTree
from ..abstraction.buckets import lookup_bucket
from ..evaluator import evaluate
from ..abstraction.isomorphism import preflop_class

MAX_ACTIONS = 16
MAX_DEPTH = 64
RIVER_STREET = 3


def table_layout(tree: BettingTree, bucket_counts, avg_streets) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Offsets for regrets and average-strategy sums.  Returns (off, avg_off, n, n_avg)."""
    off = np.full(tree.num_nodes, -1, np.int64)
    avg_off = np.full(tree.num_nodes, -1, np.int64)
    n = n_avg = 0
    for node in tree.decision_nodes():
        size = int(bucket_counts[tree.street[node]]) * int(tree.num_children[node])
        off[node] = n
        n += size
        if tree.street[node] in avg_streets:
            avg_off[node] = n_avg
            n_avg += size
    if tree.num_children.max() > MAX_ACTIONS:
        raise ValueError("too many actions at a node")
    return off, avg_off, n, max(n_avg, 1)


@nb.njit(cache=True, inline="always")
def _regret_match(regret, base, k, out, o):
    total = 0.0
    for a in range(k):
        r = regret[base + a]
        v = r if r > 0.0 else 0.0
        out[o + a] = v
        total += v
    if total > 0.0:
        for a in range(k):
            out[o + a] /= total
    else:
        for a in range(k):
            out[o + a] = 1.0 / k


# Not cached: numba segfaults when loading recursive functions from its
# on-disk cache (reproduced with numba 0.68).  Compiling costs ~2 s per process.
@nb.njit
def traverse(n, p, depth, buckets, sd,
             kind, street, player, committed, child_start, num_children, child,
             off, avg_off, regret, ssum, scratch, prune, prune_threshold, regret_floor):
    """One external-sampling traversal for traverser ``p``; returns its value."""
    kd = kind[n]
    if kd == FOLD:
        if player[n] == p:
            return -float(committed[n, p])
        return float(committed[n, 1 - p])
    if kd != DECISION:  # showdown (commitments are equal)
        r = sd if p == 0 else -sd
        return float(r * committed[n, p])

    q = player[n]
    k = num_children[n]
    b = buckets[q, street[n]]
    base = off[n] + b * k
    o = depth * 2 * MAX_ACTIONS  # this frame's scratch: sigma then values
    _regret_match(regret, base, k, scratch, o)
    cs = child_start[n]

    if q == p:
        v = 0.0
        can_prune = prune and street[n] != RIVER_STREET
        for a in range(k):
            c = child[cs + a]
            if can_prune and regret[base + a] < prune_threshold and kind[c] == DECISION:
                scratch[o + MAX_ACTIONS + a] = np.nan  # skipped
                continue
            va = traverse(c, p, depth + 1, buckets, sd, kind, street, player, committed,
                          child_start, num_children, child, off, avg_off, regret, ssum,
                          scratch, prune, prune_threshold, regret_floor)
            scratch[o + MAX_ACTIONS + a] = va
            v += scratch[o + a] * va
        for a in range(k):
            va = scratch[o + MAX_ACTIONS + a]
            if va == va:  # not NaN
                r = regret[base + a] + (va - v)
                regret[base + a] = r if r > regret_floor else regret_floor
        return v

    if avg_off[n] >= 0:
        sb = avg_off[n] + b * k
        for a in range(k):
            ssum[sb + a] += scratch[o + a]
    x = np.random.random()
    acc = 0.0
    pick = k - 1
    for a in range(k):
        acc += scratch[o + a]
        if x < acc:
            pick = a
            break
    return traverse(child[cs + pick], p, depth + 1, buckets, sd, kind, street, player, committed,
                    child_start, num_children, child, off, avg_off, regret, ssum,
                    scratch, prune, prune_threshold, regret_floor)


# ---------------------------------------------------------------------------
# HUNL: sample a deal, bucket it, traverse for both players
# ---------------------------------------------------------------------------

def _hunl_batch(n_iters, tree_arrays, off, avg_off, regret, ssum, card_args,
                prune_prob, prune_threshold, regret_floor, n_chunks):
    """Run ``n_iters`` iterations.  Work is split into one chunk per thread so
    that each thread allocates its buffers once (allocation inside parallel
    loops serialises on the allocator and kills scaling)."""
    kind, street, player, committed, child_start, num_children, child = tree_arrays
    per = (n_iters + n_chunks - 1) // n_chunks
    root_value = 0.0
    for ch in nb.prange(n_chunks):
        lo = ch * per
        hi = min(n_iters, lo + per)
        deck = np.arange(52)
        board = np.empty(5, np.int64)
        buckets = np.empty((2, 4), np.int64)
        seven = np.empty(7, np.int64)
        scratch = np.empty(MAX_DEPTH * 2 * MAX_ACTIONS)
        local = 0.0
        for _ in range(lo, hi):
            for i in range(9):  # partial Fisher-Yates: deck[:9] is the deal
                j = i + np.random.randint(52 - i)
                t = deck[i]
                deck[i] = deck[j]
                deck[j] = t
            for i in range(5):
                board[i] = deck[4 + i]
                seven[2 + i] = deck[4 + i]
            s0 = 0
            s1 = 0
            for q in range(2):
                a, b = deck[2 * q], deck[2 * q + 1]
                buckets[q, 0] = preflop_class(a, b)
                for s in range(1, 4):
                    buckets[q, s] = lookup_bucket(s, a, b, board, *card_args)
                seven[0] = a
                seven[1] = b
                if q == 0:
                    s0 = evaluate(seven)
                else:
                    s1 = evaluate(seven)
            sd = 1 if s0 > s1 else (-1 if s0 < s1 else 0)
            prune = np.random.random() < prune_prob
            for p in range(2):
                local += traverse(0, p, 0, buckets, sd, kind, street, player, committed,
                                  child_start, num_children, child, off, avg_off, regret, ssum,
                                  scratch, prune, prune_threshold, regret_floor)
        root_value += local
    return root_value


hunl_batch_serial = nb.njit(_hunl_batch)
hunl_batch_parallel = nb.njit(parallel=True)(_hunl_batch)


# ---------------------------------------------------------------------------
# Leduc (correctness check against exact exploitability)
# ---------------------------------------------------------------------------

def _leduc_batch(n_iters, tree_arrays, off, avg_off, regret, ssum):
    kind, street, player, committed, child_start, num_children, child = tree_arrays
    for _ in nb.prange(n_iters):
        deck = np.array([0, 0, 1, 1, 2, 2])
        for i in range(3):
            j = i + np.random.randint(6 - i)
            t = deck[i]
            deck[i] = deck[j]
            deck[j] = t
        board = deck[2]
        buckets = np.empty((2, 2), np.int64)
        st = np.empty(2, np.int64)
        for q in range(2):
            buckets[q, 0] = deck[q]
            buckets[q, 1] = deck[q] * 3 + board
            st[q] = 10 + deck[q] if deck[q] == board else deck[q]
        sd = 1 if st[0] > st[1] else (-1 if st[0] < st[1] else 0)
        scratch = np.empty(MAX_DEPTH * 2 * MAX_ACTIONS)
        for p in range(2):
            traverse(0, p, 0, buckets, sd, kind, street, player, committed, child_start,
                     num_children, child, off, avg_off, regret, ssum, scratch,
                     False, 0.0, -1e30)


leduc_batch_serial = nb.njit(_leduc_batch)


@nb.njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


def tree_arrays(tree: BettingTree):
    return (tree.kind, tree.street, tree.player, tree.committed,
            tree.child_start, tree.num_children, tree.child)


def regret_matching_np(regrets: np.ndarray) -> np.ndarray:
    """Vectorised regret matching over the last axis."""
    pos = np.maximum(regrets, 0.0)
    total = pos.sum(axis=-1, keepdims=True)
    k = regrets.shape[-1]
    return np.where(total > 0, pos / np.where(total > 0, total, 1.0), 1.0 / k)
