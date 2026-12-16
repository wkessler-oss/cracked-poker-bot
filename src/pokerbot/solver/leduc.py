"""Leduc hold'em in the flat-tree format, to validate the fast solver.

Leduc's betting is card-independent, so it flattens exactly like the HUNL
abstraction: street 0 buckets = private card (3), street 1 buckets =
private * 3 + board (9).  Both are lossless, so the solver's average strategy
is a full Leduc strategy whose exploitability we can compute exactly.
"""
from __future__ import annotations

import numpy as np

from ..abstraction.betting_tree import DECISION, FOLD, SHOWDOWN, BettingTree
from ..cfr.games import Leduc
from .flat_mccfr import leduc_batch_serial, regret_matching_np, seed_numba, table_layout, tree_arrays

LEDUC_BUCKETS = (3, 9)


def build_leduc_tree():
    """Returns (tree, node_of) where node_of maps a betting-rounds tuple to a node id."""
    g = Leduc()
    kind, street, player, committed, edges = [], [], [], [], []
    node_of = {}

    def add(rounds):
        h = rounds[-1]
        if len(rounds) == 1 and g._round_done(h):  # chance: board dealt, round 2 starts
            rounds = rounds + ("",)
            h = ""
        nid = len(kind)
        node_of[rounds] = nid
        committed.append(tuple(g._contributions(rounds)))
        street.append(len(rounds) - 1)
        edges.append([])
        s = ((0, 1), 0 if len(rounds) == 2 else None, rounds)  # dummy cards
        if h.endswith("f"):
            kind.append(FOLD); player.append((len(h) - 1) % 2)
            return nid
        if len(rounds) == 2 and g._round_done(h):
            kind.append(SHOWDOWN); player.append(-1)
            return nid
        kind.append(DECISION); player.append(g.player(s))
        for a in g.actions(s):
            edges[nid].append(add(rounds[:-1] + (h + a,)))
        return nid

    add(("",))
    num_children = np.array([len(e) for e in edges], np.int32)
    child_start = np.zeros(len(kind), np.int64)
    np.cumsum(num_children[:-1], out=child_start[1:])
    tree = BettingTree(
        abstraction=None, config=None,
        kind=np.array(kind, np.int8), street=np.array(street, np.int8),
        player=np.array(player, np.int8), committed=np.array(committed, np.int32),
        child_start=child_start, num_children=num_children,
        child=np.array([c for e in edges for c in e], np.int64),
        edge_amount=np.zeros(int(num_children.sum()), np.int32),
    )
    return tree, node_of


def solve_leduc(iterations: int, seed: int = 0, batch: int = 1000):
    """Run the fast solver on Leduc with linear-CFR discounting each batch.

    Returns a policy function usable by ``cfr.exploitability``.
    """
    tree, node_of = build_leduc_tree()
    off, avg_off, n, n_avg = table_layout(tree, LEDUC_BUCKETS, avg_streets=(0, 1))
    regret = np.zeros(n, np.float32)
    ssum = np.zeros(n_avg, np.float32)
    seed_numba(seed)
    arrays = tree_arrays(tree)
    done = 0
    while done < iterations:
        step = min(batch, iterations - done)
        leduc_batch_serial(step, arrays, off, avg_off, regret, ssum)
        done += step
        t = done // batch
        regret *= t / (t + 1)  # linear CFR as periodic discounting
        ssum *= t / (t + 1)
    return _policy(tree, node_of, avg_off, ssum)


def _policy(tree, node_of, avg_off, ssum):
    g = Leduc()

    def policy(s):
        priv, board, rounds = s
        node = node_of[rounds]
        q = tree.player[node]
        bucket = priv[q] if len(rounds) == 1 else priv[q] * 3 + board
        k = tree.num_children[node]
        base = avg_off[node] + bucket * k
        w = ssum[base : base + k].astype(np.float64)
        total = w.sum()
        assert k == len(g.actions(s))
        return list(w / total) if total > 0 else [1.0 / k] * k

    return policy
