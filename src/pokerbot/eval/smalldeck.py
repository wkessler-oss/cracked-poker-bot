"""Exact exploitability of a blueprint on a small-deck hold'em test game.

A small-deck game (``TrainConfig.deck``, e.g. 10 cards) is trained by the
production solver with lossless, perfect-recall buckets, so CFR's average
strategy must converge to an equilibrium and its exploitability to zero.
This module computes that exploitability exactly by enumerating every deal
(151,200 for 10 cards).

Best response, vectorised over deals: walk the betting tree once per best
responder p, carrying R[d] = opponent's reach probability for deal d (chance
is uniform over deals, so it is a constant factor).  At p's nodes the
information set is (node, p's bucket); because buckets are perfect recall,
choosing per infoset the action that maximises sum_d R[d] * V_child[d] (with
deeper choices already made) is the exact best response.

``as_efg_game`` wraps the same game in the generic interface of
``cfr.exploitability`` so the two independent implementations can be
compared on a subset of deals.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..abstraction.betting_tree import DECISION, FOLD
from ..abstraction.isomorphism import BINOM
from ..evaluator import evaluate
from ..solver.flat_mccfr import lossless_buckets, regret_matching_np


def enumerate_deals(D: int) -> np.ndarray:
    """Every deal as (hole0 x2, hole1 x2, flop x3 sorted, turn, river) deck indices."""
    rows = []
    for h0 in combinations(range(D), 2):
        r0 = [c for c in range(D) if c not in h0]
        for h1 in combinations(r0, 2):
            r1 = [c for c in r0 if c not in h1]
            for flop in combinations(r1, 3):
                r2 = [c for c in r1 if c not in flop]
                for t in r2:
                    for r in r2:
                        if r != t:
                            rows.append((*h0, *h1, *flop, t, r))
    return np.array(rows, np.int64)


class SmallDeckGame:
    """All deals of a small-deck game with buckets and showdown results."""

    def __init__(self, bp, deals: np.ndarray | None = None):
        if not bp.lossless:
            raise ValueError("exact exploitability needs a small-deck (lossless) blueprint")
        self.bp = bp
        D = len(bp.deck_cards)
        self.deals = enumerate_deals(D) if deals is None else deals
        n = len(self.deals)
        self.buckets = np.empty((n, 2, 4), np.int64)
        self.sd = np.empty(n, np.int64)  # showdown result for seat 0
        cards = bp.deck_cards
        seven = np.empty(7, np.int64)
        for i, d in enumerate(self.deals):
            lossless_buckets(d, D, BINOM, self.buckets[i])
            seven[2:] = cards[d[4:9]]
            seven[:2] = cards[d[0:2]]
            s0 = evaluate(seven)
            seven[:2] = cards[d[2:4]]
            s1 = evaluate(seven)
            self.sd[i] = (s0 > s1) - (s0 < s1)
        # dense infoset ids per (player, street) for grouping
        self.ids = [[np.unique(self.buckets[:, p, s], return_inverse=True) for s in range(4)]
                    for p in range(2)]

    # ---------------------------------------------------------------- strategy
    def strategy(self, node: int, player: int, average: bool = True) -> np.ndarray:
        """(n_deals, k) action probabilities, same rule as ``Blueprint.strategy``."""
        bp, tree = self.bp, self.bp.tree
        k = int(tree.num_children[node])
        b = self.buckets[:, player, tree.street[node]]
        cols = np.arange(k)
        cur = regret_matching_np(bp.regret[bp.off[node] + b[:, None] * k + cols].astype(np.float64))
        if not average or bp.avg_off[node] < 0:
            return cur
        w = bp.ssum[bp.avg_off[node] + b[:, None] * k + cols].astype(np.float64)
        tot = w.sum(axis=1, keepdims=True)
        return np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), cur)

    # ---------------------------------------------------------------- BR
    def best_response_value(self, p: int, average: bool = True) -> float:
        tree = self.bp.tree
        n = len(self.deals)

        def value(node: int, R: np.ndarray) -> np.ndarray:
            kd = tree.kind[node]
            if kd == FOLD:
                c = tree.committed[node]
                v = -c[p] if tree.player[node] == p else c[1 - p]
                return np.full(n, float(v))
            if kd != DECISION:
                sign = 1 if p == 0 else -1
                return (sign * self.sd * tree.committed[node, p]).astype(np.float64)
            q = int(tree.player[node])
            cs, k = tree.child_start[node], int(tree.num_children[node])
            kids = tree.child[cs : cs + k]
            if q != p:
                S = self.strategy(node, q, average)
                V = np.zeros(n)
                for a in range(k):
                    V += S[:, a] * value(int(kids[a]), R * S[:, a])
                return V
            Vc = np.stack([value(int(c), R) for c in kids])  # (k, n)
            _, inv = self.ids[p][tree.street[node]]
            n_ids = inv.max() + 1
            scores = np.stack([np.bincount(inv, weights=R * Vc[a], minlength=n_ids) for a in range(k)])
            best = scores.argmax(axis=0)
            return Vc[best[inv], np.arange(n)]

        return float(value(0, np.ones(n)).mean())

    def exploitability(self, average: bool = True) -> dict:
        br0 = self.best_response_value(0, average)
        br1 = self.best_response_value(1, average)
        expl = 0.5 * (br0 + br1)
        bb = self.bp.tree.config.big_blind
        return {"br0": br0, "br1": br1, "chips": expl, "mbb": 1000.0 * expl / bb}

    # ---------------------------------------------------------------- cross-check
    def as_efg_game(self, average: bool = True):
        """The same game in ``cfr.games`` form, plus a matching policy function."""
        g = self
        tree = self.bp.tree
        strat_cache: dict = {}

        class Game:
            def root(self):
                return (None, 0)

            def is_chance(self, s):
                return s[0] is None

            def chance_outcomes(self, s):
                n = len(g.deals)
                return [(i, 1.0 / n) for i in range(n)]

            def is_terminal(self, s):
                return s[0] is not None and tree.kind[s[1]] != DECISION

            def player(self, s):
                return int(tree.player[s[1]])

            def actions(self, s):
                return list(range(int(tree.num_children[s[1]])))

            def next(self, s, a):
                if s[0] is None:
                    return (a, 0)
                return (s[0], int(tree.child[tree.child_start[s[1]] + a]))

            def utility(self, s, p):
                d, node = s
                c = tree.committed[node]
                if tree.kind[node] == FOLD:
                    return -c[p] if tree.player[node] == p else c[1 - p]
                sign = 1 if p == 0 else -1
                return sign * int(g.sd[d]) * int(c[p])

            def infoset(self, s):
                d, node = s
                q = int(tree.player[node])
                return (node, int(g.buckets[d, q, tree.street[node]]))

        def policy(s):
            d, node = s
            q = int(tree.player[node])
            if (node, q) not in strat_cache:
                strat_cache[(node, q)] = g.strategy(node, q, average)
            return list(strat_cache[(node, q)][d])

        return Game(), policy
