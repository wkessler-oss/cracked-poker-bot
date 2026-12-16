"""Reference external-sampling MCCFR (pure Python, dict tables).

This is the *specification* of the algorithm: small, readable, and checked
against exact exploitability on Kuhn and Leduc.  The production HUNL solver
is a numba port of the same update rules over flat arrays and is tested
against this one.

Update rules per iteration ``t`` (1-based), for each traverser ``p``:

* at ``p``'s nodes: expand every action, regret[a] += w_t * (v[a] - v)
* at opponent nodes: sample one action from the current strategy and add
  w_t * sigma to the average-strategy sum ("simple" averaging, unbiased under
  external sampling)
* at chance nodes: sample one outcome

``weighting="linear"`` uses w_t = t (Linear CFR); ``"uniform"`` uses 1.
"""
from __future__ import annotations

import random
from collections import defaultdict


def regret_matching(regrets: list[float]) -> list[float]:
    pos = [r if r > 0 else 0.0 for r in regrets]
    total = sum(pos)
    if total > 0:
        return [x / total for x in pos]
    return [1.0 / len(regrets)] * len(regrets)


class ExternalSamplingMCCFR:
    def __init__(self, game, seed: int = 0, weighting: str = "linear"):
        if weighting not in ("linear", "uniform"):
            raise ValueError(weighting)
        self.game = game
        self.rng = random.Random(seed)
        self.weighting = weighting
        self.regret: dict = {}
        self.strategy_sum: dict = {}
        self.iterations = 0

    # ------------------------------------------------------------ tables
    def _tables(self, key, n):
        r = self.regret.get(key)
        if r is None:
            r = self.regret[key] = [0.0] * n
            self.strategy_sum[key] = [0.0] * n
        return r, self.strategy_sum[key]

    def _sample(self, items, probs):
        x = self.rng.random()
        acc = 0.0
        for it, pr in zip(items, probs):
            acc += pr
            if x < acc:
                return it
        return items[-1]

    # ------------------------------------------------------------ solve
    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iterations += 1
            w = float(self.iterations) if self.weighting == "linear" else 1.0
            for p in (0, 1):
                self._traverse(self.game.root(), p, w)

    def _traverse(self, s, p: int, w: float) -> float:
        g = self.game
        if g.is_terminal(s):
            return g.utility(s, p)
        if g.is_chance(s):
            outs = g.chance_outcomes(s)
            o = self._sample([x for x, _ in outs], [q for _, q in outs])
            return self._traverse(g.next(s, o), p, w)

        acts = g.actions(s)
        regrets, ssum = self._tables(g.infoset(s), len(acts))
        sigma = regret_matching(regrets)
        if g.player(s) == p:
            vals = [self._traverse(g.next(s, a), p, w) for a in acts]
            v = sum(si * vi for si, vi in zip(sigma, vals))
            for i in range(len(acts)):
                regrets[i] += w * (vals[i] - v)
            return v
        for i in range(len(acts)):
            ssum[i] += w * sigma[i]
        a = self._sample(acts, sigma)
        return self._traverse(g.next(s, a), p, w)

    # ------------------------------------------------------------ results
    def average_strategy(self) -> dict:
        out = {}
        for key, ssum in self.strategy_sum.items():
            total = sum(ssum)
            n = len(ssum)
            out[key] = [x / total for x in ssum] if total > 0 else [1.0 / n] * n
        return out


def uniform_policy(game):
    """Policy function returning uniform play everywhere (baseline)."""
    return lambda s: [1.0 / len(game.actions(s))] * len(game.actions(s))


def table_policy(game, table: dict):
    """Policy function backed by a strategy table; unseen infosets -> uniform."""

    def policy(s):
        probs = table.get(game.infoset(s))
        if probs is None:
            n = len(game.actions(s))
            return [1.0 / n] * n
        return probs

    return policy
