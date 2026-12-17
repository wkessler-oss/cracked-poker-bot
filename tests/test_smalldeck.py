"""The production solver on a lossless small-deck game, against exact exploitability."""
import numpy as np
import pytest

from pokerbot.abstraction.isomorphism import BINOM
from pokerbot.cfr.exploitability import exploitability as generic_exploitability
from pokerbot.eval.smalldeck import SmallDeckGame, enumerate_deals
from pokerbot.solver.blueprint import Blueprint, TrainConfig
from pokerbot.solver.flat_mccfr import lossless_buckets, lossless_counts

DECK = "TsJsQsKsAsThJhQhKhAh"


def test_lossless_buckets_are_perfect_recall_and_dense():
    D = 10
    counts = lossless_counts(D)
    assert counts == (45, 2520, 12600, 50400)
    out = np.empty((2, 4), np.int64)
    seen = [dict() for _ in range(4)]
    for d in enumerate_deals(D)[::7]:
        lossless_buckets(d, D, BINOM, out)
        for q in range(2):
            view = (frozenset(d[2 * q : 2 * q + 2]), frozenset(d[4:7]), d[7], d[8])
            for s in range(4):
                code = int(out[q, s])
                assert 0 <= code < counts[s]
                assert seen[s].setdefault(code, view[: s + 1]) == view[: s + 1]  # code -> one view
    for s in range(4):  # and one view -> one code
        assert len(set(seen[s].values())) == len(seen[s])


def _bp(**kw):
    cfg = dict(abstraction="micro", deck=DECK, batch=5000, discount_every=100_000,
               lcfr_until=10**9, prune_after=10**15)
    cfg.update(kw)
    return Blueprint.create(TrainConfig(**cfg))


def test_vectorised_best_response_matches_generic():
    bp = _bp()
    bp.train(iterations=20_000, parallel=False, log=lambda m: None)
    deals = enumerate_deals(10)
    sub = deals[np.random.default_rng(0).choice(len(deals), 200, replace=False)]
    g = SmallDeckGame(bp, sub)
    for average in (True, False):
        game, policy = g.as_efg_game(average)
        assert g.exploitability(average)["chips"] == pytest.approx(
            generic_exploitability(game, policy), rel=1e-9)


@pytest.mark.parametrize("prune", [False, True])
def test_production_solver_converges_on_perfect_recall_game(prune):
    # Hogwild threads, linear-CFR discounting, average strategies and (when
    # enabled, with a threshold low enough to fire) regret pruning.
    kw = dict(prune_after=200_000, prune_threshold=-1e5, regret_floor=-1.03e5) if prune else {}
    bp = _bp(**kw)
    game = None
    results = []
    for target in (1_000_000, 4_000_000):
        bp.train(iterations=target - bp.iterations, parallel=True, log=lambda m: None)
        game = game or SmallDeckGame(bp)
        results.append(game.exploitability()["mbb"])
    assert results[1] < 0.75 * results[0], results
