import itertools
import random

import numpy as np
import pytest

from pokerbot.abstraction.equity import HOLE_CARDS
from pokerbot.abstraction.isomorphism import hole_index
from pokerbot.eval.lbr import run_lbr, wp_vector
from pokerbot.eval.match import BlueprintPolicy, CallPolicy, duplicate_match
from pokerbot.evaluator import evaluate
from pokerbot.solver.blueprint import Blueprint, TrainConfig


def _wp(la, lb, board, n_known, samples=0):
    out, acc = np.empty(1326), np.empty(1326)
    cnt = np.empty(1326, np.int64)
    rem, full, seven = np.empty(52, np.int64), np.empty(5, np.int64), np.empty(7, np.int64)
    b = np.zeros(5, np.int64)
    b[:n_known] = board[:n_known]
    wp_vector(la, lb, b, n_known, samples, HOLE_CARDS, out, acc, cnt, rem, full, seven)
    return out


def _brute(la, lb, opp, board):
    rest = [c for c in range(52) if c not in (la, lb, *opp, *board)]
    score = n = 0
    for run in itertools.combinations(rest, 5 - len(board)):
        full = [*board, *run]
        me, them = evaluate(np.array([la, lb, *full])), evaluate(np.array([*opp, *full]))
        score += 1.0 if me > them else (0.5 if me == them else 0.0)
        n += 1
    return score / n


@pytest.mark.parametrize("n_known", [5, 4])
def test_wp_vector_exact_streets_match_brute_force(n_known):
    rng = np.random.default_rng(n_known)
    for _ in range(3):
        c = [int(x) for x in rng.choice(52, 9, replace=False)]
        la, lb, oa, ob, board = c[0], c[1], c[2], c[3], c[4:9]
        v = _wp(la, lb, np.array(board), n_known)
        assert v[hole_index(oa, ob)] == pytest.approx(_brute(la, lb, (oa, ob), board[:n_known]))
        assert v[hole_index(la, board[0])] == -1  # colliding hands are excluded


def test_wp_vector_flop_sampling_is_close():
    c = random.Random(7).sample(range(52), 7)  # LBR hole, opponent hole, flop
    v = _wp(c[0], c[1], np.array(c[4:]), 3, samples=4000)
    assert v[hole_index(c[2], c[3])] == pytest.approx(_brute(c[0], c[1], (c[2], c[3]), c[4:7]), abs=0.03)


@pytest.fixture(scope="module")
def trained(fake_cards):
    bp = Blueprint.create(TrainConfig(abstraction="small", batch=2000, discount_every=10_000,
                                      lcfr_until=100_000, prune_after=10**9), fake_cards)
    bp.train(iterations=200_000, parallel=False, log=lambda m: None)
    return bp


def test_call_only_accounting_matches_engine(trained):
    # Same matchup through two independent implementations: numba LBR (in
    # call-only mode) and the Python rules engine.  Expectations must agree.
    numba_r, _ = run_lbr(trained, 60_000, call_only=True, seed=1)
    py_r = duplicate_match(trained.tree, CallPolicy(), BlueprintPolicy(trained), pairs=6000, seed=1)
    gap = abs(numba_r.mbb_per_hand - py_r.mbb_per_hand)
    assert gap < 1.5 * (numba_r.ci95 + py_r.ci95), (numba_r, py_r)


def test_lbr_beats_calling_and_crushes_uniform(fake_cards, trained):
    # parallel runs are not bit-reproducible, so margins are kept wide
    lbr, _ = run_lbr(trained, 4000, flop_samples=50, seed=2)
    call, _ = run_lbr(trained, 4000, call_only=True, seed=2)
    assert lbr.mbb_per_hand > call.mbb_per_hand
    uniform = Blueprint.create(TrainConfig(abstraction="small"), fake_cards)  # zero regrets
    r, _ = run_lbr(uniform, 2000, flop_samples=50, seed=3)
    assert r.mbb_per_hand - r.ci95 > 1000
