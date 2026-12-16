import itertools
from pathlib import Path

import numpy as np
import pytest

from pokerbot.abstraction import clustering
from pokerbot.abstraction.equity import HOLE_CARDS, river_equities_for_board
from pokerbot.abstraction.isomorphism import (
    BINOM, SUIT_PERMS, BoardIndex, canonical_lookup, colex_rank, hole_from_index, hole_index,
    preflop_class,
)
from pokerbot.evaluator import evaluate

CARDS_FILE = Path(__file__).parent.parent / "data" / "cards_200.npz"


def test_hole_index_bijection():
    assert sorted(hole_index(a, b) for b in range(52) for a in range(b)) == list(range(1326))
    assert all(hole_index(*hole_from_index(i)) == i for i in range(1326))


def test_preflop_classes():
    classes = {preflop_class(a, b) for b in range(52) for a in range(b)}
    assert classes == set(range(169))
    assert preflop_class(48, 49) == 12  # AA
    assert preflop_class(48, 44) != preflop_class(48, 45)  # AKs vs AKo


def test_colex_rank_is_a_bijection_on_flops():
    ranks = {colex_rank(np.array(c), BINOM) for c in itertools.combinations(range(52), 3)}
    assert ranks == set(range(22100))


@pytest.mark.parametrize("k, n_canon", [(3, 1755), (4, 16432)])
def test_board_index_counts(k, n_canon):
    bi = BoardIndex.build(k)
    assert bi.num_canonical == n_canon
    assert bi.weight.sum() == BINOM[52, k]


def _relabel(cards, perm):
    return [(c & ~3) | int(SUIT_PERMS[perm, c & 3]) for c in cards]


@pytest.mark.slow
def test_river_canonicalisation_preserves_equity():
    bi = BoardIndex.build(5)
    rng = np.random.default_rng(0)
    eq_cache = {}
    for _ in range(200):
        c = [int(x) for x in rng.choice(52, 7, replace=False)]
        p = int(rng.integers(24))
        a, b, board = c[0], c[1], np.array(c[2:])
        c2 = _relabel(c, p)
        d1, h1 = canonical_lookup(a, b, board, bi.canon_id, bi.perm_of, BINOM, SUIT_PERMS)
        d2, h2 = canonical_lookup(c2[0], c2[1], np.array(c2[2:]), bi.canon_id, bi.perm_of, BINOM, SUIT_PERMS)
        assert d1 == d2
        if d1 not in eq_cache:
            eq_cache[d1] = river_equities_for_board(bi.boards[d1], HOLE_CARDS)
        # both hole indices are strategically identical on the canonical board
        assert eq_cache[d1][h1] == eq_cache[d1][h2]
        direct = river_equities_for_board(board, HOLE_CARDS)[hole_index(a, b)]
        assert eq_cache[d1][h1] == pytest.approx(direct)


def test_river_equity_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(3):
        c = rng.choice(52, 7, replace=False)
        board = np.sort(c[2:])
        eq = river_equities_for_board(board, HOLE_CARDS)[hole_index(c[0], c[1])]
        me = evaluate(c)
        rest = [x for x in range(52) if x not in c]
        w = t = 0
        for o in itertools.combinations(rest, 2):
            s = evaluate(np.array([*o, *board]))
            w += s < me
            t += s == me
        assert eq == pytest.approx((w + t / 2) / 990)


def test_kmedians_recovers_separated_groups():
    rng = np.random.default_rng(0)
    centres = np.array([[20] * 10, [120] * 10, [230] * 10])
    X = np.concatenate([np.clip(c + rng.integers(-5, 6, (500, 10)), 0, 255) for c in centres]).astype(np.uint8)
    w = np.ones(len(X))
    C = clustering.fit_kmedians(X, w, 3, sample_size=1500, iters=10)
    assert np.abs(C.astype(int) - centres).max() <= 3  # medians, sorted weakest first
    labels, _ = clustering.assign(X, C)
    assert (labels[:500] == 0).all() and (labels[500:1000] == 1).all() and (labels[1000:] == 2).all()


def test_quantile_buckets_equal_mass_and_ties():
    vals = np.arange(1000)
    lut = clustering.quantile_buckets(vals, np.ones(1000), 10, levels=1000)
    assert (np.bincount(lut[vals], minlength=10) == 100).all()
    vals = np.array([5] * 500 + list(range(500, 1000)))
    lut = clustering.quantile_buckets(vals, np.ones(1000), 10, levels=1000)
    assert len(set(lut[vals[:500]])) == 1  # a tie never straddles buckets


@pytest.mark.skipif(not CARDS_FILE.exists(), reason="run scripts/build_abstraction.py first")
def test_built_abstraction_sanity():
    from pokerbot.abstraction.buckets import CardAbstraction
    from pokerbot.cards import cards_from_str as C

    ca = CardAbstraction.load(CARDS_FILE)
    board = C("Kh7d2c9sQh")
    nuts, air = C("KsKd"), C("3d4c")
    for s in (1, 2, 3):
        assert ca.bucket(s, nuts, board) > ca.bucket(s, air, board)
    rng = np.random.default_rng(0)
    for _ in range(100):
        c = [int(x) for x in rng.choice(52, 7, replace=False)]
        c2 = _relabel(c, int(rng.integers(24)))
        for s in (1, 2, 3):
            assert ca.bucket(s, c[:2], c[2:]) == ca.bucket(s, c2[:2], c2[2:])
