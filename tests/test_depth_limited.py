import random

import numpy as np
import pytest

from pokerbot.abstraction.betting_tree import FOLD, SHOWDOWN
from pokerbot.abstraction.isomorphism import hole_index
from pokerbot.evaluator import evaluate
from pokerbot.game import Action, Deal, GameConfig, HUNLState
from pokerbot.search.depth_limited import (
    BIAS, BlueprintIndex, DepthLimitedSubgame, blueprint_values,
)
from pokerbot.search.subgame import Subgame


def _strength(hole, board):
    return evaluate(np.array(list(hole) + list(board), np.int64))


def _scalar_ev(bp, n, hs, ho, sp, j, board):
    """Searcher's expected chips at blueprint node n, holding hs against ho,
    the opponent playing continuation j: a plain recursive walk."""
    t = bp.tree
    if t.kind[n] == FOLD:
        return -t.committed[n, sp] if t.player[n] == sp else t.committed[n, 1 - sp]
    if t.kind[n] == SHOWDOWN:
        return t.committed[n, sp] * np.sign(_strength(hs, board) - _strength(ho, board))
    q = int(t.player[n])
    hand = hs if q == sp else ho
    p = bp.strategy(n, bp.cards.bucket(int(t.street[n]), hand, board), True).copy()
    s, k = int(t.child_start[n]), int(t.num_children[n])
    if q != sp and j:
        cls = [1 if a < 0 else 2 if a == 0 else 3 for a in t.edge_amount[s : s + k]]
        p *= [BIAS if c == j else 1.0 for c in cls]
        p /= p.sum()
    return sum(p[a] * _scalar_ev(bp, int(t.child[s + a]), hs, ho, sp, j, board) for a in range(k))


@pytest.mark.parametrize("street", [2, 3])
def test_leaf_evaluator_matches_scalar_walk(small_blueprint, street):
    bp = small_blueprint
    idx = BlueprintIndex.of(bp)
    rng = random.Random(street)
    for trial in range(3):
        node = int(rng.choice(list(idx.roots[street])))
        cards = rng.sample(range(52), 9)
        board, hs, ho = cards[:5], tuple(cards[5:7]), tuple(cards[7:9])
        sp = trial % 2
        rs = np.zeros(1326)
        rs[hole_index(*hs)] = 1.0
        ro = np.zeros((4, 1326))
        ro[:, hole_index(*ho)] = 1.0
        vs, vo = blueprint_values(bp, node, board, rs, ro, sp=sp, scale=1.5)
        for j in range(4):
            want = 1.5 * _scalar_ev(bp, node, hs, ho, sp, j, board)
            assert vs[j, hole_index(*hs)] == pytest.approx(want, abs=1e-6)
            assert vo[j, hole_index(*ho)] == pytest.approx(-want, abs=1e-6)


def _state(street, deal, actions=()):
    s = HUNLState.new_hand(GameConfig(), deal, 0)
    s.apply(Action.raise_to(250))
    s.apply(Action.call())
    while s.street < street:
        s.apply(Action.call())
        s.apply(Action.call())
    for a in actions:
        s.apply(a)
    return s


def test_river_matches_exact_solver(small_blueprint):
    deal = Deal.sample(random.Random(3))
    root = _state(3, deal)
    ranges = np.ones((2, 1326))
    dl = DepthLimitedSubgame(root, ranges, small_blueprint, searcher=0, board=deal.board)
    dl.solve(1000)
    ex = Subgame(root, ranges, board=np.array(deal.board))
    ex.solve(300)
    a, b = dl.exploitability(), ex.exploitability()
    assert a["pct_pot"] < 1.0 and b["pct_pot"] < 2.0  # both converge (simultaneous DCFR more slowly)
    assert a["value0"] == pytest.approx(b["value0"], abs=0.01 * root.pot)


def test_turn_exploitability_falls(small_blueprint):
    deal = Deal.sample(random.Random(4))
    sub = DepthLimitedSubgame(_state(2, deal), np.ones((2, 1326)), small_blueprint, searcher=1,
                              board=deal.board, rng=random.Random(0))
    sub.solve(10)
    early = sub.exploitability()["pct_pot"]
    sub.solve(190)
    late = sub.exploitability()["pct_pot"]
    assert late < early / 3 and late < 10.0


def test_all_in_showdown_before_river_is_exact(small_blueprint):
    """Facing a turn shove with one known hand each: the best response is
    max(fold, call), and the call's value is the exact equity over all rivers."""
    deal = Deal.sample(random.Random(5))
    root = _state(2, deal, [Action.raise_to(20_000)])  # seat 1 (big blind) shoves the turn
    assert root.to_act == 0
    hs, ho = deal.hole
    ranges = np.zeros((2, 1326))
    ranges[0, hole_index(*hs)] = ranges[1, hole_index(*ho)] = 1.0
    sub = DepthLimitedSubgame(root, ranges, small_blueprint, searcher=0, board=deal.board)
    sub.solve(5)
    turn = list(deal.board[:4])
    rivers = [c for c in range(52) if c not in turn + list(hs) + list(ho)]
    eq = np.mean([np.sign(_strength(hs, turn + [r]) - _strength(ho, turn + [r])) for r in rivers])
    want = max(-float(root.committed[0]), 20_000 * eq)
    assert sub.exploitability()["br0"] == pytest.approx(want, abs=1e-6)


def test_leaf_mapping_prefers_anchor_descendants(small_blueprint):
    idx = BlueprintIndex.of(small_blueprint)
    t = small_blueprint.tree
    anchor = int(idx.roots[1][0])
    node, scale = idx.map_leaf(2, 400, anchor)
    assert anchor < node < idx.end[anchor] and t.street[node] == 2
    assert scale == pytest.approx(400 / t.committed[node, 0])


def test_full_fold_lock_never_folds_at_locked_nodes(small_blueprint):
    deal = Deal.sample(random.Random(6))
    sub = DepthLimitedSubgame(_state(2, deal), np.ones((2, 1326)), small_blueprint, searcher=1,
                              board=deal.board, rng=random.Random(0), fold_tilt=1.0)
    sub.solve(30)
    rows = np.flatnonzero(sub.lock[:, 0] >= 0)
    assert len(rows) and all(sub.tree.player[n] == 0 for n in rows)  # only the searcher's opponent
    for n in rows:
        assert sub.strategy(n)[sub.order, sub.lock[n, 0]].max() == 0.0
