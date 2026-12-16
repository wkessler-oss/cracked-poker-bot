import numpy as np
import pytest

from pokerbot.abstraction.betting_tree import (
    DECISION, FOLD, PRESETS, SHOWDOWN, abstract_actions, build_tree,
)
from pokerbot.game import Action, Deal, GameConfig, HUNLState


@pytest.fixture(scope="module", params=list(PRESETS))
def tree(request):
    return build_tree(PRESETS[request.param])


def test_tree_shape(tree):
    dec = tree.kind == DECISION
    assert (tree.num_children[dec] >= 1).all()
    assert (tree.num_children[~dec] == 0).all()
    # every non-root node has exactly one parent
    assert len(np.unique(tree.child)) == len(tree.child) == tree.num_nodes - 1


def test_edges_are_well_formed(tree):
    for n in tree.decision_nodes():
        s, k = tree.child_start[n], tree.num_children[n]
        amts = tree.edge_amount[s : s + k]
        assert 0 in amts  # call/check always available
        raises = amts[amts > 0]
        assert len(set(raises)) == len(raises)  # no duplicate sizes
        assert (np.diff(raises) > 0).all()
        c = tree.committed[n]
        facing = c[0] != c[1]
        assert (-1 in amts) == facing  # fold only when facing a bet


def test_terminals(tree):
    sd = tree.kind == SHOWDOWN
    assert (tree.committed[sd, 0] == tree.committed[sd, 1]).all()
    fo = np.flatnonzero(tree.kind == FOLD)
    folder = tree.player[fo]
    assert (tree.committed[fo, folder] < tree.committed[fo, 1 - folder]).all()


def test_raise_cap_respected():
    abst = PRESETS["small"]
    s = HUNLState.new_hand(GameConfig(), Deal.random(np.random.default_rng(0)))
    for _ in range(abst.max_raises[0]):
        s.apply([a for a in abstract_actions(s, abst) if a.amount > 0][0])
    assert all(a.amount == 0 for a in abstract_actions(s, abst))


def test_pot_fraction_sizing():
    # Preflop open: pot after SB calls is 200, so 0.75 pot -> raise to 100 + 150.
    abst = PRESETS["tiny"]
    s = HUNLState.new_hand(GameConfig(), Deal.random(np.random.default_rng(0)))
    assert [a.amount for a in abstract_actions(s, abst)] == [0, 0, 250, 20000]
    assert abstract_actions(s, abst)[0] == Action.fold()
