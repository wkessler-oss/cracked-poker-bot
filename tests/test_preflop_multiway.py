import random

import numpy as np
import pytest

from pokerbot.abstraction.isomorphism import preflop_class
from pokerbot.cards import cards_from_str
from pokerbot.game import Action
from pokerbot.multiway.preflop import (
    DECISION, FOLDOUT, SHOWDOWN, PreflopBlueprint, PreflopConfig, build_preflop_tree,
)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_tree_follows_the_table_rules(n):
    """Random paths through the tree replay legally on the table engine, and
    terminals agree with it about who is still in the hand."""
    tree = build_preflop_tree(n)
    rng = random.Random(n)
    for _ in range(200):
        node, s = 0, tree.root_state()
        while tree.kind[node] == DECISION:
            assert s.to_act == tree.player[node]
            k = int(tree.num_children[node])
            e = rng.randrange(k)
            amt = int(tree.edge_amount[tree.child_start[node] + e])
            s.apply(Action.fold() if amt < 0 else Action.call() if amt == 0 else Action.raise_to(amt))
            node = int(tree.child[tree.child_start[node] + e])
            assert list(tree.committed[node]) == s.committed
        assert list(tree.in_hand[node]) == [not f for f in s.folded]
        assert tree.kind[node] == (FOLDOUT if len(s.in_hand()) == 1 else SHOWDOWN)


def test_open_size_is_two_and_a_half_big_blinds():
    tree = build_preflop_tree(6)
    s, k = int(tree.child_start[0]), int(tree.num_children[0])
    assert list(tree.edge_amount[s : s + k]) == [-1, 250, 10_000]  # UTG: fold, open 2.5bb, all-in


def _cls(h):
    return preflop_class(*cards_from_str(h))


def test_short_training_learns_obvious_preflop_play():
    bp = PreflopBlueprint.create(PreflopConfig(n=3, batch=100_000, discount_every=500_000,
                                               lcfr_until=4_000_000))
    bp.train(3_000_000, seed=1, log=lambda m: None)
    p_aa = bp.strategy(0, _cls("AsAh"))
    p_72 = bp.strategy(0, _cls("7s2h"))
    assert p_aa[0] < 0.05  # aces never fold first in
    assert p_72[0] > 0.8  # 7-2 offsuit folds first in


def test_save_load_roundtrip(tmp_path):
    bp = PreflopBlueprint.create(PreflopConfig(n=3, batch=20_000))
    bp.train(40_000, log=lambda m: None)
    path = bp.save(tmp_path / "p.npz")
    b2 = PreflopBlueprint.load(path)
    assert b2.iterations == bp.iterations
    assert np.array_equal(b2.ssum, bp.ssum)


def test_limp_tree_follows_the_table_rules_and_caps_limped_pots():
    from pokerbot.multiway.preflop import PreflopAbstraction
    from pokerbot.game import ActionType
    abst = PreflopAbstraction(limp=True, limp_max_raises=3)
    tree = build_preflop_tree(6, 100, abst)
    s0, k = int(tree.child_start[0]), int(tree.num_children[0])
    assert list(tree.edge_amount[s0 : s0 + k]) == [-1, 0, 250, 10_000]  # UTG may limp
    rng = random.Random(11)
    for _ in range(300):
        node, s = 0, tree.root_state()
        while tree.kind[node] == DECISION:
            e = rng.randrange(int(tree.num_children[node]))
            amt = int(tree.edge_amount[tree.child_start[node] + e])
            s.apply(Action.fold() if amt < 0 else Action.call() if amt == 0 else Action.raise_to(amt))
            node = int(tree.child[tree.child_start[node] + e])
            assert list(tree.committed[node]) == s.committed
        hist = s.history[0]
        first_raise = next((i for i, (_, a) in enumerate(hist) if a.kind == ActionType.RAISE), len(hist))
        limped = any(a.kind == ActionType.CALL and p != 4 for p, a in hist[:first_raise])  # seat 4 = SB
        if limped:
            assert sum(a.kind == ActionType.RAISE for _, a in hist) <= 3
