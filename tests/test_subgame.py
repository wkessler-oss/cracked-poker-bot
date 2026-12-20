import itertools

import numpy as np
import pytest

from pokerbot.abstraction.betting_tree import PRESETS, SEARCH_RIVER, abstract_actions
from pokerbot.abstraction.equity import HOLE_CARDS
from pokerbot.abstraction.isomorphism import hole_index
from pokerbot.cfr.exploitability import exploitability as generic_exploitability
from pokerbot.evaluator import evaluate
from pokerbot.game import Action, Deal, GameConfig, HUNLState
from pokerbot.search.subgame import Subgame, _fold_values, _showdown_values, board_strengths


def river_state(seed, pre=(Action.raise_to(300), Action.call())):
    s = HUNLState.new_hand(GameConfig(), Deal.random(np.random.default_rng(seed)))
    for a in pre:
        s.apply(a)
    while s.street < 3:
        s.apply(Action.call())
    return s


def test_terminal_values_match_brute_force():
    rng = np.random.default_rng(0)
    board = np.array(rng.choice(52, 5, replace=False), np.int64)
    strength, order, n = board_strengths(board, HOLE_CARDS)
    ro = np.zeros(1326)
    ro[order] = rng.random(n)
    fold, sd, cb = np.zeros(1326), np.zeros(1326), np.zeros(104)
    _fold_values(ro, 7.0, order, n, HOLE_CARDS, cb, fold)
    _showdown_values(ro, 3.0, order, strength, n, HOLE_CARDS, cb, sd)
    for h in order[::97]:
        a, b = HOLE_CARDS[h]
        comp = [o for o in order if not {a, b} & set(HOLE_CARDS[o])]
        assert fold[h] == pytest.approx(7.0 * ro[comp].sum())
        net = sum(ro[o] * np.sign(strength[h] - strength[o]) for o in comp)
        assert sd[h] == pytest.approx(3.0 * net)


def _efg(sg):
    """The subgame in cfr.games form: chance deals a compatible hand pair."""
    tree = sg.tree
    hands = [np.flatnonzero(sg.ranges[p]) for p in range(2)]
    pairs, probs = [], []
    for h0 in hands[0]:
        for h1 in hands[1]:
            if not set(HOLE_CARDS[h0]) & set(HOLE_CARDS[h1]):
                pairs.append((h0, h1))
                probs.append(sg.ranges[0, h0] * sg.ranges[1, h1])
    probs = np.array(probs) / sum(probs)

    class G:
        def root(self): return (None, 0)
        def is_chance(self, s): return s[0] is None
        def chance_outcomes(self, s): return list(zip(range(len(pairs)), probs))
        def is_terminal(self, s): return s[0] is not None and tree.kind[s[1]] != 0
        def player(self, s): return int(tree.player[s[1]])
        def actions(self, s): return list(range(int(tree.num_children[s[1]])))
        def next(self, s, a):
            return (a, 0) if s[0] is None else (s[0], int(tree.child[tree.child_start[s[1]] + a]))
        def utility(self, s, p):
            (h0, h1), node = pairs[s[0]], s[1]
            c = tree.committed[node]
            if tree.kind[node] == 1:
                return -c[p] if tree.player[node] == p else c[1 - p]
            r = np.sign(sg.strength[h0] - sg.strength[h1]) * (1 if p == 0 else -1)
            return r * c[p]
        def infoset(self, s):
            q = int(tree.player[s[1]])
            return (s[1], pairs[s[0]][q])

    def policy(s):
        q = int(tree.player[s[1]])
        return list(sg.strategy(s[1])[pairs[s[0]][q]])

    return G(), policy


def test_subgame_best_response_matches_generic():
    s = river_state(3)
    rng = np.random.default_rng(3)
    ranges = np.zeros((2, 1326))
    for p in range(2):  # a handful of hands each keeps the generic BR fast
        ranges[p, rng.choice(1326, 12, replace=False)] = rng.random(12)
    sg = Subgame(s, ranges)
    if (sg.ranges.sum(axis=1) == 0).any():
        pytest.skip("random ranges hit the board")
    sg.solve(30)
    game, policy = _efg(sg)
    assert sg.exploitability()["chips"] == pytest.approx(generic_exploitability(game, policy), rel=1e-9)


def test_river_solver_converges():
    sg = Subgame(river_state(5), np.ones((2, 1326)))
    sg.solve(50)
    early = sg.exploitability()["pct_pot"]
    sg.solve(450)
    late = sg.exploitability()["pct_pot"]
    assert late < early / 4 and late < 1.5


def test_strategy_rows_are_distributions():
    sg = Subgame(river_state(6), np.ones((2, 1326)))
    sg.solve(20)
    for n in sg.tree.decision_nodes()[:10]:
        assert np.allclose(sg.strategy(int(n)).sum(axis=1), 1.0)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_search_tree_contains_blueprint_river_actions(preset):
    # LBR and the blueprint act inside the search tree, so it must contain them.
    for seed in range(5):
        for pre in ((Action.raise_to(300), Action.call()),
                    (Action.raise_to(250), Action.raise_to(900), Action.call())):
            s = river_state(seed, pre)
            for bet in (None, "pot"):
                st = s.clone()
                if bet == "pot":
                    st.apply(Action.raise_to(st.pot))  # facing a bet of one pot
                bp = {a.amount for a in abstract_actions(st, PRESETS[preset])}
                assert bp <= {a.amount for a in abstract_actions(st, SEARCH_RIVER)}


def test_fold_lock_cuts_bluffs_and_leaves_overbets_alone():
    from pokerbot.search.subgame import fold_lock

    s = river_state(1)
    plain = Subgame(s, np.ones((2, 1326)))
    t = plain.tree
    r = int(t.player[0])  # the bettor; its opponent is locked
    lock = fold_lock(t, 1 - r)
    for n in t.decision_nodes():
        to_call = int(t.committed[n].max() - t.committed[n, t.player[n]])
        before = int(t.committed[n].sum()) - to_call
        locked = lock[n, 0] >= 0
        assert not locked or (t.player[n] == 1 - r and 0 < to_call <= before)
        if t.player[n] == 1 - r and to_call > before:
            assert not locked  # overbets (here: the all-in) stay at equilibrium
    assert (lock[:, 0] >= 0).any()

    tilted = Subgame(s, np.ones((2, 1326)), fold_tilt=0.5, locked=1 - r)
    plain.solve(300)
    tilted.solve(300)
    s0, k = int(t.child_start[0]), int(t.num_children[0])
    bets = t.edge_amount[s0 : s0 + k] > 0
    weakest = plain.order[np.argsort(plain.strength[plain.order])][: plain.n_valid // 4]
    bluff = [sg.strategy(0)[weakest][:, bets].sum(axis=1).mean() for sg in (plain, tilted)]
    assert bluff[1] < bluff[0] / 2  # against a station we stop bluffing ...
    over = bets & (t.edge_amount[s0 : s0 + k] - t.committed[0, r] > s.pot)
    assert tilted.strategy(0)[plain.order][:, over].sum(axis=1).mean() < 0.05  # ... without shoving
