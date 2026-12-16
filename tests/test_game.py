import numpy as np
import pytest

from pokerbot.cards import cards_from_str
from pokerbot.game import FLOP, PREFLOP, RIVER, Action, Deal, GameConfig, HUNLState

CFG = GameConfig()


def deal_from(h0, h1, board):
    a, b, c = cards_from_str(h0), cards_from_str(h1), cards_from_str(board)
    return Deal(hole=(tuple(a), tuple(b)), board=tuple(c))


def new(button=0, d=None):
    d = d or deal_from("AsAd", "KsKd", "2c7h9dJc3s")
    return HUNLState.new_hand(CFG, d, button)


def test_blinds_and_first_actor():
    s = new(button=1)
    assert s.committed == [100, 50]
    assert s.to_act == 1 and s.to_call() == 50
    assert s.raise_bounds() == (200, 20000)


def test_limp_gives_big_blind_option():
    s = new()
    s.apply(Action.call())
    assert s.street == PREFLOP and s.to_act == 1 and not s.can_fold()
    s.apply(Action.call())
    assert s.street == FLOP and s.to_act == 1  # BB acts first postflop
    assert s.board == tuple(cards_from_str("2c7h9d"))


def test_min_raise_tracks_largest_increment():
    s = new()
    s.apply(Action.raise_to(300))  # +200
    assert s.raise_bounds() == (500, 20000)
    s.apply(Action.raise_to(1000))  # +700
    assert s.raise_bounds() == (1700, 20000)
    assert not s.is_legal(Action.raise_to(1600))


def test_check_check_to_showdown_and_payoff():
    s = new()
    s.apply(Action.call()); s.apply(Action.call())
    for _ in range(3):
        s.apply(Action.call()); s.apply(Action.call())
    assert s.is_terminal and s.street == RIVER + 1
    assert s.utility(0) == 100 and s.utility(1) == -100
    assert s.acpc_betting() == "cc/cc/cc/cc"


def test_fold():
    s = new()
    s.apply(Action.raise_to(300))
    s.apply(Action.fold())
    assert s.is_terminal and s.utility(0) == 100 and s.utility(1) == -100


def test_all_in_runs_out_board():
    s = new()
    s.apply(Action.raise_to(20000))
    assert s.raise_bounds() is None
    s.apply(Action.call())
    assert s.is_terminal and s.utility(0) == 20000


def test_split_pot():
    d = deal_from("2c3d", "2h3s", "AsKdQhJcTd")  # both play the broadway straight
    s = new(d=d)
    s.apply(Action.raise_to(20000)); s.apply(Action.call())
    assert s.utility(0) == 0 and s.utility(1) == 0


def test_illegal_actions_rejected():
    s = new()
    with pytest.raises(ValueError):
        s.apply(Action.raise_to(150))
    s.apply(Action.call())
    assert not s.is_legal(Action.fold())  # BB can check, folding is illegal


def test_random_playouts_zero_sum_and_bounded():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        s = HUNLState.new_hand(CFG, Deal.random(rng), button=int(rng.integers(2)))
        while not s.is_terminal:
            choice = rng.integers(3)
            b = s.raise_bounds()
            if choice == 0 and s.can_fold():
                s.apply(Action.fold())
            elif choice == 2 and b is not None:
                s.apply(Action.raise_to(int(rng.integers(b[0], b[1] + 1))))
            else:
                s.apply(Action.call())
        u = s.utility(0)
        assert u == -s.utility(1)
        assert abs(u) <= CFG.stack
