import random

import pytest

from pokerbot.cards import cards_from_str
from pokerbot.game import Action, Deal, GameConfig, HUNLState
from pokerbot.multiway.table import FLOP, PREFLOP, TableConfig, TableState


def _random_action(rng, can_fold, bounds):
    opts = ["call"] + (["fold"] if can_fold else []) + (["raise"] if bounds else [])
    k = rng.choice(opts)
    if k == "fold":
        return Action.fold()
    if k == "call":
        return Action.call()
    lo, hi = bounds
    return Action.raise_to(hi if rng.random() < 0.15 else rng.randint(lo, hi))


def test_heads_up_matches_the_two_player_engine():
    """Random hands through both engines (the heads-up engine counts raises in
    whole-hand totals, the table in street amounts)."""
    rng = random.Random(0)
    for _ in range(400):
        deal = Deal.sample(rng)
        button = rng.randrange(2)
        hu = HUNLState.new_hand(GameConfig(), deal, button)
        hole = list(deal.hole)
        t = TableState.new_hand(TableConfig(50, 100), [20000, 20000], button, hole, deal.board)
        while not hu.is_terminal:
            assert t.to_act == hu.to_act and not t.finished
            assert t.committed == hu.committed
            p = hu.to_act
            base = t.committed[p] - t.street_bet[p]
            hb, tb = hu.raise_bounds(), t.raise_bounds()
            assert (hb is None) == (tb is None)
            if hb:
                assert hb == (tb[0] + base, tb[1] + base)
            assert hu.can_fold() == t.can_fold()
            a = _random_action(rng, hu.can_fold(), tb)
            t.apply(a)
            hu.apply(Action.raise_to(a.amount + base) if a.amount else a)
        assert t.finished
        assert t.payoffs() == [hu.utility(0), hu.utility(1)]


def _table(stacks, button, holes, board):
    return TableState.new_hand(TableConfig(10, 20), stacks, button,
                               [tuple(cards_from_str(h)) for h in holes], cards_from_str(board))


def test_blinds_and_first_to_act():
    for n in range(3, 7):
        t = _table([2000] * n, 1, ["2c3d"] * n, "4h5h6h7s9s")
        sb, bb = (2) % n, (3) % n
        assert t.committed[sb] == 10 and t.committed[bb] == 20
        assert t.to_act == (bb + 1) % n
        while t.street == PREFLOP:  # everyone calls, big blind checks
            t.apply(Action.call())
        assert t.street == FLOP and t.to_act == 2 % n  # first seat after the button


def test_side_pots():
    # seat 0 shortest with the best hand, seat 1 middle with the second best
    t = _table([500, 1500, 3000], 0, ["AhAd", "KhKd", "7c2d"], "AsKs9c4d3h")
    t.apply(Action.raise_to(500))  # seat 0 (button, first to act 3-handed) all-in
    t.apply(Action.raise_to(1500))  # seat 1 (SB) all-in
    t.apply(Action.call())  # seat 2 (BB) calls 1500
    assert t.finished
    # main pot 1500 -> seat 0; side pot 2000 -> seat 1; seat 2 loses 1500
    assert t.payoffs() == [1000, 500, -1500]


def test_split_pot_and_odd_chip():
    t = _table([1000, 1000, 1000], 0, ["AhKd", "AdKh", "2c3c"], "QsJsTs4d4h")
    t.apply(Action.call())  # seat 0 (button, UTG with 3) limps 20
    t.apply(Action.fold())  # seat 1 (SB) folds 10
    t.apply(Action.call())  # seat 2 (BB) checks
    for _ in range(6):
        t.apply(Action.call())  # check it down
    assert t.finished
    # seats 0 and 2: board straight for both (A-high for seat 0 beats seat 2's)
    assert t.payoffs() == [30, -10, -20]


def test_short_all_in_does_not_reopen_betting():
    t = _table([2000, 2000, 130], 0, ["AhKd", "AdKh", "2c3c"], "QsJsTs4d4h")
    # seat 0 button/UTG raises to 100; seat 1 SB calls; seat 2 BB all-in for 130 (+30, not a full raise)
    t.apply(Action.raise_to(100))
    t.apply(Action.call())
    t.apply(Action.raise_to(130))
    assert t.to_act == 0
    assert t.raise_bounds() is None and not t.legal(Action.raise_to(400))
    t.apply(Action.call())
    assert t.to_act == 1 and t.raise_bounds() is None
    t.apply(Action.call())
    assert t.street == FLOP


def test_full_raise_reopens_betting():
    t = _table([2000, 2000, 2000], 0, ["AhKd", "AdKh", "2c3c"], "QsJsTs4d4h")
    t.apply(Action.raise_to(60))
    t.apply(Action.call())
    t.apply(Action.raise_to(200))  # full raise by the big blind
    assert t.raise_bounds() == (340, 2000)


@pytest.mark.parametrize("n", [3, 6])
def test_random_hands_conserve_chips(n):
    rng = random.Random(n)
    for _ in range(300):
        stacks = [rng.randint(100, 5000) for _ in range(n)]
        cards = rng.sample(range(52), 2 * n + 5)
        t = TableState.new_hand(TableConfig(10, 20), stacks, rng.randrange(n),
                                [tuple(cards[2 * i : 2 * i + 2]) for i in range(n)], cards[2 * n :])
        while not t.finished:
            t.apply(_random_action(rng, t.can_fold(), t.raise_bounds()))
        pay = t.payoffs()
        assert sum(pay) == 0
        assert all(-stacks[i] <= pay[i] for i in range(n))
