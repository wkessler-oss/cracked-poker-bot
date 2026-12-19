import random

import numpy as np

from pokerbot.abstraction.equity import HOLE_CARDS, river_equities_for_board
from pokerbot.cards import cards_from_str
from pokerbot.multiway.equity import equity
from pokerbot.multiway.strength import action_likelihood, board_strength, range_percentile

HOLES = np.asarray(HOLE_CARDS, np.int64)


def _idx(text):
    a, b = sorted(cards_from_str(text))
    return next(i for i, (x, y) in enumerate(HOLE_CARDS) if (x, y) == (a, b))


def test_river_strength_is_river_equity_and_board_cards_are_excluded():
    board = tuple(cards_from_str("2c7d9hTsJc"))
    s = board_strength(board)
    assert np.allclose(s, river_equities_for_board(np.asarray(board, np.int64), HOLES))
    assert s[_idx("2c3d")] == -1
    assert s[_idx("KhQh")] > 0.99  # the nut straight


def test_flop_strength_counts_draws():
    board = tuple(cards_from_str("8h9hKc"))
    s = board_strength(board)
    draw, air = s[_idx("ThJh")], s[_idx("2c3d")]
    assert draw > 0.5 > air  # an open-ended straight flush draw is ahead of a random hand


def test_bigger_bets_mean_stronger_ranges():
    q = np.linspace(0, 1, 101)
    small, pot, shove = (action_likelihood(q, "bet", f) for f in (0.33, 1.0, 20.0))
    for lk in (small, pot, shove):
        assert np.all(np.diff(lk) >= 0)  # monotone in strength
    mean = lambda lk: (q * lk).sum() / lk.sum()
    assert mean(small) < mean(pot) < mean(shove)
    check = action_likelihood(q, "check")
    assert check[-1] < check[50] and check.min() > 0.3


def test_the_hand_we_lost_live():
    """Live, 2026-12-19: on 7h8cKs5h7d a player shoved 4,906 into 220 and
    our 8hJh called.  Against the shover's range narrowed by that overbet,
    the pair of eights has far less equity than against an unread range."""
    board = tuple(cards_from_str("7h8cKs5h7d"))
    s = board_strength(board)
    w = np.ones(len(HOLE_CARDS))
    narrowed = w * action_likelihood(range_percentile(s, w), "bet", 4906 / 220)
    hole = tuple(cards_from_str("8hJh"))
    rng = random.Random(3)
    unread = equity(hole, board, [w], 4000, rng)
    read = equity(hole, board, [narrowed], 4000, rng)
    assert unread > 0.6 and read < 0.3
    assert read < 695 / (5126 + 695) + 0.2  # far closer to the price than before
