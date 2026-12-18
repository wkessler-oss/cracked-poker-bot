import random

import numpy as np
import pytest

from pokerbot.abstraction.equity import HOLE_CARDS
from pokerbot.cards import cards_from_str
from pokerbot.game import Action
from pokerbot.multiway.agent import RingAgent, _HeadsUp
from pokerbot.multiway.arena import masked_view, play_ring_hand, ring_match
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, RingRandomBot
from pokerbot.multiway.equity import equity
from pokerbot.multiway.preflop import PreflopBlueprint, PreflopConfig
from pokerbot.multiway.table import FLOP, TableConfig, TableState


def _combo(text):
    a, b = sorted(cards_from_str(text))
    return next(i for i, (x, y) in enumerate(HOLE_CARDS) if (x, y) == (a, b))


def test_equity_matches_known_values():
    rng = random.Random(1)
    aces = tuple(cards_from_str("AsAh"))
    assert equity(aces, (), [None], 20_000, rng) == pytest.approx(0.852, abs=0.01)
    # Against one known hand on a complete board the answer is exact.
    kings = np.zeros(len(HOLE_CARDS))
    kings[_combo("KsKh")] = 1.0
    board = tuple(cards_from_str("2c7d9hTsJc"))
    assert equity(aces, board, [kings], 50, rng) == 1.0
    # Two opponents with the same hand split three ways with a board-played straight.
    board = tuple(cards_from_str("TcJdQhKsAc"))
    queens = np.zeros(len(HOLE_CARDS))
    queens[_combo("2s3h")] = 1.0
    assert equity(tuple(cards_from_str("4s5h")), board, [queens, None], 200, rng) == pytest.approx(1 / 3, abs=0.02)


def test_masked_view_hides_other_cards():
    rng = random.Random(2)
    cards = rng.sample(range(52), 11)
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, [tuple(cards[i:i + 2]) for i in (0, 2, 4)], tuple(cards[6:]))
    v = masked_view(s, 1)
    assert v.hole[1] == s.hole[1] and v.hole[0] == v.hole[2] == (-1, -1)
    assert v.board == (-1,) * 5


@pytest.mark.parametrize("n", [2, 3, 6])
def test_bots_play_legal_hands_and_conserve_chips(n):
    rng = random.Random(n)
    for h in range(60):
        agents = [RingCallBot(), RingRaiseBot(0.7), RingRandomBot(h), EquityBot(h)][: n] if n < 4 else \
            [RingCallBot(), RingRaiseBot(0.7), RingRandomBot(h), EquityBot(h), RingRandomBot(h + 1000), RingRaiseBot(2.0)][:n]
        cards = rng.sample(range(52), 2 * n + 5)
        stacks = [rng.randrange(1000, 5001) for _ in range(n)]
        pay = play_ring_hand(agents, stacks, h % n, [tuple(cards[2 * i:2 * i + 2]) for i in range(n)],
                             tuple(cards[2 * n:]))
        assert sum(pay) == 0
        assert all(-stacks[i] <= pay[i] for i in range(n))


def test_ring_match_of_identical_agents_is_exactly_even():
    """Seat rotation gives the hero every seat's result, so against copies of
    itself a deterministic agent scores exactly zero."""
    r = ring_match(RingCallBot(), [RingCallBot() for _ in range(4)], 10, seed=3)
    assert r.result.mbb_per_hand == 0.0
    assert np.all(r.per_deal == 0)


def test_heads_up_embedding_maps_pot_and_stacks():
    """A three-way hand reduced to two players on the flop: the heads-up game
    has the pot split into equal commitments and the effective stack behind,
    in 100-chip big blinds."""
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    s = TableState.new_hand(TableConfig(), [2000, 1500, 3000], 0, [tuple(cards[i:i + 2]) for i in (0, 2, 4)],
                            tuple(cards[6:]))
    s.apply(Action.raise_to(60))  # button opens to 3bb
    s.apply(Action.fold())  # small blind folds
    s.apply(Action.call())  # big blind calls
    assert s.street == FLOP and s.pot == 130
    hu = _HeadsUp(s, FLOP, s.in_hand())
    assert (hu.oop, hu.ip) == (2, 0)  # the big blind acts first
    assert hu.c_each == 325  # 130 chips = 6.5bb = 650 heads-up chips, half each
    assert hu.config.stack == 325 + (2000 - 60) * 5  # the button is the shorter stack
    assert hu.state.to_act == 1 and hu.state.committed == [325, 325]
    # A real bet of half the pot is a half-pot heads-up bet.
    a = hu.to_hu(s, 2, Action.raise_to(65))
    assert a == Action.raise_to(325 + 325)


@pytest.fixture(scope="module")
def preflop3():
    b = PreflopBlueprint.create(PreflopConfig(n=3, batch=20_000, chunks=4, discount_every=100_000,
                                              lcfr_until=400_000))
    b.train(200_000, seed=5, log=lambda m: None)
    return b


def test_ring_agent_plays_legal_hands(preflop3, small_blueprint):
    """The agent follows the preflop blueprint, searches two-player postflop
    pots and uses the equity rule otherwise, without illegal actions."""
    agent = RingAgent({3: preflop3}, small_blueprint, seed=6, search_seconds=None, search_iters=20,
                      equity_samples=50)
    r = ring_match(agent, [EquityBot(1), RingRandomBot(2)], 20, seed=7)
    assert np.isfinite(r.result.mbb_per_hand)
    assert agent.hands == 60
    assert agent.hu_solves > 0 and agent.equity_decisions > 0
    assert agent.solve_iterations == 20 * agent.hu_solves


def test_ring_agent_heads_up_table(small_blueprint):
    """With no preflop blueprint for the table size the agent still plays
    (equity rule preflop, search postflop)."""
    agent = RingAgent({}, small_blueprint, seed=8, search_seconds=None, search_iters=10, equity_samples=50)
    r = ring_match(agent, [RingCallBot()], 15, seed=9)
    assert np.isfinite(r.result.mbb_per_hand)
    assert agent.preflop_lost == 0 and agent.hu_solves > 0
