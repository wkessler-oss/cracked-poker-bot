import random

import numpy as np
import pytest

from pokerbot.abstraction.equity import HOLE_CARDS
from pokerbot.cards import cards_from_str
from pokerbot.game import Action
from pokerbot.abstraction.isomorphism import preflop_class
from pokerbot.multiway.agent import COMBO_CLASS, PF_PURIFY, RingAgent, _HeadsUp
from pokerbot.multiway.arena import masked_view, play_ring_hand, ring_match
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, RingRandomBot
from pokerbot.multiway.equity import equity
from pokerbot.multiway.preflop import PreflopBlueprint, PreflopConfig
from pokerbot.multiway.strength import preflop_rank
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


# ---------------------------------------------------------------- preflop safety (pf_safe)
def _decision_nodes(pf, limit=40):
    t = pf.tree
    return [n for n in range(t.num_nodes) if int(t.num_children[n]) > 1][:limit]


def test_pf_safe_off_plays_the_blueprint_unchanged(preflop3):
    agent = RingAgent({3: preflop3}, None, seed=1)
    agent.new_hand(0, 3, 0)
    for node in _decision_nodes(preflop3):
        for hole in ((0, 1), (48, 49), (12, 33)):
            np.testing.assert_array_equal(agent._pf_probs(node, hole),
                                          preflop3.strategy(node, preflop_class(*hole)))


def test_pf_safe_ranks_thin_nodes_and_purifies(preflop3):
    """At an undertrained node the node's frequencies over our range are kept
    but given out by hand strength; actions under PF_PURIFY are dropped."""
    agent = RingAgent({3: preflop3}, None, seed=1, pf_safe=True)
    agent.new_hand(0, 3, 0)
    rank = np.asarray(preflop_rank())
    order = np.argsort(rank)  # weakest first
    t = preflop3.tree
    w = np.bincount(COMBO_CLASS, minlength=169).astype(float)  # our range: every combo
    for node in _decision_nodes(preflop3, 10):
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        aggr = np.argsort(np.argsort(t.edge_amount[s0:s0 + k]))  # 0 = fold ... k-1 = biggest raise
        mixes = np.array([agent._pf_ranked(node, c) for c in range(169)])
        level = mixes @ aggr
        assert np.all(np.diff(level[order]) >= -1e-9)  # stronger hands never play more passively
        table = preflop3.strategy_table(node)
        np.testing.assert_allclose(w @ mixes / w.sum(), w @ table / w.sum(), atol=1e-9)
        for c in range(0, 169, 7):
            p = agent._pf_probs(node, (4 * (c % 13), 4 * (c % 13) + 1))
            assert np.all((p == 0) | (p >= PF_PURIFY)) and p.sum() == pytest.approx(1.0)


class _MaxRaiser(RingAgent):
    """Always takes the biggest preflop edge (to reach the tree's all-in)."""

    def _pf_probs(self, node, hole):
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        p = np.zeros(k)
        p[int(np.argmax(t.edge_amount[s0:s0 + k]))] = 1.0
        return p


@pytest.mark.parametrize("flags,capped", [({}, False), ({"pf_safe": True}, True), ({"pf_deep_cap": True}, True),
                                          ({"pf_purify": True, "pf_rank": True}, False)])
def test_pf_safe_caps_a_deep_all_in(preflop3, small_blueprint, flags, capped):
    """200bb deep, the tree's (100bb) all-in is a raise to 100bb with pf_deep_cap."""
    agents = [_MaxRaiser({3: preflop3}, small_blueprint, seed=i, search_seconds=None, search_iters=5,
                         equity_samples=20, **flags) for i in range(3)]
    rng = random.Random(3)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [4000] * 3, 0, hole, tuple(cards[6:]))
    for i, a in enumerate(agents):
        a.new_hand(i, 3, 0)
    biggest = 0
    while not s.finished and s.street == 0:
        a = agents[s.to_act].act(masked_view(s, s.to_act))
        if a.amount:
            biggest = max(biggest, a.amount)
        s.apply(a)
    assert biggest == (2000 if capped else 4000)


def test_pf_purify_alone_only_drops_rare_actions(preflop3):
    agent = RingAgent({3: preflop3}, None, seed=1, pf_purify=True)
    agent.new_hand(0, 3, 0)
    for node in _decision_nodes(preflop3, 20):
        for hole in ((0, 1), (48, 49), (12, 33)):
            raw = preflop3.strategy(node, preflop_class(*hole))
            kept = np.where(raw >= PF_PURIFY, raw, 0.0)
            np.testing.assert_allclose(agent._pf_probs(node, hole), kept / kept.sum())


def test_purify_drops_rare_actions_per_hand():
    import numpy as np

    from pokerbot.multiway.agent import purify

    s = np.array([[0.018, 0.783, 0.151, 0.048], [0.05, 0.05, 0.05, 0.05], [0.0, 0.0, 0.0, 0.0]])
    p = purify(s, 0.1)
    assert np.allclose(p[0], [0, 0.783 / 0.934, 0.151 / 0.934, 0])  # the 4.8% all-in is gone
    assert np.allclose(p[1], [1, 0, 0, 0]) and np.allclose(p[2], [1, 0, 0, 0])  # nothing kept: the top action
    assert np.allclose(p.sum(axis=1), 1)


def test_only_rare_overbets_are_dropped():
    import numpy as np

    from pokerbot.multiway.agent import drop_rare, overbets

    # hand 9 of the live match: pot 356 (us 100, them 256); edges fold, call, raise to 640, all-in 7619
    big = overbets([-1, 0, 640, 7619], [256, 100])
    assert list(big) == [False, False, False, True]
    s = np.array([[0.018, 0.783, 0.151, 0.048], [0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 1.0]])
    d = drop_rare(s, big, 0.25)
    assert np.allclose(d[0], np.array([0.018, 0.783, 0.151, 0]) / 0.952)  # the rare shove is gone
    assert np.allclose(d[1], s[1]) and np.allclose(d[2], s[2])  # frequent shoves stay


def test_overbets_are_capped_at_the_biggest_smaller_raise():
    import numpy as np

    from pokerbot.multiway.agent import cap_overbets, overbets

    amounts = [-1, 0, 640, 7619]  # fold, call, raise to 640, all-in 7619
    big = overbets(amounts, [256, 100])
    s = np.array([[0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 1.0]])
    assert np.allclose(cap_overbets(s, big, amounts), [[0.1, 0.2, 0.7, 0], [0, 0, 1, 0]])
    # no smaller raise: the call takes it, never the fold
    assert np.allclose(cap_overbets(s[:, [0, 1, 3]], big[[0, 1, 3]], [-1, 0, 7619])[1], [0, 1, 0])


def test_stations_are_read_from_the_store():
    from pokerbot.opponents.store import Estimate

    class Store:  # vpip counts by name: (voluntary hands, hands)
        counts = {"loose": (80, 100), "new": (10, 10), "tight": (25, 100)}

        def estimate(self, name, stat, street):
            assert (stat, street) == ("vpip", 0)
            k, n = self.counts.get(name, (0, 0))
            return Estimate(k, n, prior=0.3, weight=20.0)

    agent = RingAgent({}, None, station_tilt=0.5)
    agent.seat_names = ["hero", "loose", "new", "tight", None]
    assert not agent.is_station(1)  # no store yet
    agent._stations = {}
    agent.reads = Store()
    assert [agent.is_station(s) for s in range(5)] == [False, True, False, False, False]


class _Limper(RingAgent):
    """Limps whenever the blueprint offers a call (to exercise pf_no_limp)."""

    def _pf_probs(self, node, hole):
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        amts = t.edge_amount[s0:s0 + k]
        p = np.zeros(k)
        p[int(np.flatnonzero(amts == 0)[0]) if (amts == 0).any() else 0] = 1.0
        return p


@pytest.mark.parametrize("no_limp", [False, True])
def test_no_limp_opens_with_a_raise_instead(preflop3, small_blueprint, no_limp):
    agent = _Limper({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                    equity_samples=20, pf_no_limp=no_limp)
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
    agent.new_hand(s.to_act, 3, 0)  # first to act preflop: nobody has entered the pot
    a = agent.act(masked_view(s, s.to_act))
    assert (a.kind == Action.raise_to(1).kind) == no_limp
    if no_limp:
        assert agent.pf_node != 0 and not agent.pf_lost


class _ThreeBetStore:  # three_bet counts by name: (re-raises, chances)
    counts = {"maniac": (31, 100), "new": (5, 5), "tight": (5, 100)}

    def estimate(self, name, stat, street):
        from pokerbot.opponents.store import Estimate
        assert (stat, street) == ("three_bet", 0)
        k, n = self.counts.get(name, (0, 0))
        return Estimate(k, n, prior=0.05, weight=20.0)


def test_maniacs_are_read_from_the_store():
    agent = RingAgent({}, None, pf_defend=0.3)
    agent.seat_names = ["hero", "maniac", "new", "tight", None]
    assert not agent.is_maniac(1)  # no store yet
    agent._maniacs = {}
    agent.reads = _ThreeBetStore()
    assert [agent.is_maniac(s) for s in range(5)] == [False, True, False, False, False]


class _Folder(RingAgent):
    """Folds whenever the blueprint offers a fold (to exercise pf_defend)."""

    def _pf_probs(self, node, hole):
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        amts = t.edge_amount[s0:s0 + k]
        p = np.zeros(k)
        p[int(np.flatnonzero(amts == -1)[0]) if (amts == -1).any() else 0] = 1.0
        return p


@pytest.mark.parametrize("reraiser, defend, calls", [("maniac", 1.0, True), ("tight", 1.0, False),
                                                      ("maniac", 0.0, False)])
def test_defend_calls_a_maniacs_reraise(preflop3, small_blueprint, reraiser, defend, calls):
    agent = _Folder({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                    equity_samples=20, pf_defend=defend)
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
    s.apply(Action.raise_to(50))  # button opens
    s.apply(Action.raise_to(180))  # small blind re-raises
    hero = s.to_act  # big blind
    agent.new_hand(hero, 3, 0)
    agent.seat_names = ["opener", reraiser, "hero"]
    agent.reads = _ThreeBetStore()
    a = agent.act(masked_view(s, hero))
    assert (a.kind == Action.call().kind) == calls
    assert not agent.pf_lost
    assert (agent.pf_defends > 0) == (reraiser == "maniac" and defend > 0)


def test_equity_rule_sizes_and_thresholds():
    agent = RingAgent({}, None, eq_bet=1.0, eq_thin=0.05)
    assert agent.eq_bet == 1.0 and agent.eq_thin == 0.05
    assert RingAgent({}, None).eq_bet == pytest.approx(2 / 3)


def test_open_wider_first_in(preflop3, small_blueprint):
    for pf_open, raises in ((0.0, False), (1.0, True)):
        agent = _Folder({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                        equity_samples=20, pf_open=pf_open)
        rng = random.Random(4)
        cards = rng.sample(range(52), 11)
        hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
        s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
        agent.new_hand(s.to_act, 3, 0)
        a = agent.act(masked_view(s, s.to_act))
        assert (a.kind == Action.raise_to(1).kind) == raises
        assert not agent.pf_lost and (agent.pf_shifts > 0) == raises


@pytest.mark.parametrize("light3, callers, reraises", [(0.0, False, False), (1.0, False, True),
                                                        (1.0, True, False)])
def test_light_three_bet_against_a_lone_raise(preflop3, small_blueprint, light3, callers, reraises):
    agent = _Folder({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                    equity_samples=20, pf_light3=light3)
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
    s.apply(Action.raise_to(50))  # button opens
    if callers:
        s.apply(Action.call())  # small blind calls
    hero = s.to_act
    agent.new_hand(hero, 3, 0)
    a = agent.act(masked_view(s, hero))
    assert (a.kind == Action.raise_to(1).kind) == reraises
    assert not agent.pf_lost


def test_reseeding_makes_runs_independent_of_earlier_draws():
    def run(hero_seed, reseed):
        hero = RingRandomBot(hero_seed)
        field = [RingRandomBot(10 + i) for i in range(2)]
        return ring_match(hero, field, 30, seed=5, reseed=reseed).per_deal

    # Each hand's draws come from (seed, deal, rotation, seat), not from what came before.
    assert np.array_equal(run(1, True), run(2, True))
    assert not np.array_equal(run(1, False), run(2, False))


@pytest.mark.parametrize("flat3, callers, reraises", [(0.0, False, False), (1.0, False, True),
                                                       (1.0, True, False)])
def test_flat_calls_become_three_bets(preflop3, small_blueprint, flat3, callers, reraises):
    agent = _Limper({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                    equity_samples=20, pf_flat3=flat3)  # _Limper always calls when it can
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
    s.apply(Action.raise_to(50))  # button opens
    if callers:
        s.apply(Action.call())  # small blind calls
    hero = s.to_act
    agent.new_hand(hero, 3, 0)
    a = agent.act(masked_view(s, hero))
    assert (a.kind == Action.raise_to(1).kind) == reraises
    assert not agent.pf_lost


class _PfrStore:  # preflop raise counts by name: (raised hands, hands)
    counts = {"hyper": (55, 100), "new": (9, 10), "reg": (18, 100)}

    def estimate(self, name, stat, street):
        from pokerbot.opponents.store import Estimate
        if stat == "af_share":  # like the OpponentStore: no aggression factor known
            return Estimate(0, 0, prior=0.7, weight=20.0)
        assert (stat, street) == ("pfr", 0)
        k, n = self.counts.get(name, (0, 0))
        return Estimate(k, n, prior=0.2, weight=20.0)


def test_hypers_are_read_from_the_store_and_their_updates_tempered():
    agent = RingAgent({}, None, aggro_damp=0.5)
    agent.seat, agent.n = 4, 5
    agent.seat_names = ["hyper", "new", "reg", None, "hyper"]  # seat 4 is us
    agent.reads = _PfrStore()
    assert [agent.is_hyper(s) for s in range(5)] == [True, False, False, False, False]
    agent.beliefs = np.ones((5, len(HOLE_CARDS)))
    lk = np.zeros(len(HOLE_CARDS))
    lk[:10] = 1.0
    lk[10:20] = 0.25
    agent._update(0, lk)  # the hyper: tempered, nothing ruled out
    assert agent.beliefs[0, 0] == 1.0 and agent.beliefs[0, 10] == pytest.approx(0.5)
    assert agent.beliefs[0, 100] == pytest.approx(1e-3 ** 0.5)
    agent._update(2, lk)  # a regular: the plain update
    assert agent.beliefs[2, 10] == 0.25 and agent.beliefs[2, 100] == 0.0
    agent._update(4, lk)  # our own range is never tempered
    assert agent.beliefs[4, 100] == 0.0
    assert agent.damped_updates == 1


@pytest.mark.parametrize("escalate, raises", [(0.0, True), (0.9, False)])
def test_escalated_street_stops_reraising_strong_but_not_nut_hands(monkeypatch, escalate, raises):
    import pokerbot.multiway.agent as agent_mod

    monkeypatch.setattr(agent_mod, "equity", lambda *a, **k: 0.85)  # two pair: strong, not the nuts
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [20000] * 3, 0, hole, tuple(cards[6:]))
    for a in (Action.call(), Action.call(), Action.call()):  # limped to the flop, three players
        s.apply(a)
    s.apply(Action.raise_to(40))  # we bet the flop
    s.apply(Action.raise_to(160))  # the next player raises
    s.apply(Action.raise_to(600))  # the last player re-raises: back to us, facing a 3-bet
    agent = RingAgent({}, None, equity_samples=10, eq_escalate=escalate)
    agent.new_hand(s.to_act, 3, 0)
    agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
    a = agent._equity_act(masked_view(s, s.to_act))
    assert (a.kind == Action.raise_to(1).kind) == raises
    if not raises:
        assert a.kind == Action.call().kind  # 0.85 still beats the price


@pytest.mark.parametrize("commit, flop", [(0.0, ("r", "c")), (0.25, ("c", "f"))])
def test_commit_guard_folds_two_pair_to_a_deep_flop_5bet(commit, flop):
    """The live hand: A6 on A63, 450bb deep, a 3-way limped pot.  Plain equity (against
    a whole range) 4-bets the 3-bet and calls the all-in; eq_commit calls the 3-bet and
    folds to the all-in, which only sets, straights and better two pair make."""
    holes = [tuple(cards_from_str("KcKs")), tuple(cards_from_str("AcAs")), tuple(cards_from_str("Ah6d"))]
    board = tuple(cards_from_str("6cAd3s5dQs"))
    for facing, want in zip((2, 3), flop):
        s = TableState.new_hand(TableConfig(), [9000] * 3, 0, holes, board)
        while s.street == 0:
            s.apply(Action.call())
        for a in (Action.raise_to(70), Action.raise_to(330), Action.fold(), Action.raise_to(1180)):
            s.apply(a)
        if facing == 3:
            s.apply(Action.raise_to(3730))
            s.apply(Action.raise_to(8980))
        agent = RingAgent({}, None, equity_samples=2000, eq_commit=commit, seed=1)
        agent.new_hand(2, 3, 0)
        agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
        a = agent._equity_act(masked_view(s, 2))
        assert repr(a)[0] == want
        assert agent.commit_checks == (1 if commit else 0)


@pytest.mark.parametrize("opener, reraises", [("hyper", True), ("reg", False)])
def test_flat_calls_become_three_bets_only_against_hypers(preflop3, small_blueprint, opener, reraises):
    agent = _Limper({3: preflop3}, small_blueprint, seed=1, search_seconds=None, search_iters=5,
                    equity_samples=20, pf_hyper3=1.0)  # _Limper always calls when it can
    agent.reads = _PfrStore()
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, hole, tuple(cards[6:]))
    opener_seat = s.to_act
    s.apply(Action.raise_to(50))  # the button opens
    hero = s.to_act
    agent.seat_names = [opener if i == opener_seat else None for i in range(3)]
    agent.new_hand(hero, 3, 0)
    a = agent.act(masked_view(s, hero))
    assert (a.kind == Action.raise_to(1).kind) == reraises
    assert not agent.pf_lost


@pytest.mark.parametrize("eq, want", [(0.35, "f"), (0.60, "c")])
def test_equity_rule_prices_only_the_chips_our_stack_can_win(monkeypatch, eq, want):
    """An all-in for far more than we have: the part above our stack goes back to the
    bettor, so calling 980 into a 60 pot takes ~49% equity, not the ~2% of the full bet."""
    import pokerbot.multiway.agent as agent_mod

    monkeypatch.setattr(agent_mod, "equity", lambda *a, **k: eq)
    cards = random.Random(4).sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [1000, 60_000, 60_000], 0, hole, tuple(cards[6:]))
    while s.street == 0:
        s.apply(Action.call())
    s.apply(Action.raise_to(59_980))  # the small blind bets it all
    s.apply(Action.fold())
    assert s.to_act == 0 and s.to_call() == 980
    agent = RingAgent({}, None, equity_samples=10)
    agent.new_hand(0, 3, 0)
    agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
    assert repr(agent._equity_act(masked_view(s, 0)))[0] == want


def _preflop_shove(hole, stack, caller_stack=None):
    """The small blind (KK) moves all-in over our 50 open; the big blind calls short or folds."""
    holes = [tuple(cards_from_str(h)) for h in (hole, "KcKd", "7c2d")]
    s = TableState.new_hand(TableConfig(), [stack, stack, caller_stack or stack], 0, holes,
                            tuple(cards_from_str("6cAd3s5dQs")))
    s.apply(Action.raise_to(50))
    s.apply(Action.raise_to(stack))
    s.apply(Action.call() if caller_stack else Action.fold())
    return s


@pytest.mark.parametrize("hole, stack, caller, want", [
    ("AhAs", 7000, None, "c"), ("QhQs", 7000, None, "c"),
    ("Ah9h", 7000, None, "f"), ("AhTd", 7000, None, "f"), ("KhJs", 7000, None, "f"),
    ("Ah9h", 7000, 1270, "f"),  # the live hand that lost 6,791
    ("Ah9h", 2000, None, None),  # the depth the blueprint was trained at: left to it
])
def test_deep_preflop_shoves_are_called_only_by_the_strongest_hands(preflop3, hole, stack, caller, want):
    s = _preflop_shove(hole, stack, caller)
    agent = RingAgent({3: preflop3}, None, seed=1, equity_samples=2000, pf_shove_top=0.05)
    agent.new_hand(0, 3, 0)
    agent._sync(masked_view(s, 0))
    a = agent._deep_shove_act(masked_view(s, 0))
    assert (a and repr(a)[0]) == want
    if want:
        assert repr(agent.act(masked_view(s, 0)))[0] == want
    off = RingAgent({3: preflop3}, None, seed=1)
    off.new_hand(0, 3, 0)
    off._sync(masked_view(s, 0))
    assert off._deep_shove_act(masked_view(s, 0)) is None


class _Jammer(RingAgent):
    """Always takes the blueprint's all-in."""

    def _pf_probs(self, node, hole):
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        return (t.edge_amount[s0:s0 + k] >= t.stack).astype(float)


@pytest.mark.parametrize("hole, stacks, top, jams", [
    ("Kc5s", [7000, 7000, 7000], 0.1, False),
    ("AhAs", [7000, 7000, 7000], 0.1, True),
    ("Kc5s", [7000, 2000, 1800], 0.1, True),  # only 100bb at risk: left to the blueprint
    ("Kc5s", [7000, 7000, 7000], 0.0, True),  # off
])
def test_deep_preflop_all_ins_are_made_only_with_the_strongest_hands(preflop3, hole, stacks, top, jams):
    holes = [tuple(cards_from_str(h)) for h in (hole, "KhKd", "7c2d")]
    s = TableState.new_hand(TableConfig(), stacks, 0, holes, tuple(cards_from_str("6cAd3s5dQs")))
    agent = _Jammer({3: preflop3}, None, seed=1, pf_jam_top=top)
    agent.new_hand(0, 3, 0)
    a = agent.act(masked_view(s, 0))
    assert (repr(a) == repr(Action.raise_to(7000))) == jams
    if top and jams and min(stacks) == 7000:  # others know we hold a strong hand
        weak = np.asarray(preflop_rank())[COMBO_CLASS] < 0.9
        assert agent.beliefs[0][weak].sum() == 0 < agent.beliefs[0].sum()


@pytest.mark.parametrize("hole, before, top, pushes", [
    ("QhQs", [], 0.1, True),  # first in
    ("Kc5s", [], 0.1, False),
    ("QhQs", [Action.call()], 0.1, True),  # over a limp
    ("QhQs", [Action.raise_to(50)], 0.1, True),  # over one raise
    ("Kc5s", [Action.raise_to(50)], 0.1, False),
    ("QhQs", [Action.raise_to(50), Action.raise_to(150)], 0.1, False),  # a re-raise: as before
    ("QhQs", [Action.raise_to(800)], 0.1, False),  # a huge raise: as before
    ("QhQs", [Action.raise_to(2000)], 0.1, False),
    ("QhQs", [], 0.0, False),  # off
])
def test_strongest_hands_push_all_in_first_in_or_over_one_raise(preflop3, hole, before, top, pushes):
    me = len(before)
    holes = [tuple(cards_from_str(h)) for h in ("7c2d", "8c3d", "9c4d")]
    holes[me] = tuple(cards_from_str(hole))
    s = TableState.new_hand(TableConfig(), [2000] * 3, 0, holes, tuple(cards_from_str("6cAd3s5dJs")))
    for a in before:
        s.apply(a)
    agent = RingAgent({3: preflop3}, None, seed=1, equity_samples=50, pf_push_top=top)
    agent.new_hand(me, 3, 0)
    agent._sync(masked_view(s, me))
    a = agent._push_act(s.hole[me])
    assert repr(a) == (repr(Action.raise_to(2000)) if pushes else "None")
    if pushes:
        assert repr(agent.act(masked_view(s, me))) == repr(Action.raise_to(2000))


def test_strong_jams_keep_the_other_actions_in_proportion(preflop3):
    agent = RingAgent({3: preflop3}, None, seed=1, pf_jam_top=0.1)
    agent.new_hand(0, 3, 0)
    k5, aces = (preflop_class(*cards_from_str(h)) for h in ("Kc5s", "AhAs"))
    stack = preflop3.tree.stack
    got = agent._strong_jams(np.array([[0.1, 0.3, 0.6], [0.0, 0.0, 1.0], [0.1, 0.3, 0.6]]), [k5, k5, aces], [-1, 0, stack])
    np.testing.assert_allclose(got, [[0.25, 0.75, 0.0], [1.0, 0.0, 0.0], [0.1, 0.3, 0.6]])


def test_commit_guard_leaves_preflop_alone():
    """The equity rule also plays preflop once the blueprint is lost: no board to cut ranges on."""
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [9000] * 3, 0, hole, tuple(cards[6:]))
    for a in (Action.raise_to(60), Action.raise_to(240), Action.raise_to(1200)):
        s.apply(a)
    agent = RingAgent({}, None, equity_samples=50, eq_commit=0.25, seed=1)
    agent.new_hand(s.to_act, 3, 0)
    agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
    agent._equity_act(masked_view(s, s.to_act))
    assert agent.commit_checks == 0


def test_commit_guard_can_start_at_a_4bet():
    """eq_commit_from=4 leaves the flop 3-bet alone (plain equity 4-bets it) and still
    folds the 5-bet all-in (the opening bet counts as the street's first raise)."""
    holes = [tuple(cards_from_str("KcKs")), tuple(cards_from_str("AcAs")), tuple(cards_from_str("Ah6d"))]
    board = tuple(cards_from_str("6cAd3s5dQs"))
    for facing, want, checks in ((2, "r", 0), (3, "f", 1)):
        s = TableState.new_hand(TableConfig(), [9000] * 3, 0, holes, board)
        while s.street == 0:
            s.apply(Action.call())
        for a in (Action.raise_to(70), Action.raise_to(330), Action.fold(), Action.raise_to(1180)):
            s.apply(a)
        if facing == 3:
            s.apply(Action.raise_to(3730))
            s.apply(Action.raise_to(8980))
        agent = RingAgent({}, None, equity_samples=2000, eq_commit=0.1, eq_commit_from=4, seed=1)
        agent.new_hand(2, 3, 0)
        agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
        assert repr(agent._equity_act(masked_view(s, 2)))[0] == want
        assert agent.commit_checks == checks


@pytest.mark.parametrize("bluff, bets", [(0.0, False), (1.0, True)])
def test_equity_rule_bluffs_when_checked_to(monkeypatch, bluff, bets):
    import pokerbot.multiway.agent as agent_mod

    monkeypatch.setattr(agent_mod, "equity", lambda *a, **k: 0.2)  # air
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [20000] * 3, 0, hole, tuple(cards[6:]))
    for a in (Action.call(), Action.call(), Action.call()):  # limped to the flop, three players
        s.apply(a)
    s.apply(Action.call())  # checked to the next player
    agent = RingAgent({}, None, equity_samples=10, eq_bluff=bluff)
    agent.new_hand(s.to_act, 3, 0)
    agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
    a = agent._equity_act(masked_view(s, s.to_act))
    assert (a.kind == Action.raise_to(1).kind) == bets


class _WtsdStore:  # showdowns per flop seen by name: (showdowns, flops)
    counts = {"folder": (12, 80), "caller": (40, 80), "new": (1, 5)}

    def estimate(self, name, stat, street):
        from pokerbot.opponents.store import Estimate
        assert (stat, street) == ("wtsd", -1)
        k, n = self.counts.get(name, (0, 0))
        return Estimate(k, n, prior=0.3, weight=20.0)


def test_folders_are_read_from_showdown_rates():
    agent = RingAgent({}, None, read_bluff=0.5)
    agent.seat, agent.n = 3, 4
    agent.seat_names = ["folder", "caller", "new", "folder"]  # seat 3 is us
    agent.reads = _WtsdStore()
    assert [agent.is_folder(s) for s in range(4)] == [True, False, False, False]


@pytest.mark.parametrize("names, bets", [(["folder", "folder", None], True), (["folder", "caller", None], False)])
def test_equity_rule_bluffs_only_when_every_opponent_folds_a_lot(monkeypatch, names, bets):
    import pokerbot.multiway.agent as agent_mod

    monkeypatch.setattr(agent_mod, "equity", lambda *a, **k: 0.2)  # air
    rng = random.Random(4)
    cards = rng.sample(range(52), 11)
    hole = [tuple(cards[i:i + 2]) for i in (0, 2, 4)]
    s = TableState.new_hand(TableConfig(), [20000] * 3, 0, hole, tuple(cards[6:]))
    for a in (Action.call(), Action.call(), Action.call()):  # limped to the flop, three players
        s.apply(a)
    s.apply(Action.call())  # checked to the next player
    me = s.to_act
    agent = RingAgent({}, None, equity_samples=10, read_bluff=1.0)
    agent.seat_names = [None] * 3
    for seat, name in zip([i for i in range(3) if i != me], names):
        agent.seat_names[seat] = name
    agent.reads = _WtsdStore()
    agent.new_hand(me, 3, 0)
    agent.real, agent.beliefs = s.clone(), np.ones((3, len(HOLE_CARDS)))
    a = agent._equity_act(masked_view(s, me))
    assert (a.kind == Action.raise_to(1).kind) == bets
    assert agent.read_bluffs == (1 if bets else 0)


def test_heads_up_read_bluff_moves_check_mass_to_the_smallest_bet():
    from types import SimpleNamespace

    rng = random.Random(4)
    cards = rng.sample(range(52), 9)
    s = TableState.new_hand(TableConfig(), [20000] * 2, 0, [tuple(cards[:2]), tuple(cards[2:4])], tuple(cards[4:]))
    s.apply(Action.call())
    s.apply(Action.call())  # on the flop, the big blind (seat 1) first to act
    agent = RingAgent({}, None, read_bluff=0.5)
    agent.seat_names = ["folder", None]
    agent.reads = _WtsdStore()
    agent.new_hand(1, 2, 0)
    agent.real = s.clone()
    tree = SimpleNamespace(child_start=np.array([0]), num_children=np.array([3]),
                           edge_amount=np.array([0, 900, 300]))  # check, a big bet, a small bet
    strat = np.tile([0.8, 0.1, 0.1], (len(HOLE_CARDS), 1))
    out = agent._read_bluff_hu(strat, tree, 0)
    assert np.allclose(out[0], [0.4, 0.1, 0.5]) and np.allclose(out.sum(axis=1), 1.0)
    agent.seat_names = ["caller", None]
    agent._folders = {}
    assert np.allclose(agent._read_bluff_hu(strat, tree, 0), strat)  # not against a caller
