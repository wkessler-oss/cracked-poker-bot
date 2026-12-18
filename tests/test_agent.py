import random

import numpy as np
import pytest

from pokerbot.agent.blueprint_agent import BlueprintAgent, real_action, translate_action
from pokerbot.agent.translation import pseudo_harmonic, translate_raise
from pokerbot.eval.arena import Agent, duplicate_match, masked_view, play_hand
from pokerbot.eval.bots import AllInBot, CallBot, MinRaiseBot, PotFractionBot, RandomBot
from pokerbot.game import Action, ActionType, Deal, HUNLState
from pokerbot.solver.blueprint import Blueprint, TrainConfig


# ------------------------------------------------------------ translation
def test_pseudo_harmonic_endpoints_and_monotone():
    a, b = 0.5, 1.0
    assert pseudo_harmonic(a, a, b) == 1.0
    assert pseudo_harmonic(b, a, b) == 0.0
    xs = np.linspace(a, b, 21)
    p = [pseudo_harmonic(x, a, b) for x in xs]
    assert all(p[i] > p[i + 1] for i in range(len(p) - 1))
    # Ganzfried & Sandholm: the midpoint is mapped down more often than linear interpolation
    assert pseudo_harmonic(0.75, a, b) == pytest.approx((0.25 * 1.5) / (0.5 * 1.75))


def test_translate_raise_exact_and_out_of_range():
    rng = random.Random(0)
    sizes = [0.33, 0.75, 1.25, 30.0]
    for i, s in enumerate(sizes):
        assert translate_raise(s, sizes, rng) == i
    assert translate_raise(0.1, sizes, rng) == 0
    assert translate_raise(99.0, sizes, rng) == 3
    picks = [translate_raise(0.5, sizes, rng) for _ in range(2000)]
    assert set(picks) == {0, 1}
    assert np.mean([p == 0 for p in picks]) == pytest.approx(pseudo_harmonic(0.5, 0.33, 0.75), abs=0.04)


# ------------------------------------------------------------ arena
class _Recorder(Agent):
    def __init__(self, inner):
        self.inner, self.views = inner, []

    def new_hand(self, seat, button):
        self.seat = seat
        self.inner.new_hand(seat, button)

    def act(self, view):
        self.views.append(view)
        return self.inner.act(view)


def test_masked_view_hides_opponent_and_future_board():
    deal = Deal.sample(random.Random(1))
    rec = _Recorder(CallBot())
    play_hand(deal, (rec, CallBot()))
    for v in rec.views:
        assert v.cards.hole[0] == deal.hole[0] and v.cards.hole[1] == (-1, -1)
        assert v.board == deal.board[: len(v.board)]
        assert all(c == -1 for c in v.cards.board[len(v.board):])
    assert len(rec.views) == 4  # one decision per street


def test_duplicate_match_is_zero_sum_for_identical_bots():
    r = duplicate_match(CallBot(), CallBot(), 50, seed=0)
    assert r.result.mbb_per_hand == 0.0  # same strategy, both seats of every deal


# ------------------------------------------------------------ agent
@pytest.fixture(scope="module")
def bp(small_blueprint):
    return small_blueprint


class _AbstractOnly(Agent):
    """Asserts every action it sees from ``inner`` is an abstract-tree action."""

    def __init__(self, agent):
        self.agent = agent

    def new_hand(self, seat, button):
        self.agent.new_hand(seat, button)

    def act(self, view):
        self.agent._sync(view)  # catch up on the opponent's actions first
        node = self.agent.node
        a = self.agent.act(view)
        t = self.agent.tree
        s, k = t.child_start[node], t.num_children[node]
        amounts = set(int(x) for x in t.edge_amount[s : s + k])
        amt = -1 if a.kind == ActionType.FOLD else (0 if a.kind == ActionType.CALL else a.amount)
        assert amt in amounts
        return a


def test_agent_in_tree_self_play_never_translates(bp):
    a, b = BlueprintAgent(bp, seed=1), BlueprintAgent(bp, seed=2)
    duplicate_match(_AbstractOnly(a), _AbstractOnly(b), 200, seed=3)
    assert a.desyncs == b.desyncs == 0
    assert a.translated == b.translated == 0


@pytest.mark.parametrize("opp", [CallBot(), AllInBot(), PotFractionBot(0.6), PotFractionBot(3.0),
                                 MinRaiseBot(), RandomBot(5)], ids=lambda o: o.name)
def test_agent_plays_legal_actions_against_off_tree_bots(bp, opp):
    agent = BlueprintAgent(bp, seed=7)
    duplicate_match(agent, opp, 100, seed=11)  # the engine raises on any illegal action
    assert agent.hands == 200
    assert agent.desyncs <= agent.hands // 4


def test_translate_and_real_action_roundtrip(bp):
    """Every abstract edge at the root, expressed in the real game, maps back to itself."""
    tree = bp.tree
    real = HUNLState.new_hand(tree.config, Deal.sample(random.Random(0)), 0)
    rng = random.Random(0)
    for e in range(int(tree.num_children[0])):
        a = real_action(tree, 0, e, real)
        assert real.is_legal(a)
        assert translate_action(tree, 0, real, a, rng) == e


def test_off_tree_raise_is_scaled_into_the_real_pot(bp):
    """After an off-tree open, the agent's raise keeps its abstract pot fraction."""
    tree = bp.tree
    real = HUNLState.new_hand(tree.config, Deal.sample(random.Random(0)), 0)
    real.apply(Action.raise_to(330))  # off-tree open (tree has 0.75 / 1.5 pot sizes)
    e = translate_action(tree, 0, real, real.history[0][-1], random.Random(0))
    node = int(tree.child[tree.child_start[0] + e])
    s, k = int(tree.child_start[node]), int(tree.num_children[node])
    raises = [i for i in range(k) if 0 < tree.edge_amount[s + i] < tree.config.stack]
    act = real_action(tree, node, raises[0], real)
    c = tree.committed[node]
    f_abs = (tree.edge_amount[s + raises[0]] - max(c)) / (sum(c) + max(c) - min(c))
    f_real = (act.amount - max(real.committed)) / (real.pot + real.to_call())
    assert f_real == pytest.approx(f_abs, abs=0.01)


def test_search_agent_respects_time_budget(bp):
    agent = BlueprintAgent(bp, seed=1, search_iters=10_000, search_seconds=0.2)
    agent.warmup()
    duplicate_match(agent, RandomBot(2), 15, seed=4)
    assert agent.solves > 0
    assert agent.max_decision_seconds < 0.2  # a hard limit


def test_search_agent_in_tree_self_play(bp):
    a = BlueprintAgent(bp, seed=1, search_iters=30)
    b = BlueprintAgent(bp, seed=2)
    duplicate_match(a, b, 30, seed=5)
    assert a.solves > 0 and a.desyncs == 0


def test_flop_turn_search_agent_plays_legal_hands(bp):
    agent = BlueprintAgent(bp, seed=3, search_iters=6, search_streets=(1, 2, 3), flop_search="always")
    for opp in (PotFractionBot(3.0), RandomBot(4), MinRaiseBot()):
        duplicate_match(agent, opp, 6, seed=6)  # illegal actions would raise
    assert agent.solves_by_street[1] > 0 and agent.solves_by_street[2] > 0


def test_flop_search_only_off_tree(bp):
    a = BlueprintAgent(bp, seed=1, search_iters=6, search_streets=(1, 2, 3))
    duplicate_match(a, BlueprintAgent(bp, seed=2), 10, seed=7)
    assert a.solves_by_street[1] == 0 and a.solves_by_street[2] > 0  # opponent stays in the tree
    duplicate_match(a, PotFractionBot(3.0), 10, seed=7)
    assert a.solves_by_street[1] > 0  # a 3x-pot flop bet is far from every blueprint size
    assert a.fallbacks == 0


def test_turn_search_respects_time_budget(bp):
    agent = BlueprintAgent(bp, seed=1, search_iters=10_000, search_seconds=0.2,
                           search_streets=(2, 3))
    agent.warmup()
    duplicate_match(agent, RandomBot(2), 10, seed=4)
    assert agent.solves_by_street[2] > 0
    assert agent.max_decision_seconds < 0.2


def test_paired_difference_of_identical_matches_is_zero():
    from pokerbot.eval.arena import paired_difference
    a = duplicate_match(CallBot(), MinRaiseBot(), 20, seed=3)
    b = duplicate_match(CallBot(), MinRaiseBot(), 20, seed=3)
    d = paired_difference(a, b)
    assert d.mbb_per_hand == 0 and d.ci95 == 0


def test_flop_search_hard_time_limit(bp):
    agent = BlueprintAgent(bp, seed=5, search_iters=10_000, search_seconds=0.15,
                           search_streets=(1, 2, 3), flop_search="always")
    agent.warmup()
    duplicate_match(agent, RandomBot(6), 8, seed=8)
    assert agent.solves_by_street[1] > 0 and agent.timeouts == 0
    assert agent.max_decision_seconds < 0.15


def test_time_limit_too_small_for_any_iteration_checks_or_calls(bp):
    agent = BlueprintAgent(bp, seed=5, search_iters=100, search_seconds=0.01, search_streets=(2, 3))
    agent.warmup()
    duplicate_match(agent, CallBot(), 5, seed=9)  # still legal
    assert agent.timeouts > 0 and agent.solve_iterations == 0
