"""Opponent models in belief updates (step 3)."""
import asyncio
import random
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from pokerbot.game import Action
from pokerbot.multiway.agent import COMBO_CLASS, RingAgent
from pokerbot.multiway.arena import masked_view, ring_match
from pokerbot.multiway.preflop import PreflopBlueprint, PreflopConfig
from pokerbot.multiway.strength import preflop_rank
from pokerbot.multiway.table import TableConfig, TableState
from pokerbot.multiway.templates import TemplateBot
from pokerbot.opponents.features import hand_features
from pokerbot.opponents.model import PreflopModel, StoreFeeder, ranked_likelihood
from pokerbot.opponents.store import OpponentStore

sys.path.insert(0, str(Path(__file__).parent))
from test_opponents import _play, _rec  # noqa: E402

RANK = np.asarray(preflop_rank())
STRONG = np.argsort(-RANK)
COMBOS = np.bincount(COMBO_CLASS, minlength=169).astype(float)


def test_ranked_likelihood_partitions_a_range():
    freq = {"raise": 0.1, "call": 0.2, "fold": 0.7}
    lk = {k: ranked_likelihood(COMBOS, STRONG, freq, k, blur=0.0) for k in freq}
    total = sum(lk.values())
    np.testing.assert_allclose(total, 1.0, atol=2e-3)  # up to the 1e-3 floor
    for k, f in freq.items():  # the range-weighted share of each action is its rate
        assert COMBOS @ lk[k] / COMBOS.sum() == pytest.approx(f, abs=3e-3)
    assert lk["raise"][12] == pytest.approx(1.0)  # aces raise
    assert lk["fold"][91 + 10] == pytest.approx(1.0)  # 72o folds
    blurred = ranked_likelihood(COMBOS, STRONG, freq, "raise", blur=0.2)
    assert blurred[91 + 10] == pytest.approx(0.2 * 0.1)  # some bluff raises remain


def test_ranked_likelihood_is_relative_to_the_current_range():
    """A 10% raise rate inside a range of only the top 20% means the top 2% of hands."""
    top20 = np.where(RANK >= 0.8, COMBOS, 0.0)
    lk = ranked_likelihood(top20, STRONG, {"raise": 0.1, "call": 0.5, "fold": 0.4}, "raise", 0.0)
    assert lk[12] == pytest.approx(1.0)
    assert lk[np.argmin(np.where(RANK >= 0.8, RANK, 2))] < 0.01  # the weakest hand of the range


def test_spot_stats_are_counted():
    # BTN raises first in, SB calls, BB 3-bets, BTN calls.
    r = _rec([{"street": 0, "seat": 0, "action": "raise", "to_call": 20, "frac": 1.0, "raise_index": 0},
              {"street": 0, "seat": 1, "action": "call", "to_call": 50, "raise_index": 1},
              {"street": 0, "seat": 2, "action": "raise", "to_call": 40, "frac": 1.0, "raise_index": 1},
              {"street": 0, "seat": 0, "action": "call", "to_call": 120, "raise_index": 2},
              {"street": 0, "seat": 1, "action": "fold", "to_call": 120, "raise_index": 2}])
    f = hand_features(r)
    assert f["a"].counts[("pf_unopened_raise", 0)] == [1, 1]
    assert f["b"].counts[("pf_raised_call", 0)] == [1, 1]
    assert f["c"].counts[("pf_raised_raise", 0)] == [1, 1]
    assert f["a"].counts[("pf_reraised_call", 0)] == [1, 1]
    assert f["b"].counts[("pf_reraised_raise", 0)] == [1, 0]


def test_weight_grows_with_data_and_is_capped():
    m = PreflopModel(OpponentStore())
    assert m.weight(0) == 0
    assert m.weight(30) == pytest.approx(0.5)
    assert m.weight(10_000) == pytest.approx(0.8)


@pytest.fixture(scope="module")
def preflop3():
    b = PreflopBlueprint.create(PreflopConfig(n=3, batch=20_000, chunks=4, discount_every=100_000,
                                              lcfr_until=400_000))
    b.train(200_000, seed=5, log=lambda m: None)
    return b


def _open_raise_beliefs(preflop3, models):
    """Our beliefs about a rock that opened from the button (3-handed)."""
    agent = RingAgent({3: preflop3}, None, seed=1, models=models)
    agent.seat_names = ["rock", "x", "hero"]
    rng = random.Random(2)
    cards = rng.sample(range(52), 11)
    s = TableState.new_hand(TableConfig(10, 20), [2000] * 3, 0, [tuple(cards[i:i + 2]) for i in (0, 2, 4)],
                            tuple(cards[6:]))
    agent.new_hand(2, 3, 0)
    s.apply(Action.raise_to(50))  # button (the rock) opens
    s.apply(Action.fold())  # small blind folds
    agent._sync(masked_view(s, 2))
    b = agent.beliefs[0] / agent.beliefs[0].sum()
    return b[RANK[COMBO_CLASS] >= 0.9].sum(), agent.model_updates


def test_a_known_rock_opening_means_a_stronger_range(preflop3):
    store = OpponentStore(exclude={"hero"})
    names = ["rock", "rock2", "station"]
    store.add_records(_play([TemplateBot("rock", seed=1), TemplateBot("rock", seed=2),
                             TemplateBot("calling_station", seed=3)], names, 300, seed=4))
    plain, n0 = _open_raise_beliefs(preflop3, None)
    modeled, n1 = _open_raise_beliefs(preflop3, PreflopModel(store))
    assert n0 == 0 and n1 >= 1
    assert modeled > plain + 0.1  # much more of the range in the top 10% of hands


def test_arena_feeds_the_store_and_agents_learn_names(preflop3, small_blueprint):
    store = OpponentStore(exclude={"hero"})
    agent = RingAgent({3: preflop3}, small_blueprint, seed=3, models=PreflopModel(store), name="hero",
                      search_seconds=None, search_iters=5, equity_samples=20)
    field = [TemplateBot("rock", seed=1), TemplateBot("gambler", seed=2)]
    ring_match(agent, field, deals=10, seed=5, observer=StoreFeeder(store))
    assert dict(store.names()) == {"rock": 30, "gambler": 30}
    assert sorted(agent.seat_names) == ["gambler", "hero", "rock"]
    assert agent.model_updates > 0


def test_store_reads_from_another_thread():
    store = OpponentStore()
    out = []
    t = threading.Thread(target=lambda: out.append(store.estimate("x", "vpip", 0)))
    t.start()
    t.join()
    assert out and out[0].opportunities == 0


def test_session_tells_the_agent_the_names():
    from test_openpoker import Recorder, _direct, _field
    from pokerbot.openpoker.mock import MockTable
    from pokerbot.openpoker.session import Session

    agent = Recorder(3)
    table = MockTable(_field([0, 1, 3], seed=2), 2, seed=21)
    asyncio.run(_direct(Session(agent), table, 5))
    assert agent.seat_names is not None and len(agent.seat_names) == 4
    assert all(isinstance(n, str) for n in agent.seat_names)
