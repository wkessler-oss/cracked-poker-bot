import numpy as np
import pytest

from pokerbot.abstraction.buckets import BucketConfig, CardAbstraction
from pokerbot.abstraction.isomorphism import BINOM


@pytest.fixture(scope="session")
def fake_cards():
    """A tiny, valid card abstraction: every board maps to canonical id 0 and
    buckets are a fixed random function of the hole.  Fast to build, so the
    solver can be tested without the 3-minute real build."""
    rng = np.random.default_rng(0)
    canon = tuple(np.zeros(BINOM[52, k], np.int32) for k in (3, 4, 5))
    perm = tuple(np.zeros(BINOM[52, k], np.int8) for k in (3, 4, 5))
    table = tuple(rng.integers(0, 8, (1, 1326)).astype(np.uint16) for _ in range(3))
    return CardAbstraction(BucketConfig(8, 8, 8), canon, perm, table)


@pytest.fixture(scope="session")
def small_blueprint(fake_cards):
    """A briefly trained 'small'-abstraction blueprint on the fake card abstraction."""
    from pokerbot.solver.blueprint import Blueprint, TrainConfig

    b = Blueprint.create(TrainConfig(abstraction="small", batch=2000, discount_every=10_000,
                                     lcfr_until=100_000, prune_after=10**9, seed=1), fake_cards)
    b.train(iterations=100_000, parallel=False, log=lambda m: None)
    return b
