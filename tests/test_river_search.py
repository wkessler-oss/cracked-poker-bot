import numpy as np
import pytest

from pokerbot.abstraction.betting_tree import DECISION, PRESETS, build_tree
from pokerbot.eval.lbr import run_lbr, run_lbr_with_search
from pokerbot.search.river_pack import pack_river_subgames, river_roots
from pokerbot.solver.blueprint import Blueprint, TrainConfig


def test_pack_maps_every_river_root_to_a_matching_subgame():
    tree = build_tree(PRESETS["small"])
    pack = pack_river_subgames(tree)
    roots = river_roots(tree)
    assert len(roots) > 0 and (tree.street[roots] == 3).all()
    for r in roots:
        s = pack.sub_of[r]
        assert s >= 0 and pack.kind[s] == DECISION and pack.player[s] == 1
        assert tuple(pack.committed[s]) == tuple(tree.committed[r])
        assert pack.slots_of_root[s] > 0
    assert (pack.sub_of >= 0).sum() == len(roots)
    # fold and check/call are always blueprint actions too
    assert pack.edge_mark[pack.edge_amount <= 0].all()


@pytest.fixture(scope="module")
def trained(fake_cards):
    bp = Blueprint.create(TrainConfig(abstraction="small", batch=2000, discount_every=10_000,
                                      lcfr_until=100_000, prune_after=10**9), fake_cards)
    bp.train(iterations=100_000, parallel=False, log=lambda m: None)
    return bp


def test_paired_runner_reproduces_plain_lbr_exactly(trained):
    # Serial, same seed: the river is evaluated by expectation (no random
    # draws), so the blueprint column must equal a plain LBR run bit for bit.
    plain, _ = run_lbr(trained, 150, parallel=False, seed=5, flop_samples=30)
    paired = run_lbr_with_search(trained, 150, search_iters=20, parallel=False, seed=5, flop_samples=30)
    assert paired["blueprint"].mbb_per_hand == plain.mbb_per_hand
    assert np.isfinite(paired["search"].mbb_per_hand)


def test_river_search_repairs_a_uniform_random_river(fake_cards):
    uniform = Blueprint.create(TrainConfig(abstraction="small"), fake_cards)  # zero regrets
    r = run_lbr_with_search(uniform, 400, search_iters=60, flop_samples=30, seed=1)
    assert r["delta"].mbb_per_hand + r["delta"].ci95 < 0, r
