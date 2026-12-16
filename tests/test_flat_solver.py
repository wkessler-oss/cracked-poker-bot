import json

import numpy as np
import pytest

from pokerbot.abstraction.betting_tree import PRESETS, build_tree
from pokerbot.cfr.exploitability import exploitability
from pokerbot.cfr.games import Leduc
from pokerbot.eval.match import BlueprintPolicy, CallPolicy, UniformPolicy, duplicate_match
from pokerbot.solver.blueprint import Blueprint, TrainConfig
from pokerbot.solver.leduc import build_leduc_tree, solve_leduc


def test_leduc_tree_shape():
    tree, node_of = build_leduc_tree()
    assert (tree.kind == 0).sum() == 36  # 6 betting states x (1 + 5 continuations)
    assert tree.num_nodes == len(node_of)


def test_fast_solver_converges_on_leduc():
    # Same update rules as the reference solver, compiled: exact exploitability.
    assert exploitability(Leduc(), solve_leduc(20_000, seed=0)) < 0.1
    assert exploitability(Leduc(), solve_leduc(300_000, seed=0)) < 0.025


def _bp(fake_cards, **kw):
    cfg = TrainConfig(abstraction="tiny", batch=500, discount_every=1000, lcfr_until=5000,
                      prune_after=10**9, **kw)
    return Blueprint.create(cfg, fake_cards)


def test_serial_training_is_deterministic(fake_cards):
    a, b = _bp(fake_cards), _bp(fake_cards)
    for bp in (a, b):
        bp.train(iterations=3000, parallel=False, log=lambda m: None)
    assert np.array_equal(a.regret, b.regret) and np.array_equal(a.ssum, b.ssum)
    assert np.abs(a.regret).sum() > 0


def test_parallel_training_runs(fake_cards):
    bp = _bp(fake_cards)
    bp.train(iterations=4000, parallel=True, log=lambda m: None)
    assert bp.iterations == 4000 and np.isfinite(bp.regret).all()


def test_checkpoint_roundtrip_and_mismatch(fake_cards, tmp_path):
    bp = _bp(fake_cards)
    bp.train(iterations=1500, parallel=False, checkpoint_dir=tmp_path, log=lambda m: None)
    path = Blueprint.latest(tmp_path)
    loaded = Blueprint.load(path, fake_cards)
    assert loaded.iterations == 1500 and np.array_equal(loaded.regret, bp.regret)
    # resuming continues from the saved state
    loaded.train(iterations=500, parallel=False, log=lambda m: None)
    assert loaded.iterations == 2000
    # a checkpoint whose recorded tree differs from what its config builds is refused
    z = dict(np.load(path))
    meta = json.loads(str(z["meta"]))
    meta["fingerprint"]["nodes"] += 1
    np.savez(tmp_path / "bad.npz", regret=z["regret"], ssum=z["ssum"], meta=json.dumps(meta))
    with pytest.raises(ValueError, match="does not match"):
        Blueprint.load(tmp_path / "bad.npz", fake_cards)


def test_strategy_is_a_distribution(fake_cards):
    bp = _bp(fake_cards)
    bp.train(iterations=2000, parallel=False, log=lambda m: None)
    for node in bp.tree.decision_nodes()[:50]:
        p = bp.strategy(int(node), 0)
        assert p.shape == (bp.tree.num_children[node],) and p.sum() == pytest.approx(1.0)


def test_duplicate_match_identical_deterministic_policies_is_zero():
    tree = build_tree(PRESETS["small"])
    r = duplicate_match(tree, CallPolicy(), CallPolicy(), pairs=200)
    assert r.mbb_per_hand == 0.0 and r.ci95 == 0.0


def test_matches_drive_the_engine_through_every_kind_of_node(fake_cards):
    # Uniform play explores raises, all-ins and folds; play_hand asserts the
    # tree and the rules engine agree at every step.
    tree = build_tree(PRESETS["medium"])
    r = duplicate_match(tree, UniformPolicy(), CallPolicy(), pairs=300, seed=1)
    assert np.isfinite(r.mbb_per_hand)
