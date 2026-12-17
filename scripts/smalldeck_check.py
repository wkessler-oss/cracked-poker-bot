"""Solver correctness check: exact exploitability on small-deck hold'em.

Trains the 10-card, lossless (perfect-recall) test game with the production
solver and a production-like schedule scaled to --iterations, measuring exact
exploitability (mbb/hand) at log-spaced points.  In a perfect-recall game CFR
must drive the average strategy's exploitability towards zero; if it does
not, the solver has a bug.

    python scripts/smalldeck_check.py --iterations 50000000              # parallel, pruning
    python scripts/smalldeck_check.py --iterations 10000000 --serial --no-prune

Schedule, as fractions of --iterations (the medium/500 run used the same
proportions: discount every 1/55, linear CFR until 0.72, prune from 0.36).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from pokerbot.eval.smalldeck import SmallDeckGame
from pokerbot.solver.blueprint import Blueprint, TrainConfig

DECK = "TsJsQsKsAsThJhQhKhAh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50_000_000)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--evals", type=int, default=8, help="log-spaced evaluation points")
    ap.add_argument("--prune-threshold", type=float, default=-3e8,
                    help="raise it (e.g. -1e6) to make pruning actually fire in this small game")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    T = a.iterations
    cfg = TrainConfig(abstraction="micro", deck=DECK, batch=20_000, seed=a.seed,
                      discount_every=max(T // 55, 1), lcfr_until=int(0.72 * T),
                      prune_after=10**15 if a.no_prune else int(0.36 * T),
                      prune_threshold=a.prune_threshold, regret_floor=a.prune_threshold * 1.03)
    bp = Blueprint.create(cfg)
    game = None
    points = sorted({int(x) for x in np.geomspace(T / 2 ** (a.evals - 1), T, a.evals)})
    print(f"micro tree, deck {DECK}, {'serial' if a.serial else 'parallel'}, "
          f"pruning {'off' if a.no_prune else f'from {cfg.prune_after:,}'}; tables {bp.memory_bytes / 1e6:.0f} MB")
    print(f"{'iterations':>14s} {'avg-strategy':>14s} {'current':>12s}   mbb/hand  "
          f"{'regret<thr':>10s} {'train s':>8s}")
    for target in points:
        bp.train(iterations=target - bp.iterations, parallel=not a.serial, log=lambda m: None)
        if game is None:
            game = SmallDeckGame(bp)
        avg = game.exploitability(average=True)["mbb"]
        cur = game.exploitability(average=False)["mbb"]
        below = float((bp.regret < cfg.prune_threshold).mean())
        print(f"{bp.iterations:>14,d} {avg:>14.1f} {cur:>12.1f}             {below:>10.4f} {bp.seconds:>8.0f}",
              flush=True)


if __name__ == "__main__":
    main()
