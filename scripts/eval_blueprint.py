"""Stage 1 measurements for a trained blueprint.

    python scripts/eval_blueprint.py --dir checkpoints/small200 --pairs 20000

1. Preflop sanity: small-blind opening strategy by hand class.
2. Duplicate matches (mbb/hand, 95% CI) against in-abstraction baselines:
   call-station, uniform-random, and the earliest kept checkpoint.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from pokerbot.abstraction.buckets import CardAbstraction
from pokerbot.abstraction.isomorphism import preflop_class
from pokerbot.cards import RANKS
from pokerbot.eval.match import BlueprintPolicy, CallPolicy, UniformPolicy, duplicate_match
from pokerbot.solver.blueprint import Blueprint


def class_name(c: int) -> str:
    if c < 13:
        return RANKS[c] * 2
    suited = c < 91
    tri = c - (13 if suited else 91)
    hi = int((1 + np.sqrt(1 + 8 * tri)) // 2)
    while hi * (hi - 1) // 2 > tri:
        hi -= 1
    lo = tri - hi * (hi - 1) // 2
    return RANKS[hi] + RANKS[lo] + ("s" if suited else "o")


def preflop_report(bp: Blueprint) -> None:
    tree = bp.tree
    s, k = tree.child_start[0], tree.num_children[0]
    labels = []
    for amt in tree.edge_amount[s : s + k]:
        labels.append({-1: "fold", 0: "limp"}.get(int(amt), f"r{amt / 100:g}bb"))
    combos = np.array([6] * 13 + [4] * 78 + [12] * 78, float)
    strat = np.array([bp.strategy(0, c) for c in range(169)])
    agg = (strat * combos[:, None]).sum(0) / combos.sum()
    print("  SB first action, all hands: " + "  ".join(f"{l} {p:5.1%}" for l, p in zip(labels, agg)))
    for c in (preflop_class(48, 49), preflop_class(44, 45), preflop_class(48, 44), preflop_class(32, 28),
              preflop_class(20, 1), preflop_class(4, 1)):
        print(f"    {class_name(c):4s} " + "  ".join(f"{l} {p:5.1%}" for l, p in zip(labels, strat[c])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pairs", type=int, default=20000)
    a = ap.parse_args()
    files = sorted(f for f in __import__("pathlib").Path(a.dir).glob("blueprint_*.npz")
                   if not f.name.endswith(".tmp.npz"))
    first = Blueprint.load(files[0])
    cards = first.cards
    last = Blueprint.load(files[-1], cards)
    print(f"latest: {last.iterations:,} iterations ({last.seconds:.0f}s);"
          f" earliest kept: {first.iterations:,}")
    print("\n1. preflop sanity (latest)")
    preflop_report(last)

    print(f"\n2. duplicate matches, latest blueprint as player A ({a.pairs:,} pairs each)")
    me = BlueprintPolicy(last)
    for name, opp in (("call-station", CallPolicy()), ("uniform-random", UniformPolicy()),
                      (f"blueprint @ {first.iterations:,} it", BlueprintPolicy(first))):
        t = time.time()
        r = duplicate_match(last.tree, me, opp, pairs=a.pairs, seed=7)
        print(f"  vs {name:28s} {r}   [{time.time() - t:.0f}s]")


if __name__ == "__main__":
    main()
