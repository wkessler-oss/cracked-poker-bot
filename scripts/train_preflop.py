"""Train preflop blueprints for 2-6 player tables (100bb by default).

    python scripts/train_preflop.py --players 6 --iterations 1000000000
    python scripts/train_preflop.py --players 2,3,4,5,6 --iterations 200000000

Resumes from checkpoints/preflop/n{N}_{S}bb.npz.  After training it prints
how often each position raises first in (fold-to-you spots), a quick check
against familiar ranges (roughly 15-20% under the gun, 40-50% on the button
in 6-max).
"""
import argparse
from pathlib import Path

import numpy as np

from pokerbot.abstraction.isomorphism import NUM_HOLES
from pokerbot.abstraction.equity import HOLE_CARDS
from pokerbot.abstraction.isomorphism import preflop_class
from pokerbot.multiway.preflop import DECISION, PreflopBlueprint, PreflopConfig

COMBOS = np.bincount([preflop_class(int(a), int(b)) for a, b in HOLE_CARDS], minlength=169)


def first_in_report(bp: PreflopBlueprint) -> str:
    """Raise-first-in frequency (combo weighted) per position."""
    t = bp.tree
    names = {6: ["UTG", "HJ", "CO", "BTN", "SB"], 5: ["HJ", "CO", "BTN", "SB"],
             4: ["CO", "BTN", "SB"], 3: ["BTN", "SB"], 2: ["SB"]}[t.n]
    out, node = [], 0
    for name in names:
        s, k = int(t.child_start[node]), int(t.num_children[node])
        table = bp.strategy_table(node)
        amounts = t.edge_amount[s : s + k]
        raise_p = table[:, amounts > 0].sum(axis=1)
        out.append(f"{name} {100 * (raise_p * COMBOS).sum() / NUM_HOLES:.0f}%")
        fold = int(np.flatnonzero(amounts == -1)[0])
        node = int(t.child[s + fold])  # everyone folds to the next position
        if t.kind[node] != DECISION:
            break
    return "raise first in: " + "  ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default="6")
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--stack-bb", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=50_000_000, help="iterations between checkpoints")
    ap.add_argument("--out", default="checkpoints/preflop")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for n in (int(x) for x in a.players.split(",")):
        path = Path(a.out) / f"n{n}_{a.stack_bb}bb.npz"
        bp = PreflopBlueprint.load(path) if path.exists() else PreflopBlueprint.create(
            PreflopConfig(n=n, stack_bb=a.stack_bb))
        print(f"n={n}: {bp.tree.stats()}, starting at {bp.iterations:,} iterations", flush=True)
        while bp.iterations < a.iterations:
            bp.train(min(a.chunk, a.iterations - bp.iterations), seed=a.seed,
                     log=lambda m: print("  " + m, flush=True))
            bp.save(path)
            print("  " + first_in_report(bp), flush=True)


if __name__ == "__main__":
    main()
