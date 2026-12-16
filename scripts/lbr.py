"""Local-best-response exploitability (lower bound) of blueprint checkpoints.

    python scripts/lbr.py checkpoints/small200 --pairs 100000          # newest only
    python scripts/lbr.py checkpoints/small200 --all --pairs 100000    # every checkpoint

Cost: ~590 deal pairs/s on 10 threads for the 'small' tree (100k pairs ~3 min).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pokerbot.eval.lbr import run_lbr
from pokerbot.solver.blueprint import Blueprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="checkpoint file or directory")
    ap.add_argument("--all", action="store_true", help="every checkpoint in the directory")
    ap.add_argument("--pairs", type=int, default=100_000)
    ap.add_argument("--flop-samples", type=int, default=200)
    a = ap.parse_args()
    if a.path.is_dir():
        files = sorted(f for f in a.path.glob("blueprint_*.npz") if not f.name.endswith(".tmp.npz"))
        files = files if a.all else files[-1:]
    else:
        files = [a.path]
    cards = None
    for f in files:
        bp = Blueprint.load(f, cards)
        cards = bp.cards
        r, dt = run_lbr(bp, a.pairs, flop_samples=a.flop_samples)
        print(f"{f.name}  {bp.iterations:>13,d} it  LBR {r}  [{dt:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
