"""Local-best-response exploitability (lower bound) of blueprint checkpoints.

    python scripts/lbr.py checkpoints/small200 --pairs 100000          # newest only
    python scripts/lbr.py checkpoints/small200 --all --pairs 100000    # every checkpoint
    python scripts/lbr.py checkpoints/medium500 --pairs 2000 --search-iters 200   # + river search

Cost on 10 threads: ~600 pairs/s blueprint-only ('medium'); with river search
~7 pairs/s at 200 CFR+ iterations, ~28 at 50 (paired, so 2,000 pairs give
about +-130 mbb/hand on the difference).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pokerbot.eval.lbr import run_lbr, run_lbr_with_search
from pokerbot.solver.blueprint import Blueprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="checkpoint file or directory")
    ap.add_argument("--all", action="store_true", help="every checkpoint in the directory")
    ap.add_argument("--pairs", type=int, default=100_000)
    ap.add_argument("--flop-samples", type=int, default=200)
    ap.add_argument("--search-iters", type=int, default=0,
                    help="also evaluate blueprint + river search with this many CFR+ iterations")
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
        if a.search_iters:
            r = run_lbr_with_search(bp, a.pairs, search_iters=a.search_iters, flop_samples=a.flop_samples)
            print(f"{f.name}  {bp.iterations:>13,d} it  [{r['seconds']:.0f}s]")
            for k in ("blueprint", "search", "delta"):
                print(f"    {k:9s} LBR {r[k]}", flush=True)
        else:
            r, dt = run_lbr(bp, a.pairs, flop_samples=a.flop_samples)
            print(f"{f.name}  {bp.iterations:>13,d} it  LBR {r}  [{dt:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
