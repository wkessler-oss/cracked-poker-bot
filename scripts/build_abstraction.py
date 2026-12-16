"""Build and save the card abstraction.

    python scripts/build_abstraction.py --buckets 200 --out data/cards_200.npz

Peak RAM ~3 GB (turn features ~1 GB uint8 plus river equities 0.36 GB).
"""
from __future__ import annotations

import argparse
import resource
from pathlib import Path

from pokerbot.abstraction.buckets import BucketConfig, CardAbstraction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", type=int, default=200, help="flop/turn/river buckets")
    ap.add_argument("--sample", type=int, default=400_000)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = BucketConfig(a.buckets, a.buckets, a.buckets, sample_size=a.sample, iters=a.iters)
    ca = CardAbstraction.build(cfg, log=lambda m: print(m, flush=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ca.save(a.out)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    print(f"saved {a.out} ({a.out.stat().st_size / 1e6:.0f} MB); peak RSS {peak:.1f} GB")


if __name__ == "__main__":
    main()
