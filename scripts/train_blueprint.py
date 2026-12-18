"""Train (or resume) an MCCFR blueprint.

    python scripts/train_blueprint.py --abstraction small --cards data/cards_200.npz \
        --out checkpoints/small200 --minutes 5

Resumes automatically from the newest checkpoint in --out.
"""
from __future__ import annotations

import argparse
import resource

from pokerbot.abstraction.buckets import CardAbstraction
from pokerbot.solver.blueprint import Blueprint, TrainConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abstraction", default="small")
    ap.add_argument("--cards", default="data/cards_200.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--checkpoint-every", type=float, default=600, help="seconds")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--discount-every", type=int, default=1_000_000)
    ap.add_argument("--lcfr-until", type=int, default=40_000_000)
    ap.add_argument("--prune-after", type=int, default=20_000_000)
    ap.add_argument("--avg-streets", default="0123",
                    help="streets that keep an average strategy (default all; '0' = Pluribus-style)")
    ap.add_argument("--stack-bb", type=int, default=200, help="stack depth in big blinds")
    a = ap.parse_args()
    if not (a.minutes or a.iterations):
        ap.error("give --minutes or --iterations")

    cards = CardAbstraction.load(a.cards)
    latest = Blueprint.latest(a.out)
    if latest:
        bp = Blueprint.load(latest, cards)
        print(f"resumed {latest} at {bp.iterations:,} iterations")
    else:
        cfg = TrainConfig(abstraction=a.abstraction, cards=a.cards, threads=a.threads, stack_bb=a.stack_bb,
                          discount_every=a.discount_every, lcfr_until=a.lcfr_until,
                          prune_after=a.prune_after,
                          avg_streets=tuple(int(c) for c in a.avg_streets))
        bp = Blueprint.create(cfg, cards)
    st = bp.tree.stats()
    print(f"tree '{bp.config.abstraction}': {st['nodes']:,} nodes; buckets {cards.counts}; "
          f"tables {bp.memory_bytes / 1e6:.0f} MB")
    bp.train(iterations=a.iterations, seconds=a.minutes * 60 if a.minutes else None,
             checkpoint_dir=a.out, checkpoint_every=a.checkpoint_every, keep=a.keep,
             log=lambda m: print(m, flush=True))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"done: {bp.iterations:,} iterations, {bp.seconds:.0f}s solver time, peak RSS {peak:.2f} GB")


if __name__ == "__main__":
    main()
