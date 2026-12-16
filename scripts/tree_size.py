"""Size the blueprint: betting-tree nodes x card buckets -> table memory.

    python scripts/tree_size.py

Memory model (what the Stage 1 solver will allocate):
  regrets         float32 per (decision node, bucket, action)   - every street
  strategy sums   float32 per (decision node, bucket, action)   - preflop only
                  (Pluribus-style: later streets use the current strategy
                  snapshots; the average there is rebuilt by real-time search)
"""
from __future__ import annotations

import time

from pokerbot.abstraction.betting_tree import PRESETS, build_tree

STREETS = ("preflop", "flop", "turn", "river")
BUCKET_PLANS = {
    # preflop is lossless (169 strategically distinct hands)
    "50/50/50": (169, 50, 50, 50),
    "200/200/200": (169, 200, 200, 200),
    "500/500/500": (169, 500, 500, 500),
    "1000/1000/1000": (169, 1000, 1000, 1000),
}


def main():
    for name, abst in PRESETS.items():
        t = time.time()
        tree = build_tree(abst)
        st = tree.stats()
        print(f"\n=== action abstraction '{name}'  ({st['nodes']:,} nodes, built in {time.time() - t:.1f}s)")
        print("  decision nodes: " + ", ".join(f"{s} {st[s]['decision_nodes']:,}" for s in STREETS))
        print(f"  {'buckets (flop/turn/river)':28s} {'infosets':>14s} {'regret GB':>10s} {'+avg GB':>8s}")
        for plan, buckets in BUCKET_PLANS.items():
            infosets = sum(st[s]["decision_nodes"] * b for s, b in zip(STREETS, buckets))
            slots = [st[s]["action_slots"] * b for s, b in zip(STREETS, buckets)]
            regret_gb = 4 * sum(slots) / 1e9
            avg_gb = 4 * slots[0] / 1e9
            print(f"  {plan:28s} {infosets:14,d} {regret_gb:10.2f} {avg_gb:8.3f}")


if __name__ == "__main__":
    main()
