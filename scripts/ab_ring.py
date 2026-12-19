"""Paired A/B of two ring-agent settings on the same deals and field seeds.

    python scripts/ab_ring.py --field shove --deals 300 --option multiway_reads

Runs the agent with ``option`` off (A) and on (B) as the hero against the
same field and deals; prints both results and the paired difference B - A
in bb/100 with a 95% interval over deals.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.multiway.agent import RingAgent  # noqa: E402
from pokerbot.multiway.arena import ring_match  # noqa: E402
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, RingRandomBot, ShoveBot  # noqa: E402
from pokerbot.multiway.preflop import PreflopBlueprint  # noqa: E402
from pokerbot.solver.blueprint import Blueprint  # noqa: E402


def fields(pf, hu, search):
    return {
        "shove": lambda: [ShoveBot(1), ShoveBot(2), RingCallBot(), EquityBot(3), ShoveBot(4)],
        "equity": lambda: [EquityBot(i) for i in range(5)],
        "mixed": lambda: [EquityBot(1), RingCallBot(), RingRandomBot(2), RingRaiseBot(0.7), EquityBot(3)],
        "self": lambda: [RingAgent(pf, hu, seed=10 + i, search_seconds=search, multiway_reads=False)
                         for i in range(5)],
    }


def bb100(per_deal, bb=20):
    return per_deal / bb * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True)
    p.add_argument("--deals", type=int, default=300)
    p.add_argument("--option", default="multiway_reads")
    p.add_argument("--search-seconds", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    hu = Blueprint.load(Blueprint.latest("checkpoints/medium500"))
    pf = {n: PreflopBlueprint.load(f"checkpoints/preflop/n{n}_100bb.npz") for n in range(2, 7)}
    mk = fields(pf, hu, args.search_seconds)[args.field]
    res = {}
    t0 = time.time()
    for on in (False, True):
        agent = RingAgent(pf, hu, seed=1, search_seconds=args.search_seconds, **{args.option: on})
        agent.warmup()
        res[on] = ring_match(agent, mk(), args.deals, seed=args.seed)
    a, b = bb100(res[False].per_deal), bb100(res[True].per_deal)
    d = b - a
    ci = lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    print(f"{args.field:7s} {args.option}=off {a.mean():+8.1f} ± {ci(a):6.1f}   on {b.mean():+8.1f} ± {ci(b):6.1f}   "
          f"on-off {d.mean():+8.1f} ± {ci(d):6.1f} bb/100  ({args.deals} deals x 6 seats, {time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
