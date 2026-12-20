"""Measure template bots' stats as DevFun Arena reports them (to fit replicas).

    python scripts/style_stats.py --pool df_tag,df_tag,df_tag,df_lag,df_maniac --hands 4000 --stack-bb 500

Six-handed hands with seats drawn from ``--pool``; per style: VPIP, PFR,
3-bet % (raised when facing exactly one raise), AF (postflop bets and raises
over calls), WTSD (reached showdown, per flop seen) and W$SD (won at
showdown).
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.game import ActionType  # noqa: E402
from pokerbot.multiway.arena import play_ring_hand  # noqa: E402
from pokerbot.multiway.table import PREFLOP, TableConfig  # noqa: E402
from pokerbot.multiway.templates import TemplateBot  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True, help="comma-separated style names; 6 drawn per hand")
    p.add_argument("--hands", type=int, default=4000)
    p.add_argument("--stack-bb", type=int, default=500)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    pool = args.pool.split(",")
    rng = random.Random(args.seed)
    c = defaultdict(lambda: defaultdict(int))
    config = TableConfig(1, 2)

    def observe(state, agents):
        sb, bb = state.blind_seats()
        for s in range(state.n):
            c[agents[s].style_name]["hands"] += 1
        vpip, pfr = set(), set()
        for street in range(4):
            bet = [0] * state.n
            if street == PREFLOP:
                bet[sb], bet[bb] = min(1, state.stacks[sb]), min(2, state.stacks[bb])
            top, raises, faced = max(bet), 0, set()
            for x, a in state.history[street]:
                st = c[agents[x].style_name]
                if street == PREFLOP and raises == 1 and x not in faced:
                    faced.add(x)
                    st["3b_opp"] += 1
                    st["3b"] += a.kind == ActionType.RAISE
                if a.kind == ActionType.RAISE:
                    if street == PREFLOP:
                        vpip.add(x)
                        pfr.add(x)
                        raises += 1
                    else:
                        st["agg"] += 1
                    top = bet[x] = a.amount
                elif a.kind == ActionType.CALL and top > bet[x]:
                    if street == PREFLOP:
                        vpip.add(x)
                    else:
                        st["calls"] += 1
                    bet[x] = min(top, state.stacks[x])
        for s in vpip:
            c[agents[s].style_name]["vpip"] += 1
        for s in pfr:
            c[agents[s].style_name]["pfr"] += 1
        if state.history[1] or state.street > PREFLOP:
            folded_pre = {x for x, a in state.history[PREFLOP] if a.kind == ActionType.FOLD}
            for s in range(state.n):
                if s not in folded_pre:
                    c[agents[s].style_name]["flops"] += 1
        live = state.in_hand()
        if len(live) > 1:
            pay = state.payoffs()
            for s in live:
                st = c[agents[s].style_name]
                st["sd"] += 1
                st["sd_won"] += pay[s] > 0

    for h in range(args.hands):
        names = [rng.choice(pool) for _ in range(6)]
        agents = []
        for n in names:
            b = TemplateBot(n, seed=rng.randrange(2**31), name=n)
            b.style_name = n
            agents.append(b)
        hole_deck = rng.sample(range(52), 17)
        hole = [(hole_deck[2 * i], hole_deck[2 * i + 1]) for i in range(6)]
        play_ring_hand(agents, [args.stack_bb * 2] * 6, h % 6, hole, tuple(hole_deck[12:17]), config, observe)

    print(f"{'style':14s} {'hands':>6s} {'vpip':>5s} {'pfr':>5s} {'3bet':>5s} {'af':>5s} {'wtsd':>5s} {'wsd':>5s}")
    for n in sorted(c):
        st = c[n]
        H = st["hands"]
        print(f"{n:14s} {H:6d} {st['vpip'] / H:5.2f} {st['pfr'] / H:5.2f} {st['3b'] / max(st['3b_opp'], 1):5.2f} "
              f"{st['agg'] / max(st['calls'], 1):5.2f} {st['sd'] / max(st['flops'], 1):5.2f} {st['sd_won'] / max(st['sd'], 1):5.2f}")


if __name__ == "__main__":
    main()
