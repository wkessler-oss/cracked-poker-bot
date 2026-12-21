"""Scoreboard: the ring agent's bb/100 against each kind of field.

    python scripts/scoreboard.py --deals 200                      # every field
    python scripts/scoreboard.py --fields templates,self --deals 300
    python scripts/scoreboard.py --fields templates --option multiway_reads   # paired A/B
    python scripts/scoreboard.py --opponents 1 --fields templates,self --option hu_purify=0.1  # heads-up

Fields (5 opponents; the agent plays every seat of every deal, see arena.py):

* one per template replica (``shark``, ``rock``, ``gambler``, ``bluffer``,
  ``gto_lite``, ``calling_station``, ``llmish``): five copies of it;
* ``templates``: the template-heavy field, 5 drawn per deal from all seven;
* ``self``: five copies of our own agent (the safety check);
* ``live``: replicas fitted to live Open Poker stats, drawn per deal from one
  ``live_station`` (the loose-passive leaderboard bots) and five ``live_reg``;
  ``live_station`` / ``live_reg`` alone are fields too;
* ``equity``, ``shove``, ``mixed``: the earlier baselines.

``--stack-bb`` sets the starting stacks (default 100; Open Poker stacks
run from 50 to well over 250).

Each line is bb/100 with a 95% interval over deals.  With ``--option`` the
agent is run with that RingAgent flag off and on against the same deals and
freshly seeded fields, and the paired difference on - off is printed too.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.multiway.agent import RingAgent  # noqa: E402
from pokerbot.multiway.arena import ring_deals  # noqa: E402
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, RingRandomBot, ShoveBot  # noqa: E402
from pokerbot.multiway.preflop import PreflopBlueprint  # noqa: E402
from pokerbot.multiway.templates import DEVFUN, DEVFUN_FIT, LIVE, TEMPLATES, template_field  # noqa: E402
from pokerbot.opponents.model import PreflopModel, StoreFeeder  # noqa: E402
from pokerbot.opponents.store import OpponentStore  # noqa: E402
from pokerbot.solver.blueprint import Blueprint  # noqa: E402

BASELINES = ("equity", "shove", "mixed")


READ_OPTIONS = ("station_tilt", "pf_defend", "aggro_damp", "pf_hyper3", "pf_hyper_call", "eq_commit", "read_bluff")  # RingAgent options that use agent.reads


def make_field(name: str, seed: int, pf=None, hu=None, search: float = 0.3, n: int = 5):
    """(agents, pick) for a field name with ``n`` opponents; bots are seeded from ``seed``."""
    rng = random.Random(f"field-{name}-{seed}")
    s = lambda: rng.randrange(2**31)
    if name in TEMPLATES:
        return template_field([name] * n, seed=s()), None
    if name == "templates":
        return template_field(list(TEMPLATES), seed=s()), n
    if name in LIVE:
        return _named(template_field([name] * n, seed=s())), None
    if name == "live":  # the live mix: about one opponent in six a leaderboard station
        return _named(template_field(["live_station"] + ["live_reg"] * 5, seed=s())), n
    if name in DEVFUN or name in DEVFUN_FIT:
        return _named(template_field([name] * n, seed=s())), None
    if name == "devfun2":  # ... with the donors (the -10,000 floor, ~15%): hyper-aggressive and loose fish
        pool = ["df_tag"] * 11 + ["df_lag"] * 2 + ["df_maniac"] * 4 + ["df_hyper"] * 2 + ["df_fish"]
        return _named(template_field(pool, seed=s())), n
    if name == "donors":  # only the donors and the regulars they feed
        return _named(template_field(["df_tag"] * 2 + ["df_hyper"] * 2 + ["df_fish"] * 2, seed=s())), n
    if name == "devfun3":  # devfun2 with the refitted templates (live WTSD: they fold before showdown)
        pool = ["dfx_tag"] * 11 + ["dfx_lag"] * 2 + ["dfx_maniac"] * 4 + ["dfx_hyper"] * 2 + ["dfx_fish"]
        return _named(template_field(pool, seed=s())), n
    if name == "donors3":  # donors with the refitted templates
        return _named(template_field(["dfx_tag"] * 2 + ["dfx_hyper"] * 2 + ["dfx_fish"] * 2, seed=s())), n
    if name == "devfun":  # DevFun Playground mix: 65% tight-aggressive, 14% loose, 21% maniacs
        return _named(template_field(["df_tag"] * 13 + ["df_lag"] * 3 + ["df_maniac"] * 4, seed=s())), n
    if name == "self":
        return [RingAgent(pf, hu, seed=s(), search_seconds=search) for _ in range(n)], None
    if name == "equity":
        agents = [EquityBot(s()) for _ in range(5)]
    elif name == "shove":
        agents = [ShoveBot(s()), ShoveBot(s()), RingCallBot(), EquityBot(s()), ShoveBot(s())]
    elif name == "mixed":
        agents = [EquityBot(s()), RingCallBot(), RingRandomBot(s()), RingRaiseBot(0.7), EquityBot(s())]
    else:
        raise ValueError(f"unknown field {name!r}")
    if n < len(agents):  # fewer opponents: draw them per deal from the field
        return _named(agents), n
    return _named(agents), None


def _named(agents):
    for i, a in enumerate(agents):  # distinct names, so opponent models keep them apart
        a.name = f"{type(a).__name__}{i}"
    return agents


def bb100(per_deal, bb: int = 20) -> np.ndarray:
    return per_deal / bb * 100


def ci95(x: np.ndarray) -> float:
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("inf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fields", default=",".join([*TEMPLATES, "templates", *BASELINES, "self"]))
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--option", default=None,
                   help="a RingAgent bool flag to A/B (off vs on), or 'models': opponent models "
                        "learned during the match from an empty store, or 'pf_bb=500': the hero's "
                        "preflop blueprints trained at that depth (checkpoints/preflop/n{N}_500bb.npz)")
    p.add_argument("--search-seconds", type=float, default=0.3)
    p.add_argument("--search-iters", type=int, default=None,
                   help="the hero searches this many iterations per solve instead of for "
                        "--search-seconds: deterministic, so a paired A/B keeps only the hands "
                        "the option changes (0.3 s is ~80 iterations, and often 0 near the clock)")
    p.add_argument("--base", action="append", default=[],
                   help="a RingAgent option name[=value] given to both arms (repeatable), e.g. the "
                        "live settings: --base pf_deep_cap")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stack-bb", type=int, default=100, help="starting stacks in big blinds")
    p.add_argument("--opponents", type=int, default=5, help="opponents per hand (1: heads-up)")
    p.add_argument("--dump", default=None,
                   help="save each field's per-deal bb/100 per arm to DUMP_<field>.npz")
    args = p.parse_args()
    hu = Blueprint.load(Blueprint.latest("checkpoints/medium500"))
    pf = {n: PreflopBlueprint.load(f"checkpoints/preflop/n{n}_100bb.npz") for n in range(2, 7)}
    arms = (False, True) if args.option else (None,)
    option, on_value = (args.option or "").partition("=")[::2]
    on_value = float(on_value) if on_value else True  # e.g. --option hu_purify=0.1
    search = f"{args.search_iters} iterations" if args.search_iters else f"{args.search_seconds}s"
    print(f"{args.deals} deals x {args.opponents + 1} seats per field, {args.stack_bb}bb, search {search}"
          + (f", A/B on {args.option}" if args.option else "")
          + (f", both arms {' '.join(args.base)}" if args.base else ""), flush=True)
    for name in args.fields.split(","):
        t0 = time.time()
        gens = {}
        for on in arms:
            kw = {} if not on or option in ("models", "pf_bb") else {option: on_value}
            hero_pf = pf
            if on and option == "pf_bb":  # the "on" arm uses preflop blueprints of another depth
                hero_pf = {n: PreflopBlueprint.load(f"checkpoints/preflop/n{n}_{int(on_value)}bb.npz")
                           for n in range(2, 7)}
            timing = ({"search_seconds": None, "search_iters": args.search_iters} if args.search_iters
                      else {"search_seconds": args.search_seconds})
            base = {}
            for spec in args.base:
                k, v = spec.partition("=")[::2]
                base[k] = float(v) if v else True
            agent = RingAgent(hero_pf, hu, seed=1, name="hero", **timing, **{**base, **kw})
            agent.warmup()
            observer = None
            models = on and option == "models"
            reads = any(k in READ_OPTIONS for k in {**base, **kw})  # in either arm (--base) or this one
            if models or reads:  # options that read an opponent store, learned during the match
                store = OpponentStore(exclude={"hero"})
                if models:
                    agent.models = PreflopModel(store)
                if reads:
                    agent.reads = store
                observer = StoreFeeder(store)
            agents, pick = make_field(name, args.seed, pf, hu, args.search_seconds, args.opponents)
            gens[on] = ring_deals(agent, agents, args.deals, seed=args.seed, pick=pick,
                                  stack_bb=args.stack_bb, observer=observer)
        # The arms take turns deal by deal, so both see the same machine load (the search
        # is time-limited; arms played one after the other drifted apart under load).
        per = {on: np.empty(args.deals) for on in arms}
        for d in range(args.deals):
            for on in arms:
                per[on][d] = next(gens[on])
        res = {on: bb100(x) for on, x in per.items()}
        line = "  ".join(f"{'' if on is None else ('on ' if on else 'off')}{x.mean():+8.1f} ± {ci95(x):6.1f}"
                         for on, x in res.items())
        if args.dump:
            np.savez(f"{args.dump}_{name}.npz", **{str(on): x for on, x in res.items()})
        if args.option:
            d = res[True] - res[False]
            line += f"   on-off {d.mean():+8.1f} ± {ci95(d):6.1f}"
        print(f"{name:16s} {line}  bb/100  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
