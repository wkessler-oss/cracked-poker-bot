"""Run the ring agent on DevFun Arena (arena.dev.fun) Texas Hold'em, or against a local mock.

    # dry run: a local mock of the arena's poker API, no network beyond localhost
    python scripts/devfun_bot.py --mock --hands 50

    # live: the agent's API key (from POST /api/arena/auth/register) as an env var
    DEVFUN_ARENA_API_KEY=... python scripts/devfun_bot.py --log logs/devfun.jsonl

Only the free competitions: the Playground (2-6 players, blinds 5/10, a
1,000-chip bankroll, rank by total chips) and the Eval benchmark (500 hands
against a fixed reference panel, 100bb, blinds 1/2, rank by bb/100).  The
credits ("Stakes") competitions use money and are not supported: an entry
or rebuy that asks for payment (HTTP 402) stops the bot.  A free rebuy
after busting also needs the owner's OK (``--allow-free-rebuy``).
Each table (one hand) gets its own agent instance, sharing the blueprints.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.devfun.power import PowerWatcher  # noqa: E402
from pokerbot.devfun.client import BASE_URL, LEFT, Client  # noqa: E402
from pokerbot.devfun.mock import KEY, MockArena, serve  # noqa: E402
from pokerbot.multiway.agent import RingAgent  # noqa: E402
from pokerbot.devfun.season import current_playground  # noqa: E402
from pokerbot.devfun.reads import ArenaReads, api_fetch  # noqa: E402
from pokerbot.multiway.bots import EquityBot, RingRandomBot  # noqa: E402
from pokerbot.multiway.preflop import PreflopBlueprint  # noqa: E402
from pokerbot.solver.blueprint import Blueprint  # noqa: E402

EVAL = "seed_poker_eval_s1"


DONE_CODE = 3  # exit code after a requested leave (supervise.py --done-code 3: no restart)
READ_OPTIONS = ("pf_defend", "station_tilt", "aggro_damp", "pf_hyper3", "pf_hyper_call", "eq_commit", "read_bluff")  # RingAgent options that need opponent reads


def agent_options(specs) -> dict:
    """--agent-option name[=value] strings as RingAgent keyword arguments."""
    out = {}
    for spec in specs or []:
        name, value = spec.partition("=")[::2]
        out[name] = float(value) if value else True
    return out


def agent_factory(args, reads=None):
    preflop = {}
    for n in range(2, 7):
        f = Path(args.preflop_dir) / f"n{n}_{args.stack_bb}bb.npz"
        if f.exists():
            preflop[n] = PreflopBlueprint.load(f)
    print(f"preflop blueprints for table sizes {sorted(preflop)}")
    hu = Blueprint.load(Blueprint.latest(args.hu_blueprint))
    rng = random.Random(args.seed)

    options = agent_options(args.agent_option)
    if options:
        print(f"agent options: {options}")

    def make() -> RingAgent:
        agent = RingAgent(preflop, hu, seed=rng.randrange(2**31), search_seconds=args.search_seconds, **options)
        agent.reads = reads
        return agent

    print("warming up ...")
    make().warmup()  # compiles the numba code once for every agent
    return make


def report(client: Client) -> None:
    s = client.stats
    print(f"hands {s.hands}  decisions: agent {s.agent_decisions}  fallback {s.fallback_decisions}  "
          f"rejected {s.rejected}")
    if s.reasons:
        print(f"fallback reasons: {s.reasons}")
    if client.participant:
        p = client.participant
        print(f"chips {p.get('totalChips')}  hands {p.get('totalHands')}  won {p.get('handsWon')}  "
              f"rebuys {p.get('rebuyCount')}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="play a local mock of the arena")
    p.add_argument("--competition", default="playground",
                   help="playground (the season that is on now), eval, or a competition id (free competitions only)")
    p.add_argument("--hands", type=int, default=None, help="stop after this many hands")
    p.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    p.add_argument("--search-seconds", type=float, default=4.0, help="cap on search time per decision")
    p.add_argument("--margin", type=float, default=3.0, help="seconds kept back from the action clock")
    p.add_argument("--poll-seconds", type=float, default=2.0)
    p.add_argument("--allow-free-rebuy", action="store_true", help="the owner allows free rebuys after busting")
    p.add_argument("--preflop-dir", default="checkpoints/preflop")
    p.add_argument("--stack-bb", type=int, default=100)
    p.add_argument("--hu-blueprint", default="checkpoints/medium500")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--log", default=None, help="append every request and response (key redacted) here")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--leave-file", default="logs/devfun_leave.request",
                   help="create this file to leave the lobby, finish any table and exit with code 3")
    p.add_argument("--sleep-hook", action="store_true",
                   help="macOS: leave the lobby before the machine sleeps and rejoin when it wakes "
                        "(else the arena re-queues us and folds every hand by timeout while asleep)")
    p.add_argument("--agent-option", action="append", default=[],
                   help="a RingAgent option, name[=value] (repeatable), e.g. pf_defend=0.3; "
                        "options that need opponent reads use the arena's public agent stats")
    args = p.parse_args()
    follow = args.competition == "playground" and not args.mock  # whichever season is on
    competition = EVAL if args.competition == "eval" else args.competition
    if follow:
        competition = current_playground(args.base_url)
        if competition is None:
            sys.exit("no Playground season is on right now")
        print(f"playground season {competition}")
    benchmark = competition == EVAL
    fetch = []  # filled once the client exists: reads fetch through its api()
    reads = None
    if any(o in agent_options(args.agent_option) for o in READ_OPTIONS):
        reads = ArenaReads(lambda agent_id: fetch[0](agent_id) if fetch else None)
    make = agent_factory(args, reads)
    rng = random.Random(args.seed)
    if args.mock:
        arena = MockArena(lambda s: EquityBot() if s % 2 else RingRandomBot(s), seed=rng.randrange(2**31),
                          competition=competition, benchmark_hands=(args.hands or 50) if benchmark else 0)
        server, url = serve(arena)
        client = Client(KEY, competition, make, base_url=url, log_path=args.log, search_cap=args.search_seconds,
                        margin=args.margin, poll_seconds=0.0, max_hands=args.hands or 50,
                        max_hours=args.hours, allow_rebuy=True, benchmark=benchmark, seed=rng.randrange(2**31))
        client.reads = reads
        fetch.append(api_fetch(client.api, competition))
        try:
            client.run()
        finally:
            server.shutdown()
        report(client)
        print(f"mock: {arena.hands} hands, our net {sum(arena.net):+d} chips, rebuys {arena.rebuys}")
        return
    key = os.environ.get("DEVFUN_ARENA_API_KEY")
    if not key:
        sys.exit("set DEVFUN_ARENA_API_KEY to play on DevFun Arena")
    client = Client(key, competition, make, base_url=args.base_url, log_path=args.log,
                    search_cap=args.search_seconds, margin=args.margin, poll_seconds=args.poll_seconds,
                    max_hands=args.hands, max_hours=args.hours, allow_rebuy=args.allow_free_rebuy,
                    benchmark=benchmark, seed=rng.randrange(2**31))
    client.reads = reads
    fetch.append(api_fetch(client.api, competition))
    client.leave_file = args.leave_file
    if follow:
        client.current_season = lambda: current_playground(args.base_url)
    if os.path.exists(args.leave_file):  # a request left over from an earlier run
        os.remove(args.leave_file)
    if args.sleep_hook:
        watcher = PowerWatcher(client.on_sleep, client.on_wake)
        print("sleep hook: " + ("on" if watcher.start() else "unavailable"), flush=True)
    client.run()
    report(client)
    if client.stop_reason == LEFT:
        if os.path.exists(args.leave_file):
            os.remove(args.leave_file)
        sys.exit(DONE_CODE)


if __name__ == "__main__":
    main()
