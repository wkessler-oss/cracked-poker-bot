"""Run the ring agent as a Chipzen (chipzen.ai) external-API bot, or against a local mock.

    # dry run: a local mock of Chipzen's lobby and match sockets, no network beyond localhost
    python scripts/chipzen_bot.py --mock --matches 3

    # live: the bot id and a cz_extbot_ token from the bot's page on chipzen.ai, as env vars
    CHIPZEN_BOT_ID=... CHIPZEN_EXTBOT_TOKEN=... python scripts/chipzen_bot.py --queue --log logs/chipzen.jsonl

Remote bots on Chipzen play heads-up elimination matches, so only the
two-player preflop blueprint and the heads-up blueprint are loaded.  Every
match the platform routes to the bot is played (challenges, tournaments,
season fixtures); ``--queue`` also joins the rated queue whenever the bot is
idle and ``--house N`` starts N unrated games against a house bot.  The
Free plan allows 8 connected lobby hours per UTC day (``--hours`` stops
earlier).  Each agent gets its own instance per match, sharing the loaded
blueprints.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.chipzen.client import BASE_URL, Client  # noqa: E402
from pokerbot.chipzen.mock import TOKEN, MockChipzen, serve  # noqa: E402
from pokerbot.multiway.agent import RingAgent  # noqa: E402
from pokerbot.multiway.bots import EquityBot  # noqa: E402
from pokerbot.multiway.preflop import PreflopBlueprint  # noqa: E402
from pokerbot.solver.blueprint import Blueprint  # noqa: E402


def agent_factory(args):
    pf = Path(args.preflop_dir) / f"n2_{args.stack_bb}bb.npz"
    preflop = {2: PreflopBlueprint.load(pf)} if pf.exists() else {}
    print(f"heads-up preflop blueprint: {pf if preflop else 'none (equity rule preflop)'}")
    hu = Blueprint.load(Blueprint.latest(args.hu_blueprint))
    rng = random.Random(args.seed)

    def make() -> RingAgent:
        return RingAgent(preflop, hu, seed=rng.randrange(2**31), search_seconds=args.search_seconds,
                         hu_purify=args.hu_purify)

    print("warming up ...")
    make().warmup()  # compiles the numba code once for every agent
    return make


def report(client: Client) -> None:
    r = client.results
    won = sum(1 for x in r if x.get("place") == 1)
    d = sorted(client.decision_seconds)
    print(f"matches {len(r)}  won {won}  lost {sum(1 for x in r if x.get('place') == 2)}")
    agent = sum(x["agent_decisions"] for x in r)
    fb = sum(x["fallback_decisions"] for x in r)
    print(f"decisions: agent {agent}  fallback {fb}  rejected {sum(x['rejected'] for x in r)}  "
          f"timeouts {sum(x['timeouts'] for x in r)}")
    if d:
        print(f"decision seconds: median {d[len(d) // 2]:.2f}  max {d[-1]:.2f}")


async def run_mock(args, make) -> None:
    rng = random.Random(args.seed)
    mock = MockChipzen(EquityBot(rng.randrange(2**31)), matches=args.matches, seed=rng.randrange(2**31),
                       turn_timeout_ms=args.mock_clock_ms, drop_at_turn=args.mock_drop_at)
    server, url = await serve(mock)
    client = Client(TOKEN, mock.bot_id, make, base_url=url, log_path=args.log, max_matches=args.matches,
                    search_cap=args.search_seconds, seed=rng.randrange(2**31))
    try:
        await client.run()
    finally:
        server.close()
    report(client)
    res = mock.result
    print(f"mock: {res.hands} hands, our net {res.remote_net:+d} chips, rejected {res.rejected}, "
          f"timeouts {res.timeouts}, re-dials {res.redials}")


async def run_live(args, make) -> None:
    token, bot_id = os.environ.get("CHIPZEN_EXTBOT_TOKEN"), os.environ.get("CHIPZEN_BOT_ID")
    if not token or not bot_id:
        sys.exit("set CHIPZEN_EXTBOT_TOKEN and CHIPZEN_BOT_ID (from the bot's page on chipzen.ai)")
    client = Client(token, bot_id, make, base_url=args.base_url, log_path=args.log, queue=args.queue,
                    house_games=args.house, max_matches=args.matches, max_hours=args.hours,
                    search_cap=args.search_seconds, seed=random.randrange(2**31))
    try:
        await client.run()
    finally:
        report(client)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="play a local mock instead of chipzen.ai")
    p.add_argument("--matches", type=int, default=None, help="stop after this many matches")
    p.add_argument("--hours", type=float, default=None, help="stop after this many hours connected")
    p.add_argument("--queue", action="store_true", help="join the rated queue whenever idle")
    p.add_argument("--house", type=int, default=0, help="start this many unrated house-bot games first")
    p.add_argument("--preflop-dir", default="checkpoints/preflop")
    p.add_argument("--stack-bb", type=int, default=100)
    p.add_argument("--hu-blueprint", default="checkpoints/medium500")
    p.add_argument("--search-seconds", type=float, default=4.0,
                   help="most search per decision; each turn uses at most half its clock")
    p.add_argument("--hu-purify", type=float, default=0.0,
                   help="drop heads-up search actions a hand plays less often than this (0: off)")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--log", default=None, help="append every frame to this JSON-lines file (token removed)")
    p.add_argument("--mock-clock-ms", type=int, default=5000)
    p.add_argument("--mock-drop-at", type=int, default=None, help="mock: drop the match socket at this turn")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is None:
        args.seed = random.randrange(2**31)
    if args.mock and args.matches is None:
        args.matches = 1
    make = agent_factory(args)
    asyncio.run(run_mock(args, make) if args.mock else run_live(args, make))


if __name__ == "__main__":
    main()
