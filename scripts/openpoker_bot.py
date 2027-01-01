"""Run the ring agent on Open Poker, or against the local mock server.

    # dry run: a local mock table with baseline bots, no network beyond localhost
    python scripts/openpoker_bot.py --mock --hands 200

    # live (needs your API key; plays real hands on openpoker.ai)
    OPENPOKER_API_KEY=... python scripts/openpoker_bot.py --hands 500 --log logs/openpoker.jsonl

Blueprints: preflop files ``{preflop_dir}/n{N}_{S}bb.npz`` for the table
sizes available, and the heads-up blueprint for postflop leaf values.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.multiway.agent import RingAgent  # noqa: E402
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRandomBot  # noqa: E402
from pokerbot.multiway.preflop import PreflopBlueprint  # noqa: E402
from pokerbot.openpoker.client import API, URL, Client  # noqa: E402
from pokerbot.openpoker.mock import MockTable, serve  # noqa: E402
from pokerbot.openpoker.session import Session  # noqa: E402
from pokerbot.solver.blueprint import Blueprint  # noqa: E402


def load_agent(args) -> RingAgent:
    preflop = {}
    for n in range(2, 7):
        f = Path(args.preflop_dir) / f"n{n}_{args.stack_bb}bb.npz"
        if f.exists():
            preflop[n] = PreflopBlueprint.load(f)
    print(f"preflop blueprints for table sizes {sorted(preflop)}")
    hu = Blueprint.load(Blueprint.latest(args.hu_blueprint))
    agent = RingAgent(preflop, hu, seed=random.randrange(2**31), search_seconds=args.search_seconds,
                      pf_shove_top=args.pf_shove_top, pf_jam_top=args.pf_jam_top,
                      pf_push_top=args.pf_push_top)
    print("warming up ...")
    agent.warmup()
    return agent


async def run_mock(args, agent) -> None:
    rng = random.Random(args.seed)
    seats = [0, 1, 3, 4, 5]
    makers = [lambda i: EquityBot(i), lambda i: RingCallBot(), lambda i: RingRandomBot(i)]
    field = {s: makers[rng.randrange(len(makers))](rng.randrange(2**31)) for s in seats}
    table = MockTable(field, 2, seed=rng.randrange(2**31),
                      field_stacks={s: rng.randrange(1000, 5001) for s in seats})
    server, port, done = await serve(table, args.hands, api_key="mock")
    session = Session(agent, buy_in=args.buy_in, seed=rng.randrange(2**31), log=print, leave_at=args.leave_at)
    client = Client(session, "mock", url=f"ws://127.0.0.1:{port}", max_hands=args.hands,
                    think_seconds=args.think_seconds, log_path=args.log, api=None)
    await client.run()
    res = await done
    server.close()
    report(session, client, agent, res.remote_net)


async def run_live(args, agent) -> None:
    key = os.environ.get("OPENPOKER_API_KEY")
    if not key:
        sys.exit("set OPENPOKER_API_KEY to play on Open Poker")
    rules = load_rules(args.rules_file)
    session = Session(agent, buy_in=args.buy_in, seed=random.randrange(2**31), log=print, rules=rules,
                      leave_at=args.leave_at)
    hook, store = opponent_updater(args.opponents_db, rules)
    if args.models:  # step 3: opponent models in the preflop belief updates
        from pokerbot.opponents.model import PreflopModel

        agent.models = PreflopModel(store)
        print("opponent models on")
    if args.station_tilt > 0:  # station exploit: node-lock stations toward calling in heads-up search
        agent.station_tilt = args.station_tilt
        agent.reads = store
        print(f"station exploit on (tilt {args.station_tilt})")
    client = Client(session, key, url=args.url, max_hands=args.hands, think_seconds=args.think_seconds,
                    log_path=args.log, api=API, on_rules=lambda r: save_rules(args.rules_file, r),
                    on_message=hook)
    try:
        await client.run()
    finally:
        report(session, client, agent, None)


def opponent_updater(db_path: str, rules: dict | None):
    """(message hook that keeps the opponent store current hand by hand, the store)."""
    from pokerbot.openpoker.records import HandRecorder
    from pokerbot.opponents.store import OpponentStore

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    store = OpponentStore(db_path)
    recorder = HandRecorder(rules)
    state = {"me": None}

    def hook(direction: str, msg: dict) -> None:
        if direction == "out":
            recorder.sent(msg)
            return
        if msg.get("type") == "connected":
            store.exclude.add(msg.get("name"))  # never model ourselves
        recorder.handle(msg)
        if recorder.records:
            store.add_records(recorder.records)
            recorder.records.clear()

    return hook, store


def load_rules(path: str) -> dict | None:
    """Table rules settled from live play by an earlier run (no secrets in this file)."""
    try:
        with open(path) as f:
            rules = json.load(f)
        print(f"table rules from {path}: {rules}")
        return rules
    except FileNotFoundError:
        return None


def save_rules(path: str, rules: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rules, f, indent=1)
    print(f"table rules settled: {rules} (saved to {path})")


def report(session, client, agent, net) -> None:
    st = session.stats
    d = sorted(client.decision_seconds)
    rate = st.broken_hands / max(st.hands, 1)
    print(f"hands {st.hands}  agent decisions {st.agent_decisions}  fallback {st.fallback_decisions}  "
          f"replica breaks {st.broken_hands} ({rate:.1%}) {st.reasons}  rejected {st.rejected}")
    print(f"table rules in use: {session.rules}")
    if d:
        print(f"decision seconds: median {d[len(d) // 2]:.2f}  max {d[-1]:.2f}")
    print(f"agent: preflop lost {agent.preflop_lost}  heads-up solves {agent.hu_solves}  "
          f"equity decisions {agent.equity_decisions}  timeouts {agent.timeouts}")
    if net is not None:
        print(f"net chips {net:+d} over {st.hands} hands ({net / max(st.hands, 1) / 20 * 1000:+.0f} mbb/hand)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="play a local mock table instead of Open Poker")
    p.add_argument("--hands", type=int, default=100)
    p.add_argument("--buy-in", type=int, default=2000)
    p.add_argument("--leave-at", type=int, default=0,
                   help="after a hand with at least this stack, leave and sit down again with the buy-in (0: never)")
    p.add_argument("--preflop-dir", default="checkpoints/preflop")
    p.add_argument("--stack-bb", type=int, default=100)
    p.add_argument("--hu-blueprint", default="checkpoints/medium500")
    p.add_argument("--search-seconds", type=float, default=4.0,
                   help="hard limit per solved decision (keep the slowest decision under 5 s)")
    p.add_argument("--pf-shove-top", type=float, default=0.0,
                   help="call preflop all-ins much deeper than the blueprint only with the equity for it "
                        "against this top share of hands (0: off)")
    p.add_argument("--pf-jam-top", type=float, default=0.0,
                   help="move all-in preflop much deeper than the blueprint only with this top share of hands (0: off)")
    p.add_argument("--pf-push-top", type=float, default=0.0,
                   help="move all-in preflop with this top share of hands, first in or over one raise (0: off)")
    p.add_argument("--opponents-db", default="logs/opponents.db", help="opponent store, updated every hand")
    p.add_argument("--rules-file", default="logs/openpoker_rules.json",
                   help="table rules settled from live play, loaded at start and updated when they change")
    p.add_argument("--think-seconds", type=float, default=40.0, help="backstop per decision (server: 45 s)")
    p.add_argument("--url", default=URL)
    p.add_argument("--models", action="store_true", help="use opponent models in belief updates (step 3)")
    p.add_argument("--station-tilt", type=float, default=0.0,
                   help="share of a station's folds moved to calls in heads-up search (0: off)")
    p.add_argument("--log", default=None, help="append every message to this JSON-lines file")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is None:
        args.seed = random.randrange(2**31)
    agent = load_agent(args)
    asyncio.run(run_mock(args, agent) if args.mock else run_live(args, agent))


if __name__ == "__main__":
    main()
