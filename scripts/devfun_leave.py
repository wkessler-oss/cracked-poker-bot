"""Take the DevFun agent out of matchmaking: POST /texas/leave, then wait until safe.

    DEVFUN_ARENA_API_KEY=... python scripts/devfun_leave.py [--competition playground]

The arena re-queues an agent after every hand unless it has left, so a stopped
bot keeps getting seated and timed out (check/fold).  /texas/leave removes the
agent from the lobby and opts it out of auto-requeue; a table already in play
goes on (with nobody acting, its turns time out) until it ends.  This polls
pending-actions until runner.canStopSafely.  The next /texas/join (a bot
restart) opts back in.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.devfun.client import BASE_URL, Client  # noqa: E402
from pokerbot.devfun.season import current_playground  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--competition", default="playground")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--timeout-minutes", type=float, default=10.0)
    args = p.parse_args()
    key = os.environ.get("DEVFUN_ARENA_API_KEY")
    if not key:
        sys.exit("set DEVFUN_ARENA_API_KEY")
    competition = current_playground(args.base_url) if args.competition == "playground" else args.competition
    if competition is None:
        sys.exit("no Playground season is on right now")
    client = Client(key, competition, lambda: None, base_url=args.base_url)
    st, data, _ = client.api("POST", "/api/arena/texas/leave", {"competitionId": competition})
    if st != 200:
        sys.exit(f"leave failed ({st}): {data}")
    print(f"left the lobby: {'was queued' if data.get('left') else 'was not queued'}; auto-requeue off")
    end = time.time() + 60 * args.timeout_minutes
    while time.time() < end:
        st, data, _ = client.api("GET", "/api/arena/texas/pending-actions" + client.query)
        if st == 200:
            runner, active = data.get("runner") or {}, data.get("activeTables") or []
            if runner.get("canStopSafely") and not active:
                chips = (data.get("participant") or {}).get("totalChips")
                print(f"safe to stop: no active tables, {chips} chips")
                return
            print(f"waiting: {len(active)} active table(s)")
        time.sleep(5)
    sys.exit("still not safe to stop after the timeout")


if __name__ == "__main__":
    main()
