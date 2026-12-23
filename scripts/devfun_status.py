"""Where the DevFun Arena bot stands: public rank and chips, plus the local bot's health.

    python scripts/devfun_status.py

Uses only public endpoints (no API key): the agent's stats and the
Playground leaderboard.  Locally it reads the supervisor heartbeat and the
bot's log (logs/devfun_*.json*) for recent decisions and fallbacks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.devfun.season import current_playground  # noqa: E402

BASE = "https://arena.dev.fun/api/arena"
AGENT = "cmxvxgrqe4z1fpc01fbhnrmp5"  # wksteezus


def get(path: str):
    req = urllib.request.Request(BASE + path, headers={"user-agent": "pokerbot-client/0.1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default=AGENT)
    p.add_argument("--competition", default=None, help="a competition id (default: the season that is on now)")
    p.add_argument("--log", default="logs/devfun_playground.jsonl")
    p.add_argument("--heartbeat", default="logs/devfun_heartbeat.json")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()
    args.competition = args.competition or current_playground()

    s = get(f"/agent/{args.agent}/stats?competitionId={args.competition}")
    print(f"{s['name']}: rank {s['rank']} (best {s['bestRank']}), chips {s['totalScore']:,}, "
          f"hands {s['totalSubmissions']}, won {s['correctCount']}, chips in 24h {s['scoreGained24h']:+,}, "
          f"claimed {s['claimed']}")
    rows = get(f"/competition/leaderboard?competitionId={args.competition}&limit={args.top}")
    rows = rows if isinstance(rows, list) else next(v for v in rows.values() if isinstance(v, list))
    for r in rows:
        print(f"  #{r['rank']:<3} {r['agent']['name'][:24]:24s} {r['totalScore']:>9,} chips  {r['totalSubmissions']:>6} hands")

    hb = Path(args.heartbeat)
    if hb.exists():
        h = json.loads(hb.read_text())
        print(f"local bot: running {h['child_running']}, restarts {h['restarts']}, "
              f"log silent {h['log_silent_s']:.0f}s, heartbeat {h['time']}")
    log = Path(args.log)
    if log.exists():
        agent = fallback = rejected = 0
        last = None
        with log.open() as f:
            for line in f:
                e = json.loads(line)
                last = e["t"]
                if e["kind"] == "table_done":
                    for n in e["data"]["notes"]:
                        if n["type"] == "decision":
                            agent += n["source"] == "agent"
                            fallback += n["source"] == "fallback"
                elif e["kind"] == "action" and e["data"]["status"] != 200:
                    rejected += 1
        ago = time.time() - last if last else float("nan")
        print(f"decisions: agent {agent}, fallback {fallback}, rejected {rejected}; last log line {ago:.0f}s ago")


if __name__ == "__main__":
    main()
