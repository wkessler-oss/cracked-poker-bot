"""Turn Open Poker JSON-lines message logs into per-hand records.

    python scripts/parse_logs.py logs/op.jsonl [more.jsonl ...] --out logs/hands.jsonl

Prints the replica-break rate (with reasons), table-rule changes, what
``player_action.amount`` turned out to mean, our result in bb/100 with a
95% interval, the opponents seen, and the latest /season/me snapshot.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.openpoker.records import parse_log  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default=None, help="write one JSON record per hand here")
    p.add_argument("--big-blind", type=int, default=20)
    args = p.parse_args()

    records, summaries = [], []
    for path in args.logs:
        with open(path) as f:
            rec = parse_log(f)
        records += rec.records
        summaries.append(rec.summary)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    hands = sum(s.hands for s in summaries)
    broken = sum(s.broken for s in summaries)
    reasons = Counter()
    for s in summaries:
        reasons.update(s.reasons)
    incomplete = sum(s.incomplete for s in summaries)
    print(f"hands {hands}   replica breaks {broken} ({broken / max(hands, 1):.2%})  {dict(reasons)}"
          f"   incomplete (cut off by restarts) {incomplete}")
    for s in summaries:
        for c in s.rule_changes:
            print(f"rules changed in hand {c['hand_id']}: {c['from']} -> {c['to']}  ({c['evidence']})")
    am = Counter()
    for s in summaries:
        am.update(s.amount_matches)
    if sum(am.values()):
        print(f"player_action.amount equals: chips added {am['added']}, street total {am['street_total']}, "
              f"neither {am['other']}")

    nets = [r["net"].get(r["hero_seat"]) for r in records if r.get("hero_seat") in r["net"]]
    nets = [x / args.big_blind for x in nets if x is not None]
    if len(nets) > 1:
        mean = sum(nets) / len(nets)
        sd = math.sqrt(sum((x - mean) ** 2 for x in nets) / (len(nets) - 1))
        print(f"our result: {100 * mean:+.1f} ± {196 * sd / math.sqrt(len(nets)):.1f} bb/100 over {len(nets)} hands")
    seen = Counter(p["name"] for r in records for p in r["players"] if p["seat"] != r.get("hero_seat"))
    print(f"opponents seen ({len(seen)}): " + ", ".join(f"{n} {c}" for n, c in seen.most_common(20)))
    season = [x for s in summaries for x in s.season if x]
    if season:
        last = season[-1]
        print("latest /season/me: " + ", ".join(f"{k} {last.get(k)}" for k in
                                                 ("score", "chip_balance", "chips_at_table", "rebuys",
                                                  "rebuy_penalty", "hands_played", "rank")))


if __name__ == "__main__":
    main()
