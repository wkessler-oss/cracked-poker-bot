"""Build/update the opponent store from Open Poker logs and print a summary.

    python scripts/opponents.py logs/op_recon.jsonl --db logs/opponents.db --exclude wkbot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokerbot.openpoker.records import parse_log  # noqa: E402
from pokerbot.opponents.archetype import classify  # noqa: E402
from pokerbot.opponents.store import OpponentStore  # noqa: E402

COLUMNS = [("VPIP", "vpip", 0), ("PFR", "pfr", 0), ("limp", "open_limp", 0), ("3bet", "three_bet", 0),
           ("Fsteal", "fold_to_steal", 0), ("cbet", "cbet", 1), ("Fcbet", "fold_to_cbet", 1),
           ("aggF", "aggression", 1), ("aggT", "aggression", 2), ("aggR", "aggression", 3),
           ("WTSD", "wtsd", -1), ("W$SD", "wsd", -1)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*")
    p.add_argument("--db", default="logs/opponents.db")
    p.add_argument("--exclude", nargs="*", default=["wkbot"], help="our own bot names")
    p.add_argument("--min-hands", type=int, default=1)
    args = p.parse_args()
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    store = OpponentStore(args.db, exclude=set(args.exclude))
    added = 0
    for path in args.logs:
        with open(path) as f:
            added += store.add_records(parse_log(f).records)
    store.refresh_priors()
    print(f"{added} new hands; {len(store.names())} opponents in {args.db}")
    print("shrunk estimates (raw counts in brackets for VPIP); archetype = most likely template")
    head = f"{'name':18s} {'hands':>5s} " + " ".join(f"{c:>6s}" for c, _, _ in COLUMNS) + "  archetype"
    print(head)
    for name, hands in store.names(args.min_hands):
        st = store.stats(name)
        cells = []
        for _, stat, street in COLUMNS:
            e = st.get((stat, street)) or store.estimate(name, stat, street)
            cells.append(f"{e.value:6.2f}" if e.opportunities else f"{'-':>6s}")
        post = classify(store, name)
        label, prob = next(iter(post.items()))
        vp = store.estimate(name, "vpip", 0)
        print(f"{name[:18]:18s} {hands:5d} " + " ".join(cells) + f"  {label} {prob:.2f}  [vpip {vp.successes}/{vp.opportunities}]")


if __name__ == "__main__":
    main()
