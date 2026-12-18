"""Real-game duplicate matches: the blueprint agent (optionally with search)
against the rule-based baseline bots, and search vs no search.

    python scripts/arena.py checkpoints/medium500 --pairs 5000
    python scripts/arena.py checkpoints/medium500 --pairs 0 --search-pairs 1000 --search-iters 200
    python scripts/arena.py checkpoints/medium500 --pairs 0 --search-bot-pairs 200 \\
        --search-streets 1,2,3 --search-seconds 1.0 --bots raise-3pot
"""
import argparse
import time

from pokerbot.agent.blueprint_agent import BlueprintAgent
from pokerbot.eval.arena import duplicate_match, paired_difference
from pokerbot.eval.bots import AllInBot, CallBot, MinRaiseBot, PotFractionBot, RandomBot
from pokerbot.solver.blueprint import Blueprint


def _search_stats(a: BlueprintAgent) -> str:
    per = "/".join(str(x) for x in a.solves_by_street[1:])
    return (f"solves f/t/r {per}  mean solve {a.solve_seconds / max(a.solves, 1):.2f}s"
            f"  mean iters {a.solve_iterations / max(a.solves, 1):.0f}"
            f"  max decision {a.max_decision_seconds:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="checkpoint file or directory (latest is used)")
    ap.add_argument("--pairs", type=int, default=2000, help="duplicate pairs per baseline bot (0 = skip)")
    ap.add_argument("--search-bot-pairs", type=int, default=0,
                    help="pairs of the search agent against each baseline bot")
    ap.add_argument("--search-pairs", type=int, default=0, help="pairs of search agent vs blueprint agent")
    ap.add_argument("--bots", default="", help="comma-separated baseline names to run (default all)")
    ap.add_argument("--search-iters", type=int, default=200)
    ap.add_argument("--search-seconds", type=float, default=None)
    ap.add_argument("--search-streets", default="3", help="e.g. 3 (river) or 1,2,3")
    ap.add_argument("--flop-search", default="off-tree", choices=("off-tree", "always"))
    ap.add_argument("--k-cont", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = Blueprint.latest(args.checkpoint) or args.checkpoint
    bp = Blueprint.load(path)
    print(f"blueprint {path}  ({bp.iterations:,} iterations, {bp.config.abstraction})", flush=True)
    streets = tuple(int(x) for x in args.search_streets.split(","))

    def searcher(seed):
        a = BlueprintAgent(bp, seed=seed, search_iters=args.search_iters,
                           search_seconds=args.search_seconds, search_streets=streets,
                           flop_search=args.flop_search, k_cont=args.k_cont)
        a.warmup()
        return a

    bots = [CallBot(), AllInBot(), MinRaiseBot(), PotFractionBot(0.6), PotFractionBot(3.0),
            RandomBot(args.seed + 1)]
    if args.bots:
        keep = set(args.bots.split(","))
        bots = [b for b in bots if b.name in keep]

    if args.pairs:
        for opp in bots:
            agent = BlueprintAgent(bp, seed=args.seed)
            r = duplicate_match(agent, opp, args.pairs, seed=args.seed + 100)
            print(f"  vs {opp.name:14s} {r.result}  desynced hands {agent.desyncs / agent.hands:6.2%}"
                  f"  off-tree raises translated {agent.translated:,}  [{r.seconds:.0f}s]", flush=True)

    if args.search_bot_pairs:
        for opp in bots:
            agent = searcher(args.seed)
            r = duplicate_match(agent, opp, args.search_bot_pairs, seed=args.seed + 100)
            print(f"  search(streets {args.search_streets}) vs {opp.name:14s} {r.result}"
                  f"  check/call fallbacks {agent.fallbacks / agent.hands:6.2%}  {_search_stats(agent)}"
                  f"  [{r.seconds:.0f}s]", flush=True)
            base = duplicate_match(BlueprintAgent(bp, seed=args.seed), opp, args.search_bot_pairs,
                                   seed=args.seed + 100)  # the same deals without search
            print(f"      blueprint on the same deals {base.result}"
                  f"   search - blueprint {paired_difference(r, base)}", flush=True)

    if args.search_pairs:
        s = searcher(args.seed)
        b = BlueprintAgent(bp, seed=args.seed + 1)
        t = time.time()
        r = duplicate_match(s, b, args.search_pairs, seed=args.seed + 200)
        print(f"  search(streets {args.search_streets}) vs blueprint {r.result}  {_search_stats(s)}"
              f"  [{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
