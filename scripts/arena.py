"""Real-game duplicate matches: the blueprint agent (optionally with river
search) against the rule-based baseline bots, and search vs no search.

    python scripts/arena.py checkpoints/medium500 --pairs 5000
    python scripts/arena.py checkpoints/medium500 --search-pairs 1000 --search-iters 200
"""
import argparse
import time

from pokerbot.agent.blueprint_agent import BlueprintAgent
from pokerbot.eval.arena import duplicate_match
from pokerbot.eval.bots import AllInBot, CallBot, MinRaiseBot, PotFractionBot, RandomBot
from pokerbot.solver.blueprint import Blueprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="checkpoint file or directory (latest is used)")
    ap.add_argument("--pairs", type=int, default=2000, help="duplicate pairs per baseline bot (0 = skip)")
    ap.add_argument("--search-pairs", type=int, default=0, help="pairs of search agent vs blueprint agent")
    ap.add_argument("--search-iters", type=int, default=200)
    ap.add_argument("--search-seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = Blueprint.latest(args.checkpoint) or args.checkpoint
    bp = Blueprint.load(path)
    print(f"blueprint {path}  ({bp.iterations:,} iterations, {bp.config.abstraction})", flush=True)

    if args.pairs:
        bots = [CallBot(), AllInBot(), MinRaiseBot(), PotFractionBot(0.6), PotFractionBot(3.0),
                RandomBot(args.seed + 1)]
        for opp in bots:
            agent = BlueprintAgent(bp, seed=args.seed)
            r = duplicate_match(agent, opp, args.pairs, seed=args.seed + 100)
            print(f"  vs {opp.name:14s} {r.result}  desynced hands {agent.desyncs / agent.hands:6.2%}"
                  f"  off-tree raises translated {agent.translated:,}  [{r.seconds:.0f}s]", flush=True)

    if args.search_pairs:
        s = BlueprintAgent(bp, seed=args.seed, search_iters=args.search_iters,
                           search_seconds=args.search_seconds)
        s.warmup()
        b = BlueprintAgent(bp, seed=args.seed + 1)
        t = time.time()
        r = duplicate_match(s, b, args.search_pairs, seed=args.seed + 200)
        print(f"  search({args.search_iters} it) vs blueprint {r.result}  solves {s.solves:,}"
              f"  mean solve {s.solve_seconds / max(s.solves, 1):.2f}s"
              f"  max decision {s.max_decision_seconds:.2f}s  [{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
