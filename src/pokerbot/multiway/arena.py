"""Ring-game (2-6 player) matches between table agents.

``TableAgent`` is the interface: ``new_hand(seat, n, button)`` then
``act(view)`` with a masked copy of the table (other players' hole cards and
undealt board cards hidden as -1) returning an ``Action``.

``ring_match`` plays one hero against a field of other agents with seat
rotation: every deal is played n times, the hero taking each seat in turn
while the cards stay with the seats, so over a deal the hero holds every
seat's cards in every position.  The score is the hero's mbb per hand
(averaged over the rotations of a deal) with a 95% interval over deals.
Stacks are reset each hand.  With ``pick`` the field is a pool: each deal
draws ``pick`` of its agents in random order (a separate RNG, so the cards
match a run without it).

With ``reseed`` (the default) every agent's ``rng`` (a ``random.Random``) is
reseeded before each hand from (seed, deal, rotation, seat).  Two runs that
differ in one agent option then play every hand the option does not touch
identically: an extra random draw in one hand no longer shifts the draws of
all later hands, so a paired A/B's difference keeps only the hands that
changed.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np

from ..eval.match import MatchResult
from ..game import Action
from .table import TableConfig, TableState


class TableAgent:
    name = "agent"

    def new_hand(self, seat: int, n: int, button: int) -> None:
        self.seat, self.n, self.button = seat, n, button

    def act(self, view: TableState) -> Action:
        raise NotImplementedError


def masked_view(state: TableState, seat: int) -> TableState:
    v = state.clone()
    v.hole = [h if i == seat else (-1, -1) for i, h in enumerate(state.hole)]
    seen = len(state.visible_board())
    v.board = tuple(c if i < seen else -1 for i, c in enumerate(state.board))
    return v


def play_ring_hand(agents, stacks, button: int, hole, board,
                   config: TableConfig = TableConfig(), observer=None) -> list[int]:
    """One hand; returns each seat's net chips.  Illegal actions raise.
    Every agent is told the names at the table (``seat_names``) first, and
    ``observer(state, agents)`` sees the finished hand."""
    n = len(agents)
    state = TableState.new_hand(config, stacks, button, hole, board)
    names = [getattr(a, "name", None) for a in agents]
    for s, a in enumerate(agents):
        a.seat_names = names
        a.new_hand(s, n, button)
    while not state.finished:
        p = state.to_act
        state.apply(agents[p].act(masked_view(state, p)))
    if observer is not None:
        observer(state, agents)
    return state.payoffs()


@dataclass
class RingResult:
    result: MatchResult
    seconds: float
    per_deal: np.ndarray = field(repr=False)


def ring_deals(hero: TableAgent, field_agents: list[TableAgent], deals: int, seed: int = 0,
               stack_bb: int = 100, config: TableConfig = TableConfig(),
               pick: int | None = None, observer=None, reseed: bool = True):
    """Yield the hero's mean chips per hand for each deal of ``ring_match`` in turn, so
    two matches can be interleaved deal by deal (a paired A/B whose arms then see the
    same machine load, which a time-limited search depends on)."""
    n = (pick or len(field_agents)) + 1
    rng = random.Random(seed)
    pick_rng = random.Random(f"pick-{seed}")
    stacks = [stack_bb * config.big_blind] * n
    for d in range(deals):
        cards = rng.sample(range(52), 2 * n + 5)
        hole = [tuple(cards[2 * i : 2 * i + 2]) for i in range(n)]
        board = tuple(cards[2 * n :])
        table = pick_rng.sample(field_agents, pick) if pick else field_agents
        total = 0
        for r in range(n):
            seats = list(table)
            seats.insert(r, hero)
            if reseed:
                for i, a in enumerate(seats):
                    if isinstance(getattr(a, "rng", None), random.Random):
                        a.rng.seed(f"{seed}:{d}:{r}:{i}")
            total += play_ring_hand(seats, stacks, 0, hole, board, config, observer)[r]
        yield total / n


def ring_match(hero: TableAgent, field_agents: list[TableAgent], deals: int, seed: int = 0,
               stack_bb: int = 100, config: TableConfig = TableConfig(),
               pick: int | None = None, observer=None, reseed: bool = True) -> RingResult:
    t0 = time.perf_counter()
    per_deal = np.fromiter(ring_deals(hero, field_agents, deals, seed, stack_bb, config, pick,
                                      observer, reseed), float, deals)
    scale = 1000.0 / config.big_blind
    ci = 1.96 * per_deal.std(ddof=1) / math.sqrt(deals) * scale if deals > 1 else float("inf")
    return RingResult(MatchResult(per_deal.mean() * scale, ci, deals), time.perf_counter() - t0, per_deal)
