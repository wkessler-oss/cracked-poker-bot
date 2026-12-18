"""Real-game matches between agents (any bet sizes, enforced by the engine).

``Agent`` is the interface every bot implements (ours, baselines, and later
protocol adapters).  An agent sees the game only through ``masked_view``: a
copy of the state with the opponent's hole cards hidden.

Duplicate format: each deal is played twice with the agents swapping seats
(the button stays on seat 0), so each agent plays both hands of every deal.
Results are mbb/hand for agent A with a 95% CI over deal pairs.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np

from ..game import Action, Deal, GameConfig, HUNLState
from .match import MatchResult

HIDDEN = (-1, -1)


class Agent:
    name = "agent"

    def new_hand(self, seat: int, button: int) -> None:
        """Called before every hand."""

    def act(self, view: HUNLState) -> Action:
        """Return a legal action for ``view.to_act`` (this agent's seat)."""
        raise NotImplementedError


def masked_view(state: HUNLState, seat: int) -> HUNLState:
    """The state as ``seat`` may see it: the opponent's hole cards and the
    board cards not dealt yet are hidden (-1)."""
    view = state.clone()
    hole = list(state.cards.hole)
    hole[1 - seat] = HIDDEN
    seen = len(state.board)
    board = tuple(state.cards.board[:seen]) + (-1,) * (5 - seen)
    view.cards = Deal(hole=tuple(hole), board=board)
    return view


def play_hand(deal: Deal, agents, config: GameConfig = GameConfig(), button: int = 0) -> int:
    """Play one hand; returns chips won by seat 0.  Illegal actions raise."""
    state = HUNLState.new_hand(config, deal, button)
    for seat in (0, 1):
        agents[seat].new_hand(seat, button)
    while not state.is_terminal:
        seat = state.to_act
        state.apply(agents[seat].act(masked_view(state, seat)))
    return state.utility(0)


@dataclass
class ArenaResult:
    result: MatchResult
    seconds: float
    per_pair: np.ndarray = field(repr=False)


def duplicate_match(a: Agent, b: Agent, pairs: int, seed: int = 0,
                    config: GameConfig = GameConfig()) -> ArenaResult:
    rng = random.Random(seed)
    per_pair = np.empty(pairs)
    t = time.time()
    for i in range(pairs):
        deal = Deal.sample(rng)
        u1 = play_hand(deal, (a, b), config)  # A in seat 0 (button)
        u2 = -play_hand(deal, (b, a), config)  # A in seat 1 (big blind)
        per_pair[i] = (u1 + u2) / 2
    scale = 1000.0 / config.big_blind
    ci = 1.96 * per_pair.std(ddof=1) / math.sqrt(pairs) * scale if pairs > 1 else float("inf")
    return ArenaResult(MatchResult(per_pair.mean() * scale, ci, pairs), time.time() - t, per_pair)


def paired_difference(x: ArenaResult, y: ArenaResult, config: GameConfig = GameConfig()) -> MatchResult:
    """x - y for two matches played on the same deals (same seed and pairs):
    the card luck common to both cancels, so the interval is much tighter."""
    if len(x.per_pair) != len(y.per_pair):
        raise ValueError("matches must have the same number of pairs")
    d = x.per_pair - y.per_pair
    scale = 1000.0 / config.big_blind
    ci = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) * scale if len(d) > 1 else float("inf")
    return MatchResult(d.mean() * scale, ci, len(d))
