"""Simple rule-based baseline bots.

They are opponents for testing, not strategies: mostly they exist to bet
sizes the blueprint does not contain, which exercises action translation.
"""
from __future__ import annotations

import math
import random

from ..game import Action, ActionType, HUNLState
from .arena import Agent


def _raises_this_street(view: HUNLState) -> int:
    return sum(a.kind == ActionType.RAISE for a in view.history[view.street])


class CallBot(Agent):
    name = "call-station"

    def act(self, view):
        return Action.call()


class AllInBot(Agent):
    name = "all-in"

    def act(self, view):
        b = view.raise_bounds()
        return Action.raise_to(b[1]) if b else Action.call()


class PotFractionBot(Agent):
    """Bets/raises ``fraction`` of the pot whenever allowed (up to ``max_raises``
    per street), otherwise calls.  Off-tree for most fractions."""

    def __init__(self, fraction: float, max_raises: int = 2):
        self.fraction = fraction
        self.max_raises = max_raises
        self.name = f"raise-{fraction:g}pot"

    def act(self, view):
        b = view.raise_bounds()
        if b is None or _raises_this_street(view) >= self.max_raises:
            return Action.call()
        target = max(view.committed) + self.fraction * (view.pot + view.to_call())
        return Action.raise_to(int(min(max(round(target), b[0]), b[1])))


class MinRaiseBot(PotFractionBot):
    def __init__(self, max_raises: int = 3):
        super().__init__(0.0, max_raises)
        self.name = "min-raise"


class RandomBot(Agent):
    """Folds 15% when facing a bet, calls 45%, raises 40% with a log-uniform
    size between the minimum raise and all-in."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, view):
        x = self.rng.random()
        if view.can_fold() and x < 0.15:
            return Action.fold()
        b = view.raise_bounds()
        if b is None or x < 0.60:
            return Action.call()
        lo, hi = b
        amt = int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi)))))
        return Action.raise_to(min(max(amt, lo), hi))
