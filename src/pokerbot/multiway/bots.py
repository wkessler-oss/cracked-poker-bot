"""Baseline opponents for ring games.

* ``RingCallBot`` checks/calls everything; ``RingRandomBot`` acts at random;
  ``RingRaiseBot`` raises a pot fraction while it can.
* ``EquityBot``: an equity-threshold bot in the style of the open-source
  dickreuter/Poker decision maker (written independently from its
  description, not from its code).  It estimates its equity against the
  live opponents by Monte Carlo (random hands, or the top ``opp_range`` of
  hands preflop), turns equity into a maximum amount it will call and a
  maximum it will bet through power curves through (min equity, 2 big
  blinds) and (1, max amount), then folds, calls, min-bets, bets half the
  pot or the pot accordingly, and bluffs when checked to with equity in a
  band.  The original's tuned parameters live on its author's server; these
  defaults are our own guesses at a sensible tight-aggressive setting.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..game import Action
from .arena import TableAgent
from .equity import equity
from .table import PREFLOP, RIVER, TableState


def _raise_or_call(view: TableState, target: int) -> Action:
    b = view.raise_bounds()
    if b is None:
        return Action.call()
    return Action.raise_to(int(min(max(target, b[0]), b[1])))


class RingCallBot(TableAgent):
    name = "call-station"

    def act(self, view):
        return Action.call()


class RingRaiseBot(TableAgent):
    def __init__(self, fraction: float, max_raises: int = 2):
        self.fraction, self.max_raises = fraction, max_raises
        self.name = f"raise-{fraction:g}pot"

    def act(self, view):
        raises = sum(1 for p, a in view.history[view.street] if p == view.to_act and a.amount)
        if raises >= self.max_raises:
            return Action.call()
        top = view.max_bet()
        return _raise_or_call(view, round(top + self.fraction * (view.pot + view.to_call())))


class RingRandomBot(TableAgent):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, view):
        r = self.rng.random()
        if view.can_fold() and r < 0.15:
            return Action.fold()
        b = view.raise_bounds()
        if b is None or r < 0.6:
            return Action.call()
        lo, hi = b
        x = round(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))
        return Action.raise_to(min(max(x, lo), hi))


@dataclass
class EquityParams:
    # per street: preflop, flop, turn, river
    min_call_equity: tuple = (0.42, 0.45, 0.50, 0.55)
    min_bet_equity: tuple = (0.55, 0.60, 0.65, 0.70)
    call_power: tuple = (2.0, 2.0, 2.0, 2.0)
    bet_power: tuple = (2.0, 2.0, 2.0, 2.0)
    max_call_bb: float = 100.0  # amount it would call at equity 1
    max_bet_bb: float = 50.0
    bluff_band: tuple = ((0.0, 0.0), (0.30, 0.38), (0.25, 0.32), (0.20, 0.25))
    pot_bet_river_equity: float = 0.85
    always_call_equity: float = 0.95
    multiway_equity_step: float = 0.05  # required equity drops per extra opponent
    samples: int = 300


def _curve(eq: float, lo_eq: float, lo_amt: float, hi_amt: float, power: float) -> float:
    """Amount through (lo_eq, lo_amt) and (1, hi_amt) on y = a * (x + b)^power; 0 below lo_eq."""
    if eq < lo_eq:
        return 0.0
    r = (lo_amt / hi_amt) ** (1.0 / power)
    b = (lo_eq - r) / (r - 1.0) if r != 1.0 else 0.0
    a = hi_amt / (1.0 + b) ** power
    return a * (eq + b) ** power


class EquityBot(TableAgent):
    def __init__(self, seed: int = 0, params: EquityParams = EquityParams(), name: str = "equity"):
        self.rng = random.Random(seed)
        self.p = params
        self.name = name

    def act(self, view: TableState) -> Action:
        p, st, me = self.p, view.street, view.to_act
        opps = [s for s in view.in_hand() if s != me]
        eq = equity(view.hole[me], view.visible_board(), [None] * len(opps), p.samples, self.rng)
        # equity needed shrinks with more opponents (equity against k hands is lower)
        adj = p.multiway_equity_step * (len(opps) - 1)
        bb = view.config.big_blind
        call_limit = _curve(eq, p.min_call_equity[st] - adj, 2 * bb, p.max_call_bb * bb, p.call_power[st])
        bet_limit = _curve(eq, p.min_bet_equity[st] - adj, 2 * bb, p.max_bet_bb * bb, p.bet_power[st])
        if eq >= p.always_call_equity:
            call_limit = float("inf")
        to_call = view.to_call()
        pot = view.pot
        b = view.raise_bounds()
        # betting / raising
        if b is not None and bet_limit > 0:
            lo, hi = b
            if st == RIVER and eq >= p.pot_bet_river_equity and bet_limit >= pot:
                return _raise_or_call(view, view.max_bet() + pot + to_call)
            if bet_limit >= pot / 2 and lo - view.max_bet() < pot / 2:
                return _raise_or_call(view, view.max_bet() + (pot + to_call) // 2)
            if bet_limit >= lo - view.street_bet[me]:
                return Action.raise_to(lo)
        # bluff when checked to, once per street
        if (to_call == 0 and b is not None and st != PREFLOP
                and p.bluff_band[st][0] < eq < p.bluff_band[st][1]
                and not any(s == me for s, _ in view.history[st])):
            return _raise_or_call(view, view.max_bet() + pot // 2)
        if to_call == 0:
            return Action.call()
        return Action.call() if call_limit >= to_call else Action.fold()


class ShoveBot(TableAgent):
    """A loose-passive player that moves all-in after the flop with strong
    hands (modelled on an opponent seen live, who shoved 20x pot on the
    river): preflop it calls up to ``call_bb`` big blinds; after the flop it
    shoves with equity (vs a random hand, over the runouts) of at least
    ``shove_at``, calls bets with at least ``call_at``, and otherwise
    checks/folds, except that it bluff-shoves with probability ``bluff``.
    """

    name = "shover"

    def __init__(self, seed: int = 0, shove_at: float = 0.85, call_at: float = 0.6,
                 bluff: float = 0.04, call_bb: float = 5.0):
        self.rng = random.Random(seed)
        self.shove_at, self.call_at, self.bluff, self.call_bb = shove_at, call_at, bluff, call_bb

    def act(self, view: TableState) -> Action:
        from ..abstraction.isomorphism import hole_index
        from .strength import board_strength

        to_call = view.to_call()
        if view.street == PREFLOP:
            if to_call <= self.call_bb * view.config.big_blind:
                return Action.call()
            return Action.fold() if view.can_fold() else Action.call()
        hole = view.hole[self.seat]
        ehs = board_strength(tuple(view.visible_board()))[hole_index(*hole)]
        b = view.raise_bounds()
        if b is not None and (ehs >= self.shove_at or self.rng.random() < self.bluff):
            return Action.raise_to(b[1])
        if to_call == 0 or ehs >= self.call_at:
            return Action.call()
        return Action.fold()


# The Open Poker template replicas live in templates.py; re-exported here so
# every test bot can be imported from one place.
from .templates import TEMPLATES, LLMISH, TemplateBot, template_field  # noqa: E402,F401
