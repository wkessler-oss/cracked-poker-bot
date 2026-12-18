"""Heads-up no-limit hold'em rules engine (the reference implementation).

Conventions (match the ACPC protocol, so a protocol adapter is thin):

* Chip amounts are integers.  ``committed[p]`` is what player ``p`` has put in
  the pot over the whole hand.
* A raise is expressed as ``raise_to``: the new *total* hand commitment of the
  raiser, exactly like ACPC's ``r<amount>``.
* Stacks reset every hand (ACPC "Doyle's game"); defaults are 200 bb deep,
  blinds 50/100, stacks 20000.
* The button posts the small blind, acts first preflop and last postflop.

Cards are dealt up front (``Deal``) and revealed by street.  This makes the
engine deterministic given a deal, which duplicate evaluation relies on.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from .cards import cards_to_str, deal
from .evaluator import evaluate

PREFLOP, FLOP, TURN, RIVER = range(4)
BOARD_CARDS_SEEN = (0, 3, 4, 5)
STREET_NAMES = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class GameConfig:
    stack: int = 20000
    small_blind: int = 50
    big_blind: int = 100

    @property
    def stack_bb(self) -> float:
        return self.stack / self.big_blind


class ActionType(IntEnum):
    FOLD = 0
    CALL = 1  # also check
    RAISE = 2  # also bet; carries raise_to


@dataclass(frozen=True)
class Action:
    kind: ActionType
    amount: int = 0  # raise_to for RAISE, unused otherwise

    @staticmethod
    def fold() -> "Action":
        return Action(ActionType.FOLD)

    @staticmethod
    def call() -> "Action":
        return Action(ActionType.CALL)

    @staticmethod
    def raise_to(amount: int) -> "Action":
        return Action(ActionType.RAISE, int(amount))

    def acpc(self) -> str:
        return ("f", "c", f"r{self.amount}")[self.kind]

    def __repr__(self) -> str:
        return self.acpc()


@dataclass(frozen=True)
class Deal:
    """All cards for one hand: hole[p] for p in (0, 1), and a 5-card board."""

    hole: tuple[tuple[int, int], tuple[int, int]]
    board: tuple[int, int, int, int, int]

    @staticmethod
    def random(rng: np.random.Generator) -> "Deal":
        c = deal(rng, 9)
        return Deal(hole=((c[0], c[1]), (c[2], c[3])), board=tuple(c[4:9]))

    @staticmethod
    def sample(rng: "random.Random") -> "Deal":
        """A uniformly random deal drawn with Python's ``random`` module."""
        c = rng.sample(range(52), 9)
        return Deal(hole=((c[0], c[1]), (c[2], c[3])), board=tuple(c[4:9]))

    def swapped(self) -> "Deal":
        """Same cards with seats exchanged (used for duplicate matches)."""
        return Deal(hole=(self.hole[1], self.hole[0]), board=self.board)


@dataclass
class HUNLState:
    """Mutable hand state.  Use ``apply`` / ``child``; never poke fields."""

    config: GameConfig
    cards: Deal
    button: int = 0
    committed: list[int] = field(default_factory=lambda: [0, 0])
    street: int = PREFLOP
    to_act: int = 0
    min_raise_inc: int = 0  # minimum legal raise increment on this street
    acted: list[bool] = field(default_factory=lambda: [False, False])
    folded: int = -1  # seat that folded, or -1
    history: list[list[Action]] = field(default_factory=lambda: [[], [], [], []])

    # ------------------------------------------------------------------ setup
    @classmethod
    def new_hand(cls, config: GameConfig, cards: Deal, button: int = 0) -> "HUNLState":
        s = cls(config=config, cards=cards, button=button)
        bb = 1 - button
        s.committed[button] = min(config.small_blind, config.stack)
        s.committed[bb] = min(config.big_blind, config.stack)
        s.to_act = button
        s.min_raise_inc = config.big_blind
        return s

    @classmethod
    def street_root(cls, config: GameConfig, cards: Deal, button: int, chips_each: int,
                    street: int) -> "HUNLState":
        """The start of a postflop ``street`` with ``chips_each`` committed by
        both players: how a two-player pot from a ring game is embedded (dead
        money from folded players is split into both commitments, which only
        shifts each player's payoffs by a constant)."""
        if not FLOP <= street <= RIVER or not 0 < chips_each < config.stack:
            raise ValueError("street_root needs a postflop street and chips behind")
        return cls(config=config, cards=cards, button=button, committed=[chips_each, chips_each],
                   street=street, to_act=1 - button, min_raise_inc=config.big_blind)

    def clone(self) -> "HUNLState":
        return HUNLState(
            config=self.config,
            cards=self.cards,
            button=self.button,
            committed=list(self.committed),
            street=self.street,
            to_act=self.to_act,
            min_raise_inc=self.min_raise_inc,
            acted=list(self.acted),
            folded=self.folded,
            history=[list(h) for h in self.history],
        )

    # ------------------------------------------------------------- queries
    @property
    def pot(self) -> int:
        return self.committed[0] + self.committed[1]

    @property
    def board(self) -> tuple[int, ...]:
        return self.cards.board[: BOARD_CARDS_SEEN[self.street]]

    def to_call(self, player: int | None = None) -> int:
        p = self.to_act if player is None else player
        return max(self.committed) - self.committed[p]

    def is_all_in(self, player: int) -> bool:
        return self.committed[player] >= self.config.stack

    @property
    def is_terminal(self) -> bool:
        return self.folded >= 0 or self.street > RIVER

    def can_fold(self) -> bool:
        return self.to_call() > 0

    def raise_bounds(self) -> tuple[int, int] | None:
        """(min_raise_to, max_raise_to) for the player to act, or None."""
        p, o = self.to_act, 1 - self.to_act
        if self.is_all_in(o):
            return None  # nobody left to raise against
        cap = self.config.stack
        top = max(self.committed)
        if cap <= top:
            return None
        lo = min(top + self.min_raise_inc, cap)  # short all-in is allowed
        return lo, cap

    def legal_actions_summary(self) -> dict:
        return {
            "fold": self.can_fold(),
            "call": True,
            "raise": self.raise_bounds(),
            "to_call": self.to_call(),
        }

    def is_legal(self, a: Action) -> bool:
        if self.is_terminal:
            return False
        if a.kind == ActionType.FOLD:
            return self.can_fold()
        if a.kind == ActionType.CALL:
            return True
        b = self.raise_bounds()
        return b is not None and b[0] <= a.amount <= b[1]

    # ------------------------------------------------------------- dynamics
    def apply(self, a: Action) -> None:
        if not self.is_legal(a):
            raise ValueError(f"illegal action {a!r} in {self.acpc_betting()!r}")
        p, o = self.to_act, 1 - self.to_act
        self.history[self.street].append(a)
        self.acted[p] = True
        if a.kind == ActionType.FOLD:
            self.folded = p
            return
        if a.kind == ActionType.CALL:
            self.committed[p] = max(self.committed)
        else:
            inc = a.amount - max(self.committed)
            self.min_raise_inc = max(self.min_raise_inc, inc)
            self.committed[p] = a.amount
            self.acted[o] = False  # opponent must respond
        if self._street_closed():
            self._next_street()
        else:
            self.to_act = o

    def child(self, a: Action) -> "HUNLState":
        s = self.clone()
        s.apply(a)
        return s

    def _street_closed(self) -> bool:
        if self.committed[0] != self.committed[1]:
            # Only an all-in player can be left owing nothing more.
            return False
        return all(self.acted) or self.is_all_in(0) or self.is_all_in(1)

    def _next_street(self) -> None:
        all_in = self.is_all_in(0) or self.is_all_in(1)
        self.street = RIVER + 1 if all_in else self.street + 1  # run it out
        self.acted = [False, False]
        self.min_raise_inc = self.config.big_blind
        self.to_act = 1 - self.button  # big blind acts first postflop

    # ------------------------------------------------------------- results
    def utility(self, player: int) -> int:
        """Chips won by ``player`` at a terminal state."""
        assert self.is_terminal
        o = 1 - player
        if self.folded == player:
            return -self.committed[player]
        if self.folded == o:
            return self.committed[o]
        mine = evaluate(np.array(self.cards.hole[player] + self.cards.board))
        theirs = evaluate(np.array(self.cards.hole[o] + self.cards.board))
        if mine > theirs:
            return self.committed[o]
        if mine < theirs:
            return -self.committed[player]
        return 0

    # ------------------------------------------------------------- display
    def acpc_betting(self) -> str:
        streets = [self.history[s] for s in range(min(self.street, RIVER) + 1)]
        return "/".join("".join(a.acpc() for a in h) for h in streets)

    def __str__(self) -> str:
        return (
            f"[{STREET_NAMES[min(self.street, RIVER)]}] board={cards_to_str(self.board)} "
            f"committed={self.committed} to_act={self.to_act} betting={self.acpc_betting()}"
        )
