"""No-limit hold'em rules for 2-6 players with individual stacks.

The heads-up engine (``game.HUNLState``) assumes two equal stacks; this one
is for ring games such as six-max:

* Blinds: with 3+ players the seat after the button posts the small blind
  and the next one the big blind, and the seat after the big blind acts
  first preflop.  Heads-up the button posts the small blind and acts first
  preflop.  Postflop the first active seat after the button acts first.
* Raises are "raise to" amounts for the street.  A full raise is at least
  the previous raise increment (and at least one big blind).  A shorter
  all-in is allowed but does not reopen the betting: a player who already
  acted since the last full raise may then only call or fold.
* Side pots: each level of commitment is contested by the players still in
  the hand who reached it; ties split, odd chips go to the first winner
  after the button.

Actions reuse ``game.Action`` (fold / call-or-check / raise_to).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..evaluator import evaluate
from ..game import Action, ActionType

PREFLOP, FLOP, TURN, RIVER = range(4)
BOARD_SEEN = (0, 3, 4, 5)


@dataclass(frozen=True)
class TableConfig:
    small_blind: int = 10
    big_blind: int = 20


@dataclass
class TableState:
    """One hand at a table.  Seats are 0..n-1; everyone dealt in has chips."""

    config: TableConfig
    stacks: list[int]  # chips at the start of the hand
    button: int
    hole: list[tuple[int, int]]  # per seat; (-1, -1) if unknown to the viewer
    board: tuple[int, ...]  # five cards (-1 for unknown)
    committed: list[int] = field(default_factory=list)  # whole hand
    street_bet: list[int] = field(default_factory=list)  # this street
    folded: list[bool] = field(default_factory=list)
    acted: list[bool] = field(default_factory=list)  # since the last full raise
    street: int = PREFLOP
    to_act: int = -1
    last_raise_inc: int = 0
    history: list[list[tuple[int, Action]]] = field(default_factory=lambda: [[], [], [], []])
    finished: bool = False

    # ------------------------------------------------------------ setup
    @classmethod
    def new_hand(cls, config: TableConfig, stacks, button: int, hole, board) -> "TableState":
        n = len(stacks)
        if not 2 <= n <= 6 or any(s <= 0 for s in stacks):
            raise ValueError("2-6 players, each with chips")
        s = cls(config=config, stacks=list(stacks), button=button, hole=list(hole), board=tuple(board))
        s.committed, s.street_bet = [0] * n, [0] * n
        s.folded, s.acted = [False] * n, [False] * n
        sb, bb = s.blind_seats()
        s._post(sb, config.small_blind)
        s._post(bb, config.big_blind)
        s.last_raise_inc = config.big_blind
        s.to_act = s._next_to_act(bb)
        if s.to_act < 0:  # everyone all-in from the blinds
            s._end_street()
        return s

    @property
    def n(self) -> int:
        return len(self.stacks)

    def blind_seats(self) -> tuple[int, int]:
        if self.n == 2:
            return self.button, (self.button + 1) % 2
        return (self.button + 1) % self.n, (self.button + 2) % self.n

    def _post(self, seat: int, amount: int) -> None:
        amt = min(amount, self.stacks[seat])
        self.committed[seat] += amt
        self.street_bet[seat] += amt

    def clone(self) -> "TableState":
        c = TableState(config=self.config, stacks=list(self.stacks), button=self.button,
                       hole=list(self.hole), board=self.board)
        c.committed, c.street_bet = list(self.committed), list(self.street_bet)
        c.folded, c.acted = list(self.folded), list(self.acted)
        c.street, c.to_act, c.last_raise_inc = self.street, self.to_act, self.last_raise_inc
        c.history = [list(h) for h in self.history]
        c.finished = self.finished
        return c

    # ------------------------------------------------------------ queries
    @property
    def pot(self) -> int:
        return sum(self.committed)

    def remaining(self, seat: int) -> int:
        return self.stacks[seat] - self.committed[seat]

    def all_in(self, seat: int) -> bool:
        return self.remaining(seat) == 0

    def in_hand(self) -> list[int]:
        return [i for i in range(self.n) if not self.folded[i]]

    def active(self) -> list[int]:
        """Seats still in the hand that can act (not folded, not all-in)."""
        return [i for i in range(self.n) if not self.folded[i] and not self.all_in(i)]

    def max_bet(self) -> int:
        return max(self.street_bet)

    def to_call(self, seat: int | None = None) -> int:
        seat = self.to_act if seat is None else seat
        return min(self.max_bet() - self.street_bet[seat], self.remaining(seat))

    def visible_board(self) -> tuple[int, ...]:
        return self.board[: BOARD_SEEN[min(self.street, RIVER)]]

    def can_fold(self) -> bool:
        return self.to_call() > 0

    def raise_bounds(self) -> tuple[int, int] | None:
        """Legal raise-to range (street amounts) for the player to act, or None."""
        p = self.to_act
        top = self.max_bet()
        hi = self.street_bet[p] + self.remaining(p)
        if hi <= top or self.acted[p]:
            return None  # cannot raise: short, or betting not reopened
        others = [i for i in self.active() if i != p]
        if not others:
            return None  # nobody left to bet against
        lo = top + max(self.last_raise_inc, self.config.big_blind)
        return (min(lo, hi), hi)

    def legal(self, a: Action) -> bool:
        if self.finished:
            return False
        if a.kind == ActionType.FOLD:
            return self.can_fold()
        if a.kind == ActionType.CALL:
            return True
        b = self.raise_bounds()
        return b is not None and b[0] <= a.amount <= b[1]

    # ------------------------------------------------------------ transitions
    def apply(self, a: Action) -> None:
        if not self.legal(a):
            raise ValueError(f"illegal action {a!r} by seat {self.to_act} on street {self.street}")
        p = self.to_act
        self.history[self.street].append((p, a))
        if a.kind == ActionType.FOLD:
            self.folded[p] = True
        elif a.kind == ActionType.CALL:
            amt = self.to_call(p)
            self.committed[p] += amt
            self.street_bet[p] += amt
        else:
            top = self.max_bet()
            inc = a.amount - top
            if inc >= max(self.last_raise_inc, self.config.big_blind):  # full raise reopens
                self.last_raise_inc = inc
                self.acted = [False] * self.n
            add = a.amount - self.street_bet[p]
            self.committed[p] += add
            self.street_bet[p] += add
        self.acted[p] = True
        if len(self.in_hand()) == 1:
            self.finished = True
            self.to_act = -1
            return
        nxt = self._next_to_act(p)
        if nxt < 0:
            self._end_street()
        else:
            self.to_act = nxt

    def _needs_action(self, seat: int) -> bool:
        if self.folded[seat] or self.all_in(seat):
            return False
        return not self.acted[seat] or self.street_bet[seat] < self.max_bet()

    def _next_to_act(self, after: int) -> int:
        act = self.active()
        if len(act) == 1 and self.street_bet[act[0]] >= self.max_bet():
            return -1  # the last player with chips has nothing to respond to
        for k in range(1, self.n + 1):
            s = (after + k) % self.n
            if self._needs_action(s):
                return s
        return -1

    def _end_street(self) -> None:
        if len(self.active()) <= 1 or self.street == RIVER:
            self.street = RIVER  # run out the board
            self.finished = True
            self.to_act = -1
            return
        self.street += 1
        self.street_bet = [0] * self.n
        self.acted = [False] * self.n
        self.last_raise_inc = self.config.big_blind
        self.to_act = self._next_to_act(self.button)
        if self.to_act < 0:
            self._end_street()

    # ------------------------------------------------------------ results
    def payoffs(self) -> list[int]:
        """Net chips won by each seat (sums to zero).  Needs every remaining
        player's hole cards and the full board."""
        assert self.finished
        n = self.n
        alive = self.in_hand()
        won = [0] * n
        if len(alive) == 1:
            won[alive[0]] = self.pot
        else:
            strength = {}
            for s in alive:
                strength[s] = evaluate(np.array(list(self.hole[s]) + list(self.board), np.int64))
            levels = sorted(set(self.committed[s] for s in alive))
            prev = 0
            for lvl in levels:
                pot = sum(min(c, lvl) - min(c, prev) for c in self.committed)
                contenders = [s for s in alive if self.committed[s] >= lvl]
                best = max(strength[s] for s in contenders)
                winners = [s for s in contenders if strength[s] == best]
                share, odd = divmod(pot, len(winners))
                for s in winners:
                    won[s] += share
                for k in range(1, n + 1):  # odd chips: first winner after the button
                    s = (self.button + k) % n
                    if odd and s in winners:
                        won[s] += odd
                        break
                prev = lvl
            # chips committed above every live player's level (only folded
            # players can be there) go back to nobody: return them
            excess = sum(max(0, c - levels[-1]) for c in self.committed)
            if excess:
                top = max(alive, key=lambda s: self.committed[s])
                won[top] += excess
        return [won[i] - self.committed[i] for i in range(n)]
