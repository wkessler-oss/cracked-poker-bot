"""Small benchmark games with exactly computable equilibria.

They implement the minimal extensive-form interface that the reference
solver (``mccfr.py``) and the exact best response (``exploitability.py``)
use.  States are immutable tuples, so they double as dictionary keys.

Interface (``Game``):
    root() -> state
    is_terminal(s), is_chance(s), player(s)
    actions(s) -> list of actions (player nodes)
    chance_outcomes(s) -> list of (outcome, prob)
    next(s, a) -> state
    utility(s, p) -> float  (zero-sum: utility(s, 1) == -utility(s, 0))
    infoset(s) -> hashable key for the acting player's information set
"""
from __future__ import annotations

from itertools import permutations


class Kuhn:
    """3-card Kuhn poker.  Game value for player 0 is -1/18."""

    CARDS = (0, 1, 2)  # J Q K
    name = "kuhn"

    # state = (cards tuple or None, history string)
    def root(self):
        return (None, "")

    def is_chance(self, s):
        return s[0] is None

    def chance_outcomes(self, s):
        deals = list(permutations(self.CARDS, 2))
        return [(d, 1.0 / len(deals)) for d in deals]

    def is_terminal(self, s):
        h = s[1]
        return h in ("pp", "bb", "bp", "pbp", "pbb")

    def player(self, s):
        return len(s[1]) % 2

    def actions(self, s):
        return ["p", "b"]

    def next(self, s, a):
        if s[0] is None:
            return (a, "")
        return (s[0], s[1] + a)

    def utility(self, s, p):
        cards, h = s
        if h in ("bp", "pbp"):  # someone folded to a bet
            winner = 0 if h == "bp" else 1
            u0 = 1 if winner == 0 else -1
        else:
            stake = 2 if "b" in h else 1
            u0 = stake if cards[0] > cards[1] else -stake
        return u0 if p == 0 else -u0

    def infoset(self, s):
        return (s[0][self.player(s)], s[1])


class Leduc:
    """Leduc hold'em: 6 cards (J,Q,K x2), ante 1, bets 2 then 4, 2 raises max.

    Game value for player 0 is about -0.0856.
    """

    name = "leduc"
    RANKS = 3
    DECK = (0, 0, 1, 1, 2, 2)
    BET = (2, 4)
    MAX_RAISES = 2

    # state = (private (c0, c1) or None, board or None, rounds tuple of strings)
    def root(self):
        return (None, None, ("",))

    def _round_done(self, h):
        return h in ("cc",) or (len(h) >= 2 and h[-1] == "c" and "r" in h)

    def is_chance(self, s):
        priv, board, rounds = s
        if priv is None:
            return True
        return board is None and len(rounds) == 1 and self._round_done(rounds[0])

    def chance_outcomes(self, s):
        priv, board, rounds = s
        if priv is None:
            out = {}
            for i in range(6):
                for j in range(6):
                    if i != j:
                        k = (self.DECK[i], self.DECK[j])
                        out[k] = out.get(k, 0) + 1
            n = sum(out.values())
            return [(k, v / n) for k, v in out.items()]
        remaining = list(self.DECK)
        remaining.remove(priv[0])
        remaining.remove(priv[1])
        out = {}
        for c in remaining:
            out[c] = out.get(c, 0) + 1
        return [(c, v / len(remaining)) for c, v in out.items()]

    def is_terminal(self, s):
        priv, board, rounds = s
        h = rounds[-1]
        if h.endswith("f"):
            return True
        return len(rounds) == 2 and self._round_done(h)

    def player(self, s):
        return len(s[2][-1].replace("f", "")) % 2

    def actions(self, s):
        h = s[2][-1]
        raises = h.count("r")
        facing = raises > 0 and h[-1] == "r"
        acts = []
        if facing:
            acts.append("f")
        acts.append("c")
        if raises < self.MAX_RAISES:
            acts.append("r")
        return acts

    def next(self, s, a):
        priv, board, rounds = s
        if priv is None:
            return (a, None, rounds)
        if self.is_chance(s):
            return (priv, a, rounds + ("",))
        return (priv, board, rounds[:-1] + (rounds[-1] + a,))

    def _contributions(self, rounds):
        c = [1, 1]
        for r, h in enumerate(rounds):
            p = 0
            for a in h:
                if a == "c":
                    c[p] = max(c)
                elif a == "r":
                    c[p] = max(c) + self.BET[r]
                p ^= 1
        return c

    def utility(self, s, p):
        priv, board, rounds = s
        c = self._contributions(rounds)
        h = rounds[-1]
        if h.endswith("f"):
            folder = (len(h) - 1) % 2
            u0 = -c[0] if folder == 0 else c[1]
        else:
            def strength(card):
                return 10 + card if card == board else card
            s0, s1 = strength(priv[0]), strength(priv[1])
            u0 = c[1] if s0 > s1 else (-c[0] if s0 < s1 else 0)
        return u0 if p == 0 else -u0

    def infoset(self, s):
        priv, board, rounds = s
        return (priv[self.player(s)], board, rounds)
