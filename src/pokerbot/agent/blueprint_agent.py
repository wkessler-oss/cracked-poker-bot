"""The real-game agent: blueprint play with action translation, plus optional
real-time river search.

The blueprint lives in an abstract betting tree (button = seat 0, a few pot
fractions per street).  In the real game the opponent may bet any amount, so
the agent keeps a pointer ``node`` into the tree and moves it as follows:

* opponent fold / call  -> the tree's fold / call edge;
* opponent raise        -> one of the tree's raise edges, chosen by
  pseudo-harmonic translation of the real pot fraction (``translation.py``);
  a real all-in maps to the tree's all-in edge;
* own action            -> the edge it sampled.  Abstract raises are
  re-expressed as the same pot fraction of the *real* pot, so the bot's real
  bets stay proportionate even after the opponent went off-tree.

If the tree cannot follow the real game (the opponent raised where the tree
allows no more raises, or the tree thinks the hand is over), the agent is
*desynced* for the rest of the hand and falls back to checking/calling.
``desyncs`` counts these hands.

River search (``search_iters > 0``): the agent tracks public beliefs (a
weight per hole combo for each seat), multiplying them by the blueprint's
action probabilities for every action along the way.  On reaching the river
it solves a subgame rooted at the real state (real pot, real stacks) with
CFR+ from those beliefs and plays the subgame's average strategy.  While the
opponent stays inside the subgame's richer action set the agent follows it;
an off-tree opponent bet is translated for the belief update and the subgame
is re-solved from the new real state.
"""
from __future__ import annotations

import random
import time

import numpy as np

from ..abstraction.betting_tree import DECISION, SEARCH_RIVER, ActionAbstraction, BettingTree
from ..abstraction.buckets import all_buckets
from ..abstraction.equity import HOLE_CARDS
from ..abstraction.isomorphism import hole_index
from ..eval.arena import Agent
from ..game import RIVER, Action, ActionType, Deal, HUNLState
from ..search.subgame import Subgame
from .translation import bet_fraction, translate_raise

_DUMMY = Deal(hole=((0, 1), (2, 3)), board=(4, 5, 6, 7, 8))
NUM_HOLES = len(HOLE_CARDS)


def _edge_fractions(tree: BettingTree, node: int, stack: int) -> tuple[list[int], list[float], int]:
    """Raise edges at ``node``: (edge indices, pot fractions, index of the
    all-in edge in those lists or -1)."""
    c = tree.committed[node]
    top, pot = int(max(c)), int(c[0] + c[1])
    to_call = top - int(min(c))
    s, k = int(tree.child_start[node]), int(tree.num_children[node])
    edges, fracs, allin = [], [], -1
    for e in range(k):
        amt = int(tree.edge_amount[s + e])
        if amt > 0:
            if amt >= stack:
                allin = len(edges)
            edges.append(e)
            fracs.append((amt - top) / (pot + to_call))
    return edges, fracs, allin


def translate_action(tree: BettingTree, node: int, real: HUNLState, action: Action,
                     rng: random.Random) -> int | None:
    """Edge of ``tree`` at ``node`` that the real ``action`` (taken in state
    ``real``) maps to, or None if the tree has no counterpart."""
    s, k = int(tree.child_start[node]), int(tree.num_children[node])
    amounts = tree.edge_amount[s : s + k]
    if action.kind == ActionType.FOLD:
        hit = np.flatnonzero(amounts == -1)
        return int(hit[0]) if len(hit) else None
    if action.kind == ActionType.CALL:
        return int(np.flatnonzero(amounts == 0)[0])
    edges, fracs, allin = _edge_fractions(tree, node, real.config.stack)
    if not edges:
        return None
    if allin >= 0 and action.amount >= real.config.stack:
        return edges[allin]
    return edges[translate_raise(bet_fraction(real, action.amount), fracs, rng)]


def real_action(tree: BettingTree, node: int, e: int, real: HUNLState) -> Action:
    """The abstract edge ``e`` at ``node`` as a legal action in the real state."""
    amt = int(tree.edge_amount[tree.child_start[node] + e])
    if amt < 0:
        return Action.fold() if real.can_fold() else Action.call()
    if amt == 0:
        return Action.call()
    bounds = real.raise_bounds()
    if bounds is None:
        return Action.call()
    lo, hi = bounds
    if amt >= real.config.stack:
        return Action.raise_to(hi)
    c = tree.committed[node]
    top, pot = int(max(c)), int(c[0] + c[1])
    f = (amt - top) / (pot + (top - int(min(c))))
    target = max(real.committed) + f * (real.pot + real.to_call())
    return Action.raise_to(int(min(max(round(target), lo), hi)))


class BlueprintAgent(Agent):
    def __init__(self, blueprint, seed: int = 0, *, search_iters: int = 0,
                 search_seconds: float | None = None, average: bool = True,
                 river_abstraction: ActionAbstraction = SEARCH_RIVER, name: str | None = None):
        """``search_iters`` > 0 turns on river search; ``search_seconds``
        additionally caps each solve's wall time (it stops after the chunk
        that crosses the budget)."""
        if blueprint.cards is None:
            raise ValueError("the agent needs a real-HUNL blueprint (card abstraction)")
        self.bp = blueprint
        self.tree = blueprint.tree
        self.rng = random.Random(seed)
        self.search_iters = search_iters
        self.search_seconds = search_seconds
        self.average = average
        self.river_abstraction = river_abstraction
        self.card_args = blueprint.cards.numba_args()
        self.name = name or ("blueprint+search" if search_iters else "blueprint")
        # counters over the agent's lifetime
        self.hands = 0
        self.desyncs = 0
        self.translated = 0  # opponent raises that were off the tree's sizes
        self.solves = 0
        self.solve_seconds = 0.0
        self.max_decision_seconds = 0.0

    def warmup(self) -> None:
        """Compile the numba code paths (a few seconds) before the first timed decision."""
        board = Deal.sample(random.Random(0)).board
        self.bp.cards.bucket(RIVER, (0, 1) if 0 not in board and 1 not in board else (2, 3), board)
        if self.search_iters:
            state = HUNLState.new_hand(self.bp.tree.config, _DUMMY, 0)
            while state.street < RIVER:
                state.apply(Action.call())
            Subgame(state, np.ones((2, NUM_HOLES)), self.river_abstraction,
                    board=np.asarray(board, np.int64)).solve(2)
            all_buckets(RIVER, np.asarray(board, np.int64), HOLE_CARDS, *self.card_args)

    # ------------------------------------------------------------ hand state
    def new_hand(self, seat: int, button: int) -> None:
        self.hands += 1
        self.seat, self.button = seat, button
        self.real: HUNLState | None = None  # betting-only replica of the real hand
        self.seen = 0  # real actions already processed
        self.node = 0  # pointer into the blueprint tree
        self.desynced = False
        self.beliefs = np.ones((2, NUM_HOLES))  # per real seat
        self._bucket_cache: dict = {}
        self.sub: Subgame | None = None
        self.sub_node = 0

    def _seat_of(self, position: int) -> int:
        return position ^ self.button  # tree positions: 0 = button

    def _buckets(self, street: int, board) -> np.ndarray:
        key = (street, tuple(board))
        if key not in self._bucket_cache:
            b = np.full(5, -1, np.int64)
            b[: len(board)] = board
            self._bucket_cache[key] = all_buckets(street, b, HOLE_CARDS, *self.card_args)
        return self._bucket_cache[key]

    # ------------------------------------------------------------ syncing
    def _advance_blueprint(self, e: int, board) -> None:
        """Follow edge ``e`` at ``self.node``, updating the actor's belief."""
        node = self.node
        if self.search_iters:
            street = int(self.tree.street[node])
            rows = self.bp.strategy_rows(node, self._buckets(street, board[: (0, 3, 4, 5)[street]]),
                                         self.average)
            self.beliefs[self._seat_of(int(self.tree.player[node]))] *= rows[:, e]
        self.node = int(self.tree.child[self.tree.child_start[node] + e])

    def _desync(self) -> None:
        if not self.desynced:
            self.desynced = True
            self.desyncs += 1

    def _in_sync(self) -> bool:
        t, n = self.tree, self.node
        return (not self.desynced and t.kind[n] == DECISION
                and int(t.street[n]) == self.real.street
                and self._seat_of(int(t.player[n])) == self.real.to_act)

    def _observe_opponent(self, action: Action, board) -> None:
        real = self.real
        if self.sub is not None:  # inside a river subgame
            t, n = self.sub.tree, self.sub_node
            e = translate_action(t, n, real, action, self.rng)
            s = int(t.child_start[n])
            exact = e is not None and real.child(action).committed == list(t.committed[t.child[s + e]])
            if e is not None:
                self.beliefs[real.to_act] *= self.sub.strategy(n)[:, e]
            if exact:
                self.sub_node = int(t.child[s + e])
            else:
                self.sub = None  # off the subgame's tree: re-solve at the next decision
            return
        if not self._in_sync():
            self._desync()
            return
        e = translate_action(self.tree, self.node, real, action, self.rng)
        if e is None:
            self._desync()
            return
        if action.kind == ActionType.RAISE:
            amt = int(self.tree.edge_amount[self.tree.child_start[self.node] + e])
            if amt != action.amount:
                self.translated += 1
        self._advance_blueprint(e, board)

    def _sync(self, view: HUNLState) -> None:
        if self.real is None:
            self.real = HUNLState.new_hand(view.config, _DUMMY, view.button)
        flat = [a for street in view.history for a in street]
        for a in flat[self.seen :]:
            if self.real.to_act != self.seat:
                self._observe_opponent(a, view.cards.board)
            # own actions were already applied when chosen
            self.real.apply(a)
            self.seen += 1
        assert self.real.committed == view.committed and self.real.street == view.street

    # ------------------------------------------------------------ acting
    def act(self, view: HUNLState) -> Action:
        t0 = time.perf_counter()
        self._sync(view)
        hole = view.cards.hole[self.seat]
        board = view.board
        real = self.real
        if self.search_iters and real.street == RIVER:
            action = self._act_search(hole, board)
        elif self._in_sync():
            node = self.node
            bucket = self.bp.cards.bucket(real.street, hole, board)
            probs = self.bp.strategy(node, bucket, self.average)
            e = self.rng.choices(range(len(probs)), weights=probs)[0]
            action = real_action(self.tree, node, e, real)
            self._advance_blueprint(e, view.cards.board)
        else:
            self._desync()
            action = Action.call()
        real.apply(action)
        self.seen += 1
        self.max_decision_seconds = max(self.max_decision_seconds, time.perf_counter() - t0)
        return action

    def _solve(self, board) -> None:
        real = self.real
        board5 = np.asarray(board, np.int64)
        ranges = self.beliefs.copy()
        sub = Subgame(real, ranges, self.river_abstraction, board=board5)
        # normalise each seat's range over board-compatible hands; an
        # impossible history (belief all zero) falls back to uniform
        for p in range(2):
            tot = sub.ranges[p].sum()
            if tot > 0:
                sub.ranges[p] /= tot
            else:
                sub.ranges[p, sub.order] = 1.0 / sub.n_valid
        t0 = time.perf_counter()
        chunk = 25 if self.search_seconds else self.search_iters
        while sub.iterations < self.search_iters:
            sub.solve(min(chunk, self.search_iters - sub.iterations))
            if self.search_seconds and time.perf_counter() - t0 >= self.search_seconds:
                break
        self.solves += 1
        self.solve_seconds += time.perf_counter() - t0
        self.sub, self.sub_node = sub, 0

    def _act_search(self, hole, board) -> Action:
        if self.sub is None:
            self._solve(board)
        t, n = self.sub.tree, self.sub_node
        h = hole_index(*hole)
        probs = self.sub.strategy(n)[h]
        e = self.rng.choices(range(len(probs)), weights=probs)[0]
        amt = int(t.edge_amount[t.child_start[n] + e])
        action = Action.fold() if amt < 0 else Action.call() if amt == 0 else Action.raise_to(amt)
        self.beliefs[self.seat] *= self.sub.strategy(n)[:, e]
        self.sub_node = int(t.child[t.child_start[n] + e])
        return action
