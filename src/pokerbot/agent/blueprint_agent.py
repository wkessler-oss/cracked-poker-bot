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
*desynced* for the rest of the hand (``desyncs`` counts these hands).  On a
street without search it then checks/calls (``fallbacks`` counts those hands).

Search (``search_iters > 0``) runs on the streets in ``search_streets``.  The
agent tracks public beliefs (a weight per hole combo for each seat),
multiplying them by the probability of every action under the strategy that
was being played (blueprint or subgame).  On a search street it solves a
subgame rooted at the real state (real pot, real stacks) from those beliefs
and plays the subgame's average strategy:

* river: the whole river, exact CFR+ (``search/subgame.py``);
* flop/turn: the rest of the street, with blueprint continuation values at
  the next street (``search/depth_limited.py``).  With ``flop_search =
  "off-tree"`` the flop is searched only once the opponent has raised a
  size far from the blueprint's (on the flop or preflop) or the tree has
  lost the hand; otherwise the blueprint plays the flop.

While the opponent stays inside the subgame's action set the agent follows
it; any other opponent action is translated for the belief update and the
subgame is re-solved from the new real state.  The blueprint pointer keeps
following the hand by translation, to anchor later subgames' leaves.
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
from ..game import FLOP, RIVER, TURN, Action, ActionType, Deal, HUNLState
from ..search.depth_limited import DepthLimitedSubgame
from ..search.subgame import Subgame
from .translation import bet_fraction, translate_raise

_DUMMY = Deal(hole=((0, 1), (2, 3)), board=(4, 5, 6, 7, 8))
NUM_HOLES = len(HOLE_CARDS)
OFF_TREE = 0.1  # an opponent bet whose pot fraction is >10% from its translation is off-tree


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
                 river_abstraction: ActionAbstraction = SEARCH_RIVER,
                 search_streets: tuple[int, ...] = (RIVER,), flop_search: str = "off-tree",
                 k_cont: int = 4, runouts: int = 1, time_margin: float | None = None,
                 name: str | None = None):
        """``search_iters`` > 0 turns on search for ``search_streets``.

        ``search_seconds`` is a hard per-decision limit, measured from entering
        ``act``: the solver runs one iteration at a time and never starts one
        predicted to end later than ``search_seconds - time_margin`` (default
        margin: 5% of the limit, at least 20 ms).  If not even one iteration
        fits, the agent checks/calls.  ``flop_search`` is "off-tree" or
        "always"; ``k_cont`` and ``runouts`` configure depth-limited subgames."""
        if flop_search not in ("off-tree", "always"):
            raise ValueError("flop_search must be 'off-tree' or 'always'")
        if blueprint.cards is None:
            raise ValueError("the agent needs a real-HUNL blueprint (card abstraction)")
        self.bp = blueprint
        self.tree = blueprint.tree
        self.rng = random.Random(seed)
        self.search_iters = search_iters
        self.search_seconds = search_seconds
        self.average = average
        self.river_abstraction = river_abstraction
        self.search_streets = tuple(search_streets)
        self.flop_search = flop_search
        self.k_cont, self.runouts = k_cont, runouts
        if search_seconds is not None and time_margin is None:
            time_margin = max(0.02, 0.05 * search_seconds)
        self.time_margin = time_margin or 0.0
        self.card_args = blueprint.cards.numba_args()
        self.name = name or ("blueprint+search" if search_iters else "blueprint")
        # counters over the agent's lifetime
        self.hands = 0
        self.desyncs = 0  # hands where the blueprint tree lost the real hand
        self.fallbacks = 0  # hands where that made the agent check/call
        self.translated = 0  # opponent raises that were off the tree's sizes
        self.solves = 0
        self.solves_by_street = [0, 0, 0, 0]
        self.solve_seconds = 0.0
        self.solve_iterations = 0
        self.timeouts = 0  # decisions where no solver iteration fitted the limit
        self.max_decision_seconds = 0.0

    def warmup(self) -> None:
        """Compile the numba code paths (a few seconds) before the first timed decision."""
        board = Deal.sample(random.Random(0)).board
        self.bp.cards.bucket(RIVER, (0, 1) if 0 not in board and 1 not in board else (2, 3), board)
        if self.search_iters:
            state = HUNLState.new_hand(self.bp.tree.config, _DUMMY, 0)
            while state.street < RIVER:
                if state.street == TURN and set(self.search_streets) & {FLOP, TURN}:
                    DepthLimitedSubgame(state, np.ones((2, NUM_HOLES)), self.bp, searcher=0, board=board,
                                        k_cont=self.k_cont, runouts=self.runouts).solve(2)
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
        self.fell_back = False
        self.offtree = -1  # last street on which the opponent raised off-tree
        self.beliefs = np.ones((2, NUM_HOLES))  # per real seat
        self._bucket_cache: dict = {}
        self.sub: Subgame | DepthLimitedSubgame | None = None
        self.sub_node = 0
        self.sub_street = -1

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

    def _track(self, action: Action) -> None:
        """Move the blueprint pointer along a real action, without beliefs."""
        if not self._in_sync():
            self._desync()
            return
        e = translate_action(self.tree, self.node, self.real, action, self.rng)
        if e is None:
            self._desync()
        else:
            self.node = int(self.tree.child[self.tree.child_start[self.node] + e])

    def _sub_live(self) -> bool:
        return self.sub is not None and self.sub_street == self.real.street

    def _is_off_tree(self, e: int, action: Action) -> bool:
        edges, fracs, _ = _edge_fractions(self.tree, self.node, self.real.config.stack)
        f = fracs[edges.index(e)]
        return abs(bet_fraction(self.real, action.amount) - f) > OFF_TREE * f

    def _observe_opponent(self, action: Action, board) -> None:
        real = self.real
        if self._sub_live():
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
            self._track(action)
            return
        self.sub = None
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
                if self._is_off_tree(e, action):
                    self.offtree = real.street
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
        deadline = t0 + self.search_seconds - self.time_margin if self.search_seconds else None
        self._sync(view)
        hole = view.cards.hole[self.seat]
        board = view.board
        real = self.real
        if self.sub is not None and not self._sub_live():
            self.sub = None
        if self._use_search():
            action = self._act_search(hole, board, deadline)
            self._track(action)
        elif self._in_sync():
            node = self.node
            bucket = self.bp.cards.bucket(real.street, hole, board)
            probs = self.bp.strategy(node, bucket, self.average)
            e = self.rng.choices(range(len(probs)), weights=probs)[0]
            action = real_action(self.tree, node, e, real)
            self._advance_blueprint(e, view.cards.board)
        else:
            self._desync()
            if not self.fell_back:
                self.fell_back = True
                self.fallbacks += 1
            action = Action.call()
        real.apply(action)
        self.seen += 1
        self.max_decision_seconds = max(self.max_decision_seconds, time.perf_counter() - t0)
        return action

    def _use_search(self) -> bool:
        st = self.real.street
        if not self.search_iters or st not in self.search_streets:
            return False
        if st == FLOP and self.flop_search == "off-tree":
            # search once the tree no longer matches the hand: an off-tree raise
            # earlier in the hand (the tree's pot is then wrong) or a lost pointer
            return self._sub_live() or self.offtree >= 0 or not self._in_sync()
        return True

    def _anchor(self) -> int:
        t, n = self.tree, self.node
        ok = not self.desynced and t.kind[n] == DECISION and int(t.street[n]) == self.real.street
        return n if ok else -1

    def _solve(self, board, deadline: float | None) -> None:
        real = self.real
        ranges = self.beliefs.copy()
        if real.street == RIVER:
            sub = Subgame(real, ranges, self.river_abstraction, board=np.asarray(board, np.int64))
        else:
            sub = DepthLimitedSubgame(real, ranges, self.bp, searcher=self.seat, board=board,
                                      anchor=self._anchor(), k_cont=self.k_cont,
                                      runouts=self.runouts, rng=self.rng)
        # normalise each seat's range over board-compatible hands; an
        # impossible history (belief all zero) falls back to uniform
        for p in range(2):
            tot = sub.ranges[p].sum()
            if tot > 0:
                sub.ranges[p] /= tot
            else:
                sub.ranges[p, sub.order] = 1.0 / sub.n_valid
        t0 = time.perf_counter()
        if deadline is None:
            sub.solve(self.search_iters)
        else:
            # one iteration at a time; stop before one that is predicted to
            # cross the deadline (1.5x the slowest of the last five)
            recent: list[float] = []
            while sub.iterations < self.search_iters:
                now = time.perf_counter()
                if now >= deadline or (recent and now + 1.5 * max(recent[-5:]) > deadline):
                    break
                sub.solve(1)
                recent.append(time.perf_counter() - now)
        self.solves += 1
        self.solves_by_street[real.street] += 1
        self.solve_iterations += sub.iterations
        self.solve_seconds += time.perf_counter() - t0
        self.sub, self.sub_node, self.sub_street = sub, 0, real.street

    def _act_search(self, hole, board, deadline: float | None) -> Action:
        if self.sub is None:
            self._solve(board, deadline)
            if self.sub.iterations == 0:  # nothing fitted the time limit
                self.sub = None
                self.timeouts += 1
                return Action.call()
        t, n = self.sub.tree, self.sub_node
        h = hole_index(*hole)
        probs = self.sub.strategy(n)[h]
        e = self.rng.choices(range(len(probs)), weights=probs)[0]
        amt = int(t.edge_amount[t.child_start[n] + e])
        action = Action.fold() if amt < 0 else Action.call() if amt == 0 else Action.raise_to(amt)
        self.beliefs[self.seat] *= self.sub.strategy(n)[:, e]
        self.sub_node = int(t.child[t.child_start[n] + e])
        return action
