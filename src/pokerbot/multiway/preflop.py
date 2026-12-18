"""Preflop blueprints for 2-6 player tables, by external-sampling MCCFR.

The game is the preflop betting round of an n-player table with equal
stacks.  When the betting ends with two or more players in the hand, the pot
goes to the best hand on a random board (no postflop betting).  That gives
every hand its full equity after the flop, which favours speculative hands
and the out-of-position player; postflop search corrects the play, but the
ranges reaching the flop inherit the bias.  (A later refinement: realised
equity from postflop play instead of raw equity.)

Positions: seat 0 acts first preflop and seat n-1 is the big blind (with
three or more players the button is seat n-3; heads-up seat 0 is the button
and small blind).  Hands are grouped into the 169 preflop classes.

Bet sizes are pot fractions per raise depth, as in the heads-up abstraction:
``raise_to = top + f * (pot + to_call)`` (street amounts); an open of 0.6
is 2.5bb from early position.  All-in is always available.

MCCFR: external sampling (the traverser explores all its actions, other
players and the board are sampled), regret matching, linear-CFR discounting
early on, the average strategy accumulated at sampled opponent nodes
(stochastically weighted averaging).  Batches run in parallel numba threads
on shared tables (Hogwild), each seeded from Python's ``random``.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numba as nb
import numpy as np

from ..abstraction.isomorphism import preflop_class
from ..evaluator import evaluate
from ..game import Action, ActionType
from .table import PREFLOP, TableConfig, TableState

DECISION, FOLDOUT, SHOWDOWN = 0, 1, 2
NUM_CLASSES = 169
BLINDS = TableConfig(50, 100)  # chips; one big blind = 100


@dataclass(frozen=True)
class PreflopAbstraction:
    # pot fractions per raise depth (0 = open, 1 = 3-bet, ...); deeper raises reuse the last entry
    sizes: tuple[tuple[float, ...], ...] = ((0.6,), (0.8,), (0.6,))
    max_raises: int = 4  # raises beyond the blinds; the last allowed raise is all-in only
    limp: bool = False  # open-limping (the small blind may always complete)
    limp_max_raises: int = 3  # the raise cap in a pot someone (other than the small blind) limped


def button_seat(n: int) -> int:
    return 0 if n == 2 else n - 3


def preflop_actions(state: TableState, abst: PreflopAbstraction) -> list[Action]:
    acts = []
    if state.can_fold():
        acts.append(Action.fold())
    depth = sum(a.kind == ActionType.RAISE for _, a in state.history[PREFLOP])
    unraised = depth == 0
    p = state.to_act
    sb = state.blind_seats()[0]
    facing_bb_only = unraised and state.to_call() > 0
    if not facing_bb_only or abst.limp or p == sb:
        acts.append(Action.call())  # (the small blind may always complete)
    cap = abst.max_raises
    if abst.limp and _limped(state, sb):
        cap = min(cap, abst.limp_max_raises)
    b = state.raise_bounds()
    if b is None or depth >= cap:
        return acts
    lo, hi = b
    targets = {hi}
    if depth < cap - 1:
        top = state.max_bet()
        pot_after_call = state.pot + state.to_call()
        for f in abst.sizes[min(depth, len(abst.sizes) - 1)]:
            targets.add(int(min(max(round(top + f * pot_after_call), lo), hi)))
    acts.extend(Action.raise_to(t) for t in sorted(targets))
    return acts


def _limped(state: TableState, sb: int) -> bool:
    """Whether a player other than the small blind called the big blind before any raise."""
    for s, a in state.history[PREFLOP]:
        if a.kind == ActionType.RAISE:
            return False
        if a.kind == ActionType.CALL and s != sb:
            return True
    return False


@dataclass
class PreflopTree:
    n: int
    stack: int
    abstraction: PreflopAbstraction
    kind: np.ndarray
    player: np.ndarray
    committed: np.ndarray  # (N, n)
    in_hand: np.ndarray  # (N, n) bool
    child_start: np.ndarray
    num_children: np.ndarray
    child: np.ndarray
    edge_amount: np.ndarray  # -1 fold, 0 call/check, else raise-to (street amount)

    @property
    def num_nodes(self) -> int:
        return len(self.kind)

    def root_state(self) -> TableState:
        n = self.n
        return TableState.new_hand(BLINDS, [self.stack] * n, button_seat(n),
                                   [(2 * i, 2 * i + 1) for i in range(n)], tuple(range(40, 45)))

    def stats(self) -> dict:
        d = self.kind == DECISION
        return {"nodes": self.num_nodes, "decisions": int(d.sum()),
                "action_slots": int(self.num_children[d].sum())}


def build_preflop_tree(n: int, stack_bb: int = 100,
                       abst: PreflopAbstraction = PreflopAbstraction()) -> PreflopTree:
    stack = stack_bb * BLINDS.big_blind
    kind, player, committed, in_hand, edges = [], [], [], [], []

    def add(s: TableState) -> int:
        nid = len(kind)
        committed.append(list(s.committed))
        in_hand.append([not f for f in s.folded])
        edges.append([])
        if s.finished or s.street > PREFLOP:
            kind.append(FOLDOUT if len(s.in_hand()) == 1 else SHOWDOWN)
            player.append(-1)
            return nid
        kind.append(DECISION)
        player.append(s.to_act)
        for a in preflop_actions(s, abst):
            c = s.clone()
            c.apply(a)
            cid = add(c)
            amt = -1 if a.kind == ActionType.FOLD else (0 if a.kind == ActionType.CALL else a.amount)
            edges[nid].append((amt, cid))
        return nid

    tree = PreflopTree(n, stack, abst, None, None, None, None, None, None, None, None)
    add(tree.root_state())
    num_children = np.array([len(e) for e in edges], np.int32)
    child_start = np.zeros(len(kind), np.int64)
    np.cumsum(num_children[:-1], out=child_start[1:])
    flat = [x for e in edges for x in e]
    tree.kind = np.array(kind, np.int8)
    tree.player = np.array(player, np.int8)
    tree.committed = np.array(committed, np.int64)
    tree.in_hand = np.array(in_hand, np.bool_)
    tree.child_start = child_start
    tree.num_children = num_children
    tree.child = np.array([c for _, c in flat], np.int64)
    tree.edge_amount = np.array([a for a, _ in flat], np.int64)
    return tree


# --------------------------------------------------------------- MCCFR kernel
@nb.njit(cache=True, inline="always")
def _strategy(regret, base, k, out):
    tot = 0.0
    for a in range(k):
        x = regret[base + a]
        out[a] = x if x > 0.0 else 0.0
        tot += out[a]
    for a in range(k):
        out[a] = out[a] / tot if tot > 0.0 else 1.0 / k


@nb.njit
def _traverse(node, p, tarr, off, regret, ssum, cls, strength, buf, depth):
    kind, player, committed, in_hand, cs, nc, child = tarr
    kd = kind[node]
    if kd != DECISION:
        n = committed.shape[1]
        pot = 0.0
        for i in range(n):
            pot += committed[node, i]
        mine = committed[node, p]
        if not in_hand[node, p]:
            return -float(mine)
        if kd == FOLDOUT:
            return pot - mine
        best = -1
        cnt = 0
        for i in range(n):
            if in_hand[node, i]:
                if strength[i] > best:
                    best = strength[i]
                    cnt = 1
                elif strength[i] == best:
                    cnt += 1
        return pot / cnt - mine if strength[p] == best else -float(mine)
    q = player[node]
    k = nc[node]
    base = off[node] + cls[q] * k
    sig = buf[depth, 0]
    _strategy(regret, base, k, sig)
    if q == p:
        vals = buf[depth, 1]
        v = 0.0
        for a in range(k):
            vals[a] = _traverse(child[cs[node] + a], p, tarr, off, regret, ssum, cls, strength, buf,
                                depth + 1)
            v += sig[a] * vals[a]
        for a in range(k):
            regret[base + a] += vals[a] - v
        return v
    for a in range(k):
        ssum[base + a] += sig[a]
    x = np.random.random()
    acc = 0.0
    pick = k - 1
    for a in range(k):
        acc += sig[a]
        if x < acc:
            pick = a
            break
    return _traverse(child[cs[node] + pick], p, tarr, off, regret, ssum, cls, strength, buf, depth + 1)


@nb.njit
def _deal(n, cards, cls, strength, seven):
    # partial Fisher-Yates for 2n + 5 cards
    deck = np.arange(52)
    m = 2 * n + 5
    for i in range(m):
        j = i + int(np.random.random() * (52 - i))
        t = deck[i]
        deck[i] = deck[j]
        deck[j] = t
    for i in range(m):
        cards[i] = deck[i]
    for j in range(5):
        seven[2 + j] = cards[2 * n + j]
    for i in range(n):
        a, b = cards[2 * i], cards[2 * i + 1]
        cls[i] = preflop_class(a, b)
        seven[0] = a
        seven[1] = b
        strength[i] = evaluate(seven)


@nb.njit(parallel=True)
def _batch(seeds, iters_per_chunk, n, tarr, off, regret, ssum):
    for c in nb.prange(len(seeds)):
        np.random.seed(seeds[c])
        cards = np.empty(2 * n + 5, np.int64)
        cls = np.empty(n, np.int64)
        strength = np.empty(n, np.int64)
        seven = np.empty(7, np.int64)
        buf = np.empty((64, 2, 16))
        for _ in range(iters_per_chunk):
            _deal(n, cards, cls, strength, seven)
            for p in range(n):
                _traverse(0, p, tarr, off, regret, ssum, cls, strength, buf, 0)


# --------------------------------------------------------------- blueprint
@dataclass
class PreflopConfig:
    n: int = 6
    stack_bb: int = 100
    batch: int = 200_000  # iterations per parallel batch
    chunks: int = 40  # parallel chunks per batch
    discount_every: int = 2_000_000
    lcfr_until: int = 40_000_000
    sizes: tuple = PreflopAbstraction().sizes
    max_raises: int = PreflopAbstraction().max_raises
    limp: bool = True  # open-limps, so the tree can follow limping opponents
    limp_max_raises: int = PreflopAbstraction().limp_max_raises

    def abstraction(self) -> PreflopAbstraction:
        return PreflopAbstraction(tuple(tuple(s) for s in self.sizes), self.max_raises, self.limp,
                                  self.limp_max_raises)


@dataclass
class PreflopBlueprint:
    config: PreflopConfig
    tree: PreflopTree
    off: np.ndarray
    regret: np.ndarray
    ssum: np.ndarray
    iterations: int = 0
    seconds: float = 0.0
    history: list = field(default_factory=list)

    @staticmethod
    def create(config: PreflopConfig) -> "PreflopBlueprint":
        tree = build_preflop_tree(config.n, config.stack_bb, config.abstraction())
        off = np.zeros(tree.num_nodes, np.int64)
        size = 0
        for v in np.flatnonzero(tree.kind == DECISION):
            off[v] = size
            size += int(tree.num_children[v]) * NUM_CLASSES
        return PreflopBlueprint(config, tree, off, np.zeros(size), np.zeros(size))

    def _tarr(self):
        t = self.tree
        return (t.kind, t.player, t.committed, t.in_hand, t.child_start, t.num_children, t.child)

    def train(self, iterations: int, seed: int = 0, log=print) -> None:
        rng = random.Random(seed + self.iterations)
        cfg = self.config
        done = 0
        t0 = time.perf_counter()
        while done < iterations:
            b = min(cfg.batch, iterations - done)
            per = max(1, b // cfg.chunks)
            seeds = np.array([rng.getrandbits(31) for _ in range(cfg.chunks)], np.int64)
            _batch(seeds, per, cfg.n, self._tarr(), self.off, self.regret, self.ssum)
            before = self.iterations
            self.iterations += per * cfg.chunks
            done += per * cfg.chunks
            if (self.iterations < cfg.lcfr_until
                    and self.iterations // cfg.discount_every > before // cfg.discount_every):
                k = self.iterations // cfg.discount_every
                self.regret *= k / (k + 1)
                self.ssum *= k / (k + 1)
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.history.append((self.iterations, self.seconds))
        log(f"preflop n={cfg.n}: {self.iterations:,} iterations ({iterations / dt:,.0f}/s)")

    def strategy(self, node: int, hand_class: int, average: bool = True) -> np.ndarray:
        k = int(self.tree.num_children[node])
        base = self.off[node] + hand_class * k
        w = self.ssum[base : base + k] if average else np.maximum(self.regret[base : base + k], 0)
        tot = w.sum()
        if tot <= 0 and average:
            return self.strategy(node, hand_class, average=False)
        return w / tot if tot > 0 else np.full(k, 1.0 / k)

    def strategy_table(self, node: int, average: bool = True) -> np.ndarray:
        """(169, k) probabilities at a node."""
        return np.array([self.strategy(node, c, average) for c in range(NUM_CLASSES)])

    # ------------------------------------------------------------ io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        meta = {"config": asdict(self.config), "iterations": self.iterations,
                "seconds": self.seconds, "history": self.history, "nodes": self.tree.num_nodes}
        np.savez(tmp, regret=self.regret, ssum=self.ssum, meta=json.dumps(meta))
        os.replace(tmp, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "PreflopBlueprint":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        cfg = meta["config"]
        cfg["sizes"] = tuple(tuple(s) for s in cfg["sizes"])
        bp = PreflopBlueprint.create(PreflopConfig(**cfg))
        if bp.tree.num_nodes != meta["nodes"]:
            raise ValueError("checkpoint does not match the current preflop tree")
        bp.regret[:] = z["regret"]
        bp.ssum[:] = z["ssum"]
        bp.iterations, bp.seconds = meta["iterations"], meta["seconds"]
        bp.history = [tuple(h) for h in meta["history"]]
        return bp
