"""Real-time subgame solving: vector-form CFR+ over hole-card ranges.

A subgame is the public betting tree from a live state to the end of the
street (``betting_tree.build_tree(..., root=state)``) plus both players'
ranges: probability vectors over the 1,326 hole-card combos.  Every quantity
is a vector over combos, so one traversal updates every hand at once.

* Fold terminals: value(h) = payoff * opponent mass compatible with h, where
  "compatible" (card removal) = total - mass(card a) - mass(card b) + mass(h).
* Showdowns: hands sorted by strength once per board; one ascending and one
  descending sweep with per-card running sums give win/lose mass for every h
  in O(n).
* Decisions: regret-matching+ per hand, CFR+ (regrets floored at 0),
  alternating updates, linearly weighted average strategy.

``exploitability`` is exact *within the subgame* (best response per (node,
hand) against the average strategy, given the root ranges): it must go to 0.

The river is solved to the end of the game; depth-limited subgames on earlier
streets (LEAF nodes) come later.  The recursion uses preallocated buffers so
that solves can run inside parallel numba loops (allocation there would
serialise threads on the allocator).
"""
from __future__ import annotations

import numba as nb
import numpy as np

from ..abstraction.betting_tree import DECISION, FOLD, LEAF, SEARCH_RIVER, SHOWDOWN, build_tree
from ..abstraction.equity import HOLE_CARDS
from ..abstraction.isomorphism import NUM_HOLES
from ..evaluator import evaluate

MAXK = 16
FRAME = 2 * MAXK + 1  # buffer rows per recursion depth: sigma[k], values[k], tmp
MAX_DEPTH = 16
CFR, BEST_RESPONSE, EVALUATE = 0, 1, 2


@nb.njit(cache=True)
def board_strengths(board, hole_cards):
    """Strength of every hole combo on a 5-card board (-1 if it overlaps) and
    the valid combos sorted by ascending strength.  Returns (strength, order, n_valid)."""
    used = np.zeros(52, np.bool_)
    for c in board:
        used[c] = True
    strength = np.full(NUM_HOLES, -1, np.int64)
    seven = np.empty(7, np.int64)
    seven[2:] = board
    for h in range(NUM_HOLES):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        if used[a] or used[b]:
            continue
        seven[0] = a
        seven[1] = b
        strength[h] = evaluate(seven)
    order_all = np.argsort(strength)
    n_valid = 0
    for h in range(NUM_HOLES):
        if strength[h] >= 0:
            n_valid += 1
    order = order_all[NUM_HOLES - n_valid :].copy()
    return strength, order, n_valid


@nb.njit(cache=True)
def _fold_values(ro, payoff, order, n_valid, hole_cards, cardbuf, out):
    total = 0.0
    for c in range(52):
        cardbuf[c] = 0.0
    for m in range(n_valid):
        o = order[m]
        r = ro[o]
        total += r
        cardbuf[hole_cards[o, 0]] += r
        cardbuf[hole_cards[o, 1]] += r
    for m in range(n_valid):
        h = order[m]
        out[h] = payoff * (total - cardbuf[hole_cards[h, 0]] - cardbuf[hole_cards[h, 1]] + ro[h])


@nb.njit(cache=True)
def _showdown_values(ro, stake, order, strength, n_valid, hole_cards, cardbuf, out):
    """out[h] = stake * (opp mass h beats - opp mass that beats h), card removal exact."""
    for c in range(104):
        cardbuf[c] = 0.0
    for m in range(n_valid):
        out[order[m]] = 0.0
    below = 0.0
    i = 0
    while i < n_valid:  # wins: ascending sweep
        j = i
        while j < n_valid and strength[order[j]] == strength[order[i]]:
            j += 1
        for m in range(i, j):
            h = order[m]
            out[h] += stake * (below - cardbuf[hole_cards[h, 0]] - cardbuf[hole_cards[h, 1]])
        for m in range(i, j):
            h = order[m]
            r = ro[h]
            below += r
            cardbuf[hole_cards[h, 0]] += r
            cardbuf[hole_cards[h, 1]] += r
        i = j
    above = 0.0
    i = n_valid - 1
    while i >= 0:  # losses: descending sweep
        j = i
        while j >= 0 and strength[order[j]] == strength[order[i]]:
            j -= 1
        for m in range(j + 1, i + 1):
            h = order[m]
            out[h] -= stake * (above - cardbuf[52 + hole_cards[h, 0]] - cardbuf[52 + hole_cards[h, 1]])
        for m in range(j + 1, i + 1):
            h = order[m]
            r = ro[h]
            above += r
            cardbuf[52 + hole_cards[h, 0]] += r
            cardbuf[52 + hole_cards[h, 1]] += r
        i = j


@nb.njit
def _cfv(n, p, ro, rs, t, mode, kind, player, committed, cs, nc, child, off, reg, avg,
         order, strength, n_valid, hole_cards, buf, depth, cardbuf, out, lock, tilt):
    """Counterfactual values for traverser p's hands at node n, written to ``out``.

    mode CFR: update regrets/averages; BEST_RESPONSE: p maximises, opponent
    plays its average; EVALUATE: both play their average strategies.
    ``lock``/``tilt``: see ``fold_lock`` (tilt 0: no lock).
    """
    kd = kind[n]
    if kd == FOLD:
        payoff = -float(committed[n, p]) if player[n] == p else float(committed[n, 1 - p])
        _fold_values(ro, payoff, order, n_valid, hole_cards, cardbuf, out)
        return
    if kd == SHOWDOWN:
        _showdown_values(ro, float(committed[n, p]), order, strength, n_valid, hole_cards, cardbuf, out)
        return
    if kd == LEAF:
        for m in range(n_valid):
            out[order[m]] = np.nan  # depth-limited leaves are not supported yet
        return

    q = player[n]
    k = nc[n]
    base = depth * FRAME
    tmp = buf[base + 2 * MAXK]
    # strategy of the acting player, per hand
    for m in range(n_valid):
        h = order[m]
        rb = off[n] + h * k
        total = 0.0
        if mode == CFR:
            for a in range(k):
                x = reg[rb + a]
                total += x if x > 0.0 else 0.0
            for a in range(k):
                x = reg[rb + a]
                buf[base + a, h] = ((x if x > 0.0 else 0.0) / total) if total > 0.0 else 1.0 / k
            if tilt > 0.0 and lock[n, 0] >= 0:
                x = tilt * buf[base + lock[n, 0], h]
                buf[base + lock[n, 0], h] -= x
                buf[base + lock[n, 1], h] += x
        else:
            for a in range(k):
                total += avg[rb + a]
            for a in range(k):
                buf[base + a, h] = avg[rb + a] / total if total > 0.0 else 1.0 / k

    if q == p:
        for a in range(k):
            if mode == CFR:
                for m in range(n_valid):
                    h = order[m]
                    tmp[h] = rs[h] * buf[base + a, h]
                _cfv(child[cs[n] + a], p, ro, tmp, t, mode, kind, player, committed, cs, nc, child,
                     off, reg, avg, order, strength, n_valid, hole_cards, buf, depth + 1, cardbuf,
                     buf[base + MAXK + a], lock, tilt)
            else:
                _cfv(child[cs[n] + a], p, ro, rs, t, mode, kind, player, committed, cs, nc, child,
                     off, reg, avg, order, strength, n_valid, hole_cards, buf, depth + 1, cardbuf,
                     buf[base + MAXK + a], lock, tilt)
        for m in range(n_valid):
            h = order[m]
            if mode == BEST_RESPONSE:
                v = -1e300
                for a in range(k):
                    x = buf[base + MAXK + a, h]
                    if x > v:
                        v = x
            else:
                v = 0.0
                for a in range(k):
                    v += buf[base + a, h] * buf[base + MAXK + a, h]
            out[h] = v
            if mode == CFR:
                rb = off[n] + h * k
                for a in range(k):
                    r = reg[rb + a] + buf[base + MAXK + a, h] - v
                    reg[rb + a] = r if r > 0.0 else 0.0
                    avg[rb + a] += t * rs[h] * buf[base + a, h]
        return

    for m in range(n_valid):
        out[order[m]] = 0.0
    for a in range(k):
        for m in range(n_valid):
            h = order[m]
            tmp[h] = ro[h] * buf[base + a, h]
        _cfv(child[cs[n] + a], p, tmp, rs, t, mode, kind, player, committed, cs, nc, child,
             off, reg, avg, order, strength, n_valid, hole_cards, buf, depth + 1, cardbuf,
             buf[base + MAXK + a], lock, tilt)
        for m in range(n_valid):
            h = order[m]
            out[h] += buf[base + MAXK + a, h]


@nb.njit
def cfr_plus(iters, t0, ranges, tarr, off, reg, avg, order, strength, n_valid, hole_cards, buf, cardbuf, out,
             lock, tilt, root=0):
    """Run ``iters`` CFR+ iterations from node ``root``, numbered from t0 + 1."""
    kind, player, committed, cs, nc, child = tarr
    for i in range(iters):
        t = float(t0 + i + 1)
        for p in range(2):
            _cfv(root, p, ranges[1 - p], ranges[p], t, CFR, kind, player, committed, cs, nc, child,
                 off, reg, avg, order, strength, n_valid, hole_cards, buf, 0, cardbuf, out, lock, tilt)


@nb.njit
def root_values(mode, ranges, tarr, off, reg, avg, order, strength, n_valid, hole_cards, buf, cardbuf, out,
                lock, tilt):
    """(sum_h r_p[h] * cfv_p[h]) for p = 0, 1 under ``mode`` (BR or EVALUATE)."""
    kind, player, committed, cs, nc, child = tarr
    res = np.zeros(2)
    for p in range(2):
        _cfv(0, p, ranges[1 - p], ranges[p], 0.0, mode, kind, player, committed, cs, nc, child,
             off, reg, avg, order, strength, n_valid, hole_cards, buf, 0, cardbuf, out, lock, tilt)
        s = 0.0
        for m in range(n_valid):
            h = order[m]
            s += ranges[p, h] * out[h]
        res[p] = s
    return res


NO_LOCK = np.full((1, 2), -1, np.int64)  # with tilt 0 the lock table is never read


LOCK_MAX_BET = 1.0  # fold_lock: bets (to call over the pot before them) above this are not locked


def fold_lock(tree, player: int, max_bet: float = LOCK_MAX_BET) -> np.ndarray:
    """(num_nodes, 2) [fold child, call child] where ``player`` faces a bet of at most
    ``max_bet`` times the pot and may fold or call, else -1.

    A node-lock toward calling: while solving, ``tilt`` of that player's fold
    probability is moved to the call, so the solver answers an opponent that
    folds less than the equilibrium.  The opponent still adapts its other
    choices.  Our average strategy then bluffs less and bets thinner for value.
    Overbets are left alone: a lock there has the solver shove 30x the pot
    for value, but a station calls small bets too often, not huge ones.
    """
    lock = np.full((tree.num_nodes, 2), -1, np.int64)
    for n in tree.decision_nodes():
        q = int(tree.player[n])
        if q != player:
            continue
        to_call = int(tree.committed[n].max()) - int(tree.committed[n, q])
        before = int(tree.committed[n].sum()) - to_call
        if to_call <= 0 or to_call > max_bet * before:
            continue
        s0, k = int(tree.child_start[n]), int(tree.num_children[n])
        amounts = [int(tree.edge_amount[s0 + e]) for e in range(k)]
        if -1 in amounts and 0 in amounts:
            lock[n] = amounts.index(-1), amounts.index(0)
    return lock


@nb.njit(cache=True)
def pair_mass(ranges, order, n_valid, hole_cards, cardbuf):
    """Total probability mass of compatible (hand0, hand1) pairs."""
    out = np.zeros(NUM_HOLES)
    _fold_values(ranges[1], 1.0, order, n_valid, hole_cards, cardbuf, out)
    s = 0.0
    for m in range(n_valid):
        h = order[m]
        s += ranges[0, h] * out[h]
    return s


class Subgame:
    """One street of real-time search rooted at a live state (river: to the end)."""

    def __init__(self, root, ranges: np.ndarray, abstraction=SEARCH_RIVER, board=None, *,
                 fold_tilt: float = 0.0, locked: int = -1):
        """``board`` overrides ``root.board`` (agents track betting on a
        card-free replica of the game and pass the real board here).
        ``fold_tilt`` > 0 node-locks seat ``locked`` toward calling (``fold_lock``)."""
        if root.street != 3:
            raise NotImplementedError("depth-limited subgames before the river come later")
        self.root = root
        self.tree = build_tree(abstraction, root=root, stop_after_street=root.street)
        if self.tree.num_children.max() > MAXK:
            raise ValueError("too many actions for the subgame solver")
        self.board = np.array(root.board if board is None else board, np.int64)
        self.strength, self.order, self.n_valid = board_strengths(self.board, HOLE_CARDS)
        self.ranges = np.zeros((2, NUM_HOLES))
        self.ranges[:, self.order] = np.asarray(ranges, np.float64)[:, self.order]  # board-compatible only
        t = self.tree
        self.tarr = (t.kind, t.player, t.committed, t.child_start, t.num_children, t.child)
        self.off = np.zeros(t.num_nodes, np.int64)
        size = 0
        for n in t.decision_nodes():
            self.off[n] = size
            size += int(t.num_children[n]) * NUM_HOLES
        self.reg = np.zeros(max(size, 1))
        self.avg = np.zeros(max(size, 1))
        self.buf = np.zeros((MAX_DEPTH * FRAME, NUM_HOLES))
        self.cardbuf = np.zeros(104)
        self.out = np.zeros(NUM_HOLES)
        self.tilt = float(fold_tilt) if locked in (0, 1) else 0.0
        self.lock = fold_lock(t, locked) if self.tilt > 0 else NO_LOCK
        self.iterations = 0

    def _args(self):
        return (self.ranges, self.tarr, self.off, self.reg, self.avg, self.order, self.strength,
                self.n_valid, HOLE_CARDS, self.buf, self.cardbuf, self.out, self.lock, self.tilt)

    def solve(self, iterations: int) -> None:
        cfr_plus(iterations, self.iterations, *self._args())
        self.iterations += iterations

    def exploitability(self) -> dict:
        """Exact within the subgame, for the root ranges.  Chips per (hand pair)."""
        z = pair_mass(self.ranges, self.order, self.n_valid, HOLE_CARDS, self.cardbuf)
        br = root_values(BEST_RESPONSE, *self._args()) / z
        ev = root_values(EVALUATE, *self._args()) / z
        expl = 0.5 * (br[0] + br[1])
        pot = float(self.root.pot)
        return {"br0": br[0], "br1": br[1], "value0": ev[0], "chips": expl,
                "pct_pot": 100.0 * expl / pot}

    def strategy(self, node: int) -> np.ndarray:
        """(1326, k) average strategy at a decision node (rows of invalid hands are uniform)."""
        k = int(self.tree.num_children[node])
        w = self.avg[self.off[node] : self.off[node] + k * NUM_HOLES].reshape(NUM_HOLES, k)
        tot = w.sum(axis=1, keepdims=True)
        return np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / k)
