"""Depth-limited subgame solving on the flop and turn, with blueprint leaves.

The subgame is the betting of the current street from a live state, with
richer bet sizes than the blueprint.  Where the next street would start the
tree has LEAF nodes.  Leaf values come from the blueprint: both players play
the blueprint's strategy for the rest of the hand.  Following Brown,
Sandholm & Amos (2018, "Depth-limited solving for imperfect-information
games"), the opponent of the searching player chooses, per hand at each
leaf, between K continuations: the blueprint itself and the blueprint biased
5x towards folding, calling or raising.  Without that choice the solver
would assume the opponent plays exactly the blueprint after the leaf, and
its strategy would be easy to exploit.

Leaf mapping.  A leaf (start of the next street with pot 2c) is mapped to the
blueprint node that starts that street with the nearest pot, preferring
nodes below ``anchor`` (the blueprint node of the current position, when the
agent knows it).  Blueprint chip values are scaled by c / c_blueprint.

Chance.  The remaining board cards are sampled: each iteration deals R
runouts (Python's ``random``) and averages leaf values over them.  For a
runout drawn uniformly from all C(U, m) runouts of the U unseen cards, every
non-overlapping pair of hands is compatible with C(U-4, m) of them, so
``value * C(U, m) / C(U-4, m)`` (zero for hands that overlap the runout) is
an unbiased estimate.  All-in showdowns before the river use the same runouts.

Solver.  Vector-form Discounted CFR (alpha 1.5, beta 0, gamma 2) with
simultaneous updates: one top-down pass for reach probabilities, the leaf
evaluations in parallel over terminals, then one
bottom-up pass for values and regrets.  Node ids are in DFS preorder (a
child's id is larger than its parent's), so the passes are plain loops.

``exploitability`` enumerates every runout and is exact in the
depth-limited game (blueprint continuation fixed, opponent's leaf choice
included).
"""
from __future__ import annotations

import itertools
import math
import random

import numba as nb
import numpy as np

from ..abstraction.betting_tree import (
    DECISION, FOLD, LEAF, SEARCH_FLOP, SEARCH_RIVER, SEARCH_TURN, SHOWDOWN, build_tree,
)
from ..abstraction.buckets import lookup_bucket
from ..abstraction.equity import HOLE_CARDS
from ..abstraction.isomorphism import NUM_HOLES
from ..evaluator import evaluate
from ..game import BOARD_CARDS_SEEN, HUNLState
from .subgame import _fold_values, _showdown_values, fold_lock, pair_mass

SEARCH_BY_STREET = {1: SEARCH_FLOP, 2: SEARCH_TURN, 3: SEARCH_RIVER}
BIAS = 5.0  # Pluribus: multiply the biased action class by 5, renormalise
CONTINUATIONS = ("blueprint", "fold-biased", "call-biased", "raise-biased")
BP_MAXK = 8  # most children of a blueprint node (asserted)
KMAX = len(CONTINUATIONS)
BP_FRAME = BP_MAXK + 4 * KMAX  # strategy, bias norms, child reach, child values x2
TOP = 1 + 3 * KMAX  # per-thread rows before the frames: rs, ro, vs, vo
BP_MAX_DEPTH = 14
CFR, EV, BR = 0, 1, 2
# (alpha, beta, gamma); None = no discount of positive regrets / negative regrets floored at 0
SCHEMES = {"dcfr": (1.5, 0.0, 2.0), "cfr+": (None, None, 1.0), "cfr+q": (None, None, 2.0),
           "dcfr+": (1.5, None, 2.0)}


# --------------------------------------------------------------- blueprint index
@nb.njit(cache=True)
def _end_and_height(num_nodes, child_start, num_children, child):
    """Preorder subtree end (descendants of n are ids in (n, end[n])) and height."""
    end = np.empty(num_nodes, np.int64)
    height = np.zeros(num_nodes, np.int64)
    for n in range(num_nodes - 1, -1, -1):
        k = num_children[n]
        if k == 0:
            end[n] = n + 1
            continue
        end[n] = end[child[child_start[n] + k - 1]]
        hmax = 0
        for e in range(child_start[n], child_start[n] + k):
            if height[child[e]] > hmax:
                hmax = height[child[e]]
        height[n] = hmax + 1
    return end, height


class BlueprintIndex:
    """Where each street starts in a blueprint tree, for mapping leaves."""

    def __init__(self, tree):
        n = tree.num_nodes
        self.end, self.height = _end_and_height(n, tree.child_start, tree.num_children, tree.child)
        parent = np.full(n, -1, np.int64)
        parent[tree.child] = np.repeat(np.arange(n), tree.num_children)
        is_root = (tree.kind == DECISION) & (parent >= 0)
        is_root &= tree.street[np.maximum(parent, 0)] == tree.street - 1
        self.roots = {s: np.flatnonzero(is_root & (tree.street == s)) for s in (1, 2, 3)}
        self.tree = tree

    @staticmethod
    def of(blueprint) -> "BlueprintIndex":
        idx = getattr(blueprint, "_dl_index", None)
        if idx is None:
            idx = blueprint._dl_index = BlueprintIndex(blueprint.tree)
        return idx

    def map_leaf(self, street: int, chips: int, anchor: int = -1) -> tuple[int, float]:
        """Blueprint node starting ``street`` with the pot nearest to 2*``chips``
        (below ``anchor`` if possible), and the chip scale factor."""
        roots = self.roots[street]
        if anchor >= 0:
            below = roots[(roots > anchor) & (roots < self.end[anchor])]
            if len(below):
                roots = below
        c = self.tree.committed[roots, 0].astype(np.float64)
        best = int(roots[np.argmin(np.abs(np.log(c / chips)))])
        return best, chips / float(self.tree.committed[best, 0])


# --------------------------------------------------------------- blueprint values
@nb.njit(cache=True, inline="always")
def _bp_strategy(n, b, k, off, avg_off, regret, ssum, out):
    """Blueprint action probabilities (same rule as ``Blueprint.strategy``)."""
    if avg_off[n] >= 0:
        base = avg_off[n] + b * k
        total = 0.0
        for a in range(k):
            total += ssum[base + a]
        if total > 0.0:
            for a in range(k):
                out[a] = ssum[base + a] / total
            return
    base = off[n] + b * k
    total = 0.0
    for a in range(k):
        r = regret[base + a]
        out[a] = r if r > 0.0 else 0.0
        total += out[a]
    for a in range(k):
        out[a] = out[a] / total if total > 0.0 else 1.0 / k


# Leaf evaluation works in "sorted space": per runout, the valid hands are
# listed by ascending strength (index m), with their cards and buckets, so
# every loop below is over contiguous arrays.
@nb.njit(cache=True)
def _fold_m(r, pay, nv, c1, c2, cardbuf, out):
    """out[m] = pay * (opponent mass not sharing a card with hand m)."""
    total = 0.0
    for c in range(52):
        cardbuf[c] = 0.0
    for m in range(nv):
        x = r[m]
        total += x
        cardbuf[c1[m]] += x
        cardbuf[c2[m]] += x
    for m in range(nv):
        out[m] = pay * (total - cardbuf[c1[m]] - cardbuf[c2[m]] + r[m])


@nb.njit(cache=True)
def _showdown_m(r, stake, nv, strength, c1, c2, cardbuf, out):
    """out[m] = stake * (mass hand m beats - mass that beats it), card removal exact."""
    for c in range(104):
        cardbuf[c] = 0.0
    below = 0.0
    i = 0
    while i < nv:
        j = i
        while j < nv and strength[j] == strength[i]:
            j += 1
        for m in range(i, j):
            out[m] = stake * (below - cardbuf[c1[m]] - cardbuf[c2[m]])
        for m in range(i, j):
            x = r[m]
            below += x
            cardbuf[c1[m]] += x
            cardbuf[c2[m]] += x
        i = j
    above = 0.0
    i = nv - 1
    while i >= 0:
        j = i
        while j >= 0 and strength[j] == strength[i]:
            j -= 1
        for m in range(j + 1, i + 1):
            out[m] -= stake * (above - cardbuf[52 + c1[m]] - cardbuf[52 + c2[m]])
        for m in range(j + 1, i + 1):
            x = r[m]
            above += x
            cardbuf[52 + c1[m]] += x
            cardbuf[52 + c2[m]] += x
        i = j


@nb.njit(cache=True, inline="always")
def _bias(amount, j):
    """Weight of an action with this edge amount under continuation j."""
    if j == 0:
        return 1.0
    cls = 1 if amount < 0 else (2 if amount == 0 else 3)
    return BIAS if cls == j else 1.0


@nb.njit
def _leaf_eval(n, rs, ro, kc, sp, scale, bpt, bps, strength, c1, c2, bkm, nv, buf, depth, cardbuf,
               sbuf, vs, vo):
    """Blueprint continuation values at blueprint node ``n`` on one full board.

    The searcher is blueprint position ``sp`` with reach ``rs``; the opponent
    plays continuation j (``kc`` of them) with reach ``ro[j]``.  Writes the
    searcher's values ``vs[j]`` and the opponent's ``vo[j]`` (each weighted by
    the other side's reach), in sorted space.  Payoffs are blueprint chips
    times ``scale``.  The searcher's reach and strategy are the same for every
    j, so all continuations share one traversal.
    """
    kind, street, player, committed, cs, nc, child, amount = bpt
    off, avg_off, regret, ssum = bps
    kd = kind[n]
    if kd == FOLD or kd == SHOWDOWN:
        if kd == FOLD:
            pay = -scale * committed[n, sp] if player[n] == sp else scale * committed[n, 1 - sp]
            for j in range(kc):
                _fold_m(ro[j], pay, nv, c1, c2, cardbuf, vs[j])
            _fold_m(rs, -pay, nv, c1, c2, cardbuf, vo[0])
        else:
            for j in range(kc):
                _showdown_m(ro[j], scale * committed[n, sp], nv, strength, c1, c2, cardbuf, vs[j])
            _showdown_m(rs, scale * committed[n, 1 - sp], nv, strength, c1, c2, cardbuf, vo[0])
        for j in range(1, kc):
            for m in range(nv):
                vo[j, m] = vo[0, m]
        return
    q = player[n]
    k = nc[n]
    s0 = cs[n]
    st = street[n]
    base = depth * BP_FRAME
    sig = buf[base : base + BP_MAXK]
    norm = buf[base + BP_MAXK : base + BP_MAXK + KMAX]
    cr = buf[base + BP_MAXK + KMAX : base + BP_MAXK + 2 * KMAX]
    cvs = buf[base + BP_MAXK + 2 * KMAX : base + BP_MAXK + 3 * KMAX]
    cvo = buf[base + BP_MAXK + 3 * KMAX : base + BP_MAXK + 4 * KMAX]
    for m in range(nv):
        _bp_strategy(n, bkm[st, m], k, off, avg_off, regret, ssum, sbuf)
        for a in range(k):
            sig[a, m] = sbuf[a]
    for j in range(kc):
        for m in range(nv):
            vs[j, m] = 0.0
            vo[j, m] = 0.0
    if q == sp:
        crs = cr[0]
        for a in range(k):
            for m in range(nv):
                crs[m] = rs[m] * sig[a, m]
            _leaf_eval(child[s0 + a], crs, ro, kc, sp, scale, bpt, bps, strength, c1, c2, bkm, nv,
                       buf, depth + 1, cardbuf, sbuf, cvs, cvo)
            for j in range(kc):
                for m in range(nv):
                    vs[j, m] += sig[a, m] * cvs[j, m]
                    vo[j, m] += cvo[j, m]
        return
    # the opponent: continuation j scales one action class by BIAS, renormalised
    for j in range(1, kc):
        for m in range(nv):
            tot = 0.0
            for a in range(k):
                tot += sig[a, m] * _bias(amount[s0 + a], j)
            norm[j, m] = 1.0 / tot
    for m in range(nv):
        norm[0, m] = 1.0
    for a in range(k):
        for j in range(kc):
            f = _bias(amount[s0 + a], j)
            for m in range(nv):
                cr[j, m] = ro[j, m] * sig[a, m] * f * norm[j, m]
        _leaf_eval(child[s0 + a], rs, cr, kc, sp, scale, bpt, bps, strength, c1, c2, bkm, nv,
                   buf, depth + 1, cardbuf, sbuf, cvs, cvo)
        for j in range(kc):
            f = _bias(amount[s0 + a], j)
            for m in range(nv):
                vo[j, m] += sig[a, m] * f * norm[j, m] * cvo[j, m]
                vs[j, m] += cvs[j, m]


@nb.njit(cache=True)
def _prep_runout(board5, first_street, hole_cards, ca, strength, order, c1, c2, bkm):
    """Sorted space for one full board: valid hands by ascending strength
    (``order[m]`` = hand id), their strengths, cards, and blueprint buckets
    for streets >= ``first_street``.  Returns the number of valid hands."""
    seven = np.empty(7, np.int64)
    sh = np.empty(NUM_HOLES, np.int64)
    for i in range(5):
        seven[2 + i] = board5[i]
    for h in range(NUM_HOLES):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        clash = False
        for i in range(5):
            if board5[i] == a or board5[i] == b:
                clash = True
        if clash:
            sh[h] = -1
            continue
        seven[0] = a
        seven[1] = b
        sh[h] = evaluate(seven)
    srt = np.argsort(sh)
    nv = 0
    for h in range(NUM_HOLES):
        if sh[h] >= 0:
            nv += 1
    for m in range(nv):
        h = srt[NUM_HOLES - nv + m]
        order[m] = h
        strength[m] = sh[h]
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        c1[m] = a
        c2[m] = b
        for s in range(first_street, 4):
            bkm[s, m] = lookup_bucket(s, a, b, board5, *ca)
    return nv


# --------------------------------------------------------------- solver passes
@nb.njit(cache=True)
def _strategies(use_avg, kind, nc, off, reg, avg, sig, lreg, lavg, lsig, order, n_valid):
    """Current (regret-matching) or average strategy at every decision node and leaf choice."""
    for n in range(len(kind)):
        if kind[n] != DECISION:
            continue
        k = nc[n]
        for m in range(n_valid):
            h = order[m]
            b = off[n] + h * k
            tot = 0.0
            for a in range(k):
                x = avg[b + a] if use_avg else max(reg[b + a], 0.0)
                tot += x
            for a in range(k):
                x = avg[b + a] if use_avg else max(reg[b + a], 0.0)
                sig[b + a] = x / tot if tot > 0.0 else 1.0 / k
    kk = lsig.shape[1]
    for s in range(lsig.shape[0]):
        for m in range(n_valid):
            h = order[m]
            tot = 0.0
            for j in range(kk):
                tot += lavg[s, j, h] if use_avg else max(lreg[s, j, h], 0.0)
            for j in range(kk):
                x = lavg[s, j, h] if use_avg else max(lreg[s, j, h], 0.0)
                lsig[s, j, h] = x / tot if tot > 0.0 else 1.0 / kk


@nb.njit(cache=True)
def _apply_lock(lock, nc, off, sig, order, n_valid, tilt):
    """Move ``tilt`` of the fold probability to the call at every locked node (``fold_lock``)."""
    for n in range(lock.shape[0]):
        f = lock[n, 0]
        if f < 0:
            continue
        c = lock[n, 1]
        k = nc[n]
        for m in range(n_valid):
            b = off[n] + order[m] * k
            x = tilt * sig[b + f]
            sig[b + f] -= x
            sig[b + c] += x


@nb.njit(cache=True)
def _forward(kind, player, cs, nc, child, off, sig, ranges, reach, order, n_valid):
    for p in range(2):
        for m in range(n_valid):
            h = order[m]
            reach[0, p, h] = ranges[p, h]
    for n in range(len(kind)):
        if kind[n] != DECISION:
            continue
        q = player[n]
        k = nc[n]
        for a in range(k):
            c = child[cs[n] + a]
            for m in range(n_valid):
                h = order[m]
                reach[c, q, h] = reach[n, q, h] * sig[off[n] + h * k + a]
                reach[c, 1 - q, h] = reach[n, 1 - q, h]


@nb.njit(parallel=True)
def _terminal_pass(committed, term, term_bp, term_scale, term_slot, tj_start, kc, reach, lsig,
                   run_boards, first_street, button, searcher, bpt, bps, ca, hole_cards,
                   run_strength, run_order, run_c1, run_c2, run_nvalid, run_bk, tbuf, tcard, tsbuf,
                   tvals):
    """Add every runout's values at every (terminal, continuation) to ``tvals``."""
    nr = run_boards.shape[0]
    for r in nb.prange(nr):
        run_nvalid[r] = _prep_runout(run_boards[r], first_street, hole_cards, ca, run_strength[r],
                                     run_order[r], run_c1[r], run_c2[r], run_bk[r])
    opp = 1 - searcher
    sp = searcher ^ button  # blueprint positions: 0 = button
    for t in nb.prange(len(term)):
        tid = nb.get_thread_id()
        n = term[t]
        x0 = tj_start[t]
        buf = tbuf[tid]
        rs = buf[0]
        ro = buf[1 : 1 + KMAX]
        vs = buf[1 + KMAX : 1 + 2 * KMAX]
        vo = buf[1 + 2 * KMAX : 1 + 3 * KMAX]
        frames = buf[TOP:]
        for r in range(nr):
            order = run_order[r]
            nv = run_nvalid[r]
            strength, c1, c2 = run_strength[r], run_c1[r], run_c2[r]
            if term_bp[t] < 0:  # all-in showdown inside the subgame
                for m in range(nv):
                    h = order[m]
                    rs[m] = reach[n, searcher, h]
                    ro[0, m] = reach[n, opp, h]
                _showdown_m(ro[0], float(committed[n, searcher]), nv, strength, c1, c2, tcard[tid], vs[0])
                _showdown_m(rs, float(committed[n, opp]), nv, strength, c1, c2, tcard[tid], vo[0])
                kk = 1
            else:
                sl = term_slot[t]
                for m in range(nv):
                    h = order[m]
                    rs[m] = reach[n, searcher, h]
                    for j in range(kc):
                        ro[j, m] = reach[n, opp, h] * lsig[sl, j, h]
                _leaf_eval(term_bp[t], rs, ro, kc, sp, term_scale[t], bpt, bps, strength, c1, c2,
                           run_bk[r], nv, frames, 0, tcard[tid], tsbuf[tid], vs, vo)
                kk = kc
            for j in range(kk):
                for m in range(nv):
                    h = order[m]
                    tvals[x0 + j, searcher, h] += vs[j, m]
                    tvals[x0 + j, opp, h] += vo[j, m]


@nb.njit(cache=True)
def _backward(mode, br, w, kind, player, committed, cs, nc, child, off, sig, reach, val, reg, avg,
              term_of, term_bp, term_slot, tj_start, tvals, lsig, lreg, lavg, searcher, order, n_valid,
              hole_cards, cardbuf, lv):
    """Values of both seats at every node, bottom-up.

    mode CFR: also add regrets and the average strategy; EV: both play ``sig``;
    BR: seat ``br`` best-responds (at its decisions and, if it is the
    opponent, at the leaf choice).  ``w`` turns runout sums into expectations.
    """
    opp = 1 - searcher
    for n in range(len(kind) - 1, -1, -1):
        kd = kind[n]
        if kd == FOLD:
            pay0 = -float(committed[n, 0]) if player[n] == 0 else float(committed[n, 1])
            _fold_values(reach[n, 1], pay0, order, n_valid, hole_cards, cardbuf, val[n, 0])
            _fold_values(reach[n, 0], -pay0, order, n_valid, hole_cards, cardbuf, val[n, 1])
        elif kd == SHOWDOWN or kd == LEAF:
            t = term_of[n]
            x0 = tj_start[t]
            if term_bp[t] < 0:
                for m in range(n_valid):
                    h = order[m]
                    val[n, 0, h] = w * tvals[x0, 0, h]
                    val[n, 1, h] = w * tvals[x0, 1, h]
                continue
            sl = term_slot[t]
            kk = lsig.shape[1]
            for m in range(n_valid):
                h = order[m]
                vs = 0.0
                vo = 0.0
                best = -1e300
                for j in range(kk):
                    vs += w * tvals[x0 + j, searcher, h]
                    lv[j] = w * tvals[x0 + j, opp, h]
                    vo += lsig[sl, j, h] * lv[j]
                    if lv[j] > best:
                        best = lv[j]
                val[n, searcher, h] = vs
                val[n, opp, h] = best if (mode == BR and br == opp) else vo
                if mode == CFR:
                    for j in range(kk):
                        lreg[sl, j, h] += lv[j] - vo
                        lavg[sl, j, h] += reach[n, opp, h] * lsig[sl, j, h]
        else:
            q = player[n]
            k = nc[n]
            s0 = cs[n]
            for m in range(n_valid):
                h = order[m]
                b = off[n] + h * k
                vq = -1e300 if (mode == BR and br == q) else 0.0
                vo = 0.0
                for a in range(k):
                    c = child[s0 + a]
                    if mode == BR and br == q:
                        if val[c, q, h] > vq:
                            vq = val[c, q, h]
                    else:
                        vq += sig[b + a] * val[c, q, h]
                    vo += val[c, 1 - q, h]
                val[n, q, h] = vq
                val[n, 1 - q, h] = vo
                if mode == CFR:
                    for a in range(k):
                        reg[b + a] += val[child[s0 + a], q, h] - vq
                        avg[b + a] += reach[n, q, h] * sig[b + a]


@nb.njit(cache=True)
def _discount(dp, dn, da, reg, avg, lreg, lavg):
    """Scale positive regrets by dp, negative by dn and average strategies by da."""
    for i in range(len(reg)):
        reg[i] *= dp if reg[i] > 0.0 else dn
        avg[i] *= da
    fl = lreg.reshape(-1)
    fa = lavg.reshape(-1)
    for i in range(len(fl)):
        fl[i] *= dp if fl[i] > 0.0 else dn
        fa[i] *= da


def discount_factors(scheme: str, t: float) -> tuple[float, float, float]:
    """(positive regret, negative regret, average) multipliers after t iterations."""
    alpha, beta, gamma = SCHEMES[scheme]
    dp = 1.0 if alpha is None else t**alpha / (t**alpha + 1.0)
    dn = 0.0 if beta is None else t**beta / (t**beta + 1.0)
    return dp, dn, (t / (t + 1.0)) ** gamma


# --------------------------------------------------------------- the subgame
class DepthLimitedSubgame:
    """One street of search from a live state; the next street is a blueprint leaf.

    ``ranges``: (2, 1326) beliefs per real seat.  ``searcher``: the seat that
    will play the result (its opponent gets the leaf continuation choice).
    ``board``: the real board (at least the cards dealt so far).  ``anchor``:
    the blueprint node for the current position, or -1.  ``runouts``: runouts
    sampled per iteration.  On the river the subgame has no leaves and is
    solved exactly (``runouts`` is ignored).  ``fold_tilt`` > 0 node-locks the
    searcher's opponent toward calling (``subgame.fold_lock``).
    """

    def __init__(self, root: HUNLState, ranges: np.ndarray, blueprint, *, searcher: int, board,
                 abstraction=None, anchor: int = -1, k_cont: int = 4, runouts: int = 1,
                 rng: random.Random | None = None, scheme: str = "dcfr", fold_tilt: float = 0.0):
        street = root.street
        if scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {scheme!r}")
        self.scheme = scheme
        if street not in (1, 2, 3):
            raise ValueError("depth-limited search runs on the flop, turn or river")
        if not 1 <= k_cont <= len(CONTINUATIONS):
            raise ValueError("k_cont must be 1-4")
        self.root, self.street, self.searcher = root, street, searcher
        self.bp = blueprint
        self.rng = rng or random.Random(0)
        self.tree = t = build_tree(abstraction or SEARCH_BY_STREET[street], root=root,
                                   stop_after_street=street)
        self.button = root.button
        known = [int(c) for c in board[: BOARD_CARDS_SEEN[street]]]
        self.known = np.array(known, np.int64)
        self.m = 5 - len(known)
        self.unseen = [c for c in range(52) if c not in known]
        u = len(self.unseen)
        self.factor = math.comb(u, self.m) / math.comb(u - 4, self.m)
        self.runouts = runouts if self.m else 1
        # hands that do not overlap the known board
        valid = ~np.isin(HOLE_CARDS, self.known).any(axis=1)
        self.order = np.flatnonzero(valid).astype(np.int64)
        self.n_valid = len(self.order)
        self.ranges = np.zeros((2, NUM_HOLES))
        self.ranges[:, valid] = np.asarray(ranges, np.float64)[:, valid]

        # decision slots
        self.off = np.zeros(t.num_nodes, np.int64)
        size = 0
        for n in t.decision_nodes():
            self.off[n] = size
            size += int(t.num_children[n]) * NUM_HOLES
        self.reg = np.zeros(max(size, 1))
        self.avg = np.zeros(max(size, 1))
        self.sig = np.zeros(max(size, 1))

        # terminals that need runouts: leaves and (before the river) showdowns
        idx = BlueprintIndex.of(blueprint)
        term, term_bp, term_scale, term_slot, kk = [], [], [], [], []
        for n in np.flatnonzero((t.kind == LEAF) | (t.kind == SHOWDOWN)):
            term.append(n)
            if t.kind[n] == LEAF:
                c = int(t.committed[n, 0])
                bn, scale = idx.map_leaf(street + 1, c, anchor)
                if idx.height[bn] >= BP_MAX_DEPTH:
                    raise ValueError("blueprint subtree too deep for the leaf evaluator")
                term_bp.append(bn); term_scale.append(scale)
                term_slot.append(sum(1 for s in term_slot if s >= 0)); kk.append(k_cont)
            else:
                term_bp.append(-1); term_scale.append(1.0); term_slot.append(-1); kk.append(1)
        self.term = np.array(term, np.int64)
        self.term_bp = np.array(term_bp, np.int64)
        self.term_scale = np.array(term_scale, np.float64)
        self.term_slot = np.array(term_slot, np.int64)
        self.term_of = np.full(t.num_nodes, -1, np.int64)
        self.term_of[self.term] = np.arange(len(term))
        self.tj_start = np.concatenate([[0], np.cumsum(kk)[:-1]]).astype(np.int64) if kk else np.zeros(0, np.int64)
        n_tj = int(sum(kk))
        n_leaves = int((t.kind == LEAF).sum())
        self.k_cont = k_cont
        self.lreg = np.zeros((n_leaves, k_cont, NUM_HOLES))
        self.lavg = np.zeros((n_leaves, k_cont, NUM_HOLES))
        self.lsig = np.zeros((n_leaves, k_cont, NUM_HOLES))

        # work arrays
        self.reach = np.zeros((t.num_nodes, 2, NUM_HOLES))
        self.val = np.zeros((t.num_nodes, 2, NUM_HOLES))
        self.tvals = np.zeros((n_tj, 2, NUM_HOLES))
        nt = nb.config.NUMBA_NUM_THREADS
        self.tbuf = np.zeros((nt, TOP + BP_MAX_DEPTH * BP_FRAME, NUM_HOLES))
        self.tcard = np.zeros((nt, 104))
        self.tsbuf = np.zeros((nt, BP_MAXK))
        self.cardbuf = np.zeros(104)
        self.lv = np.zeros(len(CONTINUATIONS))
        bt = blueprint.tree
        if int(bt.num_children.max()) > BP_MAXK:
            raise ValueError("blueprint has too many actions for the leaf evaluator")
        self.bpt = (bt.kind, bt.street, bt.player, bt.committed, bt.child_start, bt.num_children,
                    bt.child, bt.edge_amount)
        self.bps = (blueprint.off, blueprint.avg_off, blueprint.regret, blueprint.ssum)
        self.ca = blueprint.cards.numba_args()
        self.tilt = float(fold_tilt)
        self.lock = fold_lock(t, 1 - searcher) if self.tilt > 0 else None
        self.iterations = 0
        self._run_arrays(self.runouts)

    # ------------------------------------------------------------ internals
    def _run_arrays(self, r: int) -> None:
        self.run_strength = np.zeros((r, NUM_HOLES), np.int64)
        self.run_order = np.zeros((r, NUM_HOLES), np.int64)
        self.run_nvalid = np.zeros(r, np.int64)
        self.run_c1 = np.zeros((r, NUM_HOLES), np.int64)
        self.run_c2 = np.zeros((r, NUM_HOLES), np.int64)
        self.run_bk = np.zeros((r, 4, NUM_HOLES), np.int64)

    def _boards(self, runouts) -> np.ndarray:
        out = np.empty((len(runouts), 5), np.int64)
        out[:, : len(self.known)] = self.known
        if self.m:
            out[:, len(self.known):] = np.asarray(runouts, np.int64).reshape(len(runouts), self.m)
        return out

    def _terminals(self, boards: np.ndarray) -> None:
        """tvals += values summed over ``boards`` (sizes the run arrays as needed)."""
        if len(self.term) == 0:
            return
        if self.run_strength.shape[0] != len(boards):
            self._run_arrays(len(boards))
        t = self.tree
        _terminal_pass(t.committed, self.term, self.term_bp, self.term_scale, self.term_slot,
                       self.tj_start, self.k_cont, self.reach, self.lsig, boards, self.street + 1,
                       self.button, self.searcher, self.bpt, self.bps, self.ca, HOLE_CARDS,
                       self.run_strength, self.run_order, self.run_c1, self.run_c2, self.run_nvalid,
                       self.run_bk, self.tbuf, self.tcard, self.tsbuf, self.tvals)

    def _backward(self, mode: int, br: int, w: float) -> None:
        t = self.tree
        _backward(mode, br, w, t.kind, t.player, t.committed, t.child_start, t.num_children, t.child,
                  self.off, self.sig, self.reach, self.val, self.reg, self.avg, self.term_of,
                  self.term_bp, self.term_slot, self.tj_start, self.tvals, self.lsig, self.lreg,
                  self.lavg, self.searcher, self.order, self.n_valid, HOLE_CARDS, self.cardbuf, self.lv)

    def _prepare(self, use_avg: bool) -> None:
        t = self.tree
        _strategies(use_avg, t.kind, t.num_children, self.off, self.reg, self.avg, self.sig,
                    self.lreg, self.lavg, self.lsig, self.order, self.n_valid)
        if self.lock is not None and not use_avg:
            _apply_lock(self.lock, t.num_children, self.off, self.sig, self.order, self.n_valid, self.tilt)
        _forward(t.kind, t.player, t.child_start, t.num_children, t.child, self.off, self.sig,
                 self.ranges, self.reach, self.order, self.n_valid)
        self.tvals[:] = 0.0

    # ------------------------------------------------------------ public
    def solve(self, iterations: int) -> None:
        for _ in range(iterations):
            if self.iterations:
                _discount(*discount_factors(self.scheme, float(self.iterations)), self.reg, self.avg,
                          self.lreg, self.lavg)
            self._prepare(use_avg=False)
            runs = [self.rng.sample(self.unseen, self.m) for _ in range(self.runouts)]
            self._terminals(self._boards(runs))
            self._backward(CFR, -1, self.factor / self.runouts)
            self.iterations += 1

    def _root_value(self, p: int) -> float:
        return float(self.ranges[p] @ self.val[0, p])

    def exploitability(self, sample: int | None = None, chunk: int = 64) -> dict:
        """Exact in the depth-limited game when every runout is enumerated
        (the default).  ``sample`` = n evaluates n random runouts instead (a
        cheaper estimate for the flop; the best response then also knows which
        runouts are in the sample, so it reads a little high).  Chips per
        (hand pair), like ``Subgame.exploitability``."""
        self._prepare(use_avg=True)
        runs = list(itertools.combinations(self.unseen, self.m))
        if sample is not None and sample < len(runs):
            runs = random.Random(12345).sample(runs, sample)
        for i in range(0, len(runs), chunk):
            self._terminals(self._boards(runs[i : i + chunk]))
        w = self.factor / len(runs)
        z = pair_mass(self.ranges, self.order, self.n_valid, HOLE_CARDS, self.cardbuf)
        out = {}
        self._backward(EV, -1, w)
        out["value0"] = self._root_value(0) / z
        for p in (0, 1):
            self._backward(BR, p, w)
            out[f"br{p}"] = self._root_value(p) / z
        out["chips"] = 0.5 * (out["br0"] + out["br1"])
        out["pct_pot"] = 100.0 * out["chips"] / float(self.root.pot)
        return out

    def strategy(self, node: int) -> np.ndarray:
        """(1326, k) average strategy at a decision node (uniform for unseen hands)."""
        k = int(self.tree.num_children[node])
        w = self.avg[self.off[node] : self.off[node] + k * NUM_HOLES].reshape(NUM_HOLES, k)
        tot = w.sum(axis=1, keepdims=True)
        return np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / k)


def blueprint_values(blueprint, node: int, board5, rs: np.ndarray, ro: np.ndarray, *,
                     sp: int = 0, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The leaf evaluator on one full board, in hand space (for tests).

    ``rs``: (1326,) reach of blueprint position ``sp``; ``ro``: (kc, 1326)
    opponent reach per continuation.  Returns (vs, vo), each (kc, 1326).
    """
    bt = blueprint.tree
    bpt = (bt.kind, bt.street, bt.player, bt.committed, bt.child_start, bt.num_children, bt.child,
           bt.edge_amount)
    bps = (blueprint.off, blueprint.avg_off, blueprint.regret, blueprint.ssum)
    ro = np.atleast_2d(ro)
    kc = ro.shape[0]
    strength, order, c1, c2 = (np.zeros(NUM_HOLES, np.int64) for _ in range(4))
    bkm = np.zeros((4, NUM_HOLES), np.int64)
    nv = _prep_runout(np.asarray(board5, np.int64), int(bt.street[node]), HOLE_CARDS,
                      blueprint.cards.numba_args(), strength, order, c1, c2, bkm)
    buf = np.zeros((TOP + BP_MAX_DEPTH * BP_FRAME, NUM_HOLES))
    buf[0, :nv] = rs[order[:nv]]
    buf[1 : 1 + kc, :nv] = ro[:, order[:nv]]
    vs, vo = buf[1 + KMAX : 1 + 2 * KMAX], buf[1 + 2 * KMAX : 1 + 3 * KMAX]
    _leaf_eval(node, buf[0], buf[1 : 1 + KMAX], kc, sp, scale, bpt, bps, strength, c1, c2, bkm, nv,
               buf[TOP:], 0, np.zeros(104), np.zeros(BP_MAXK), vs, vo)
    out_s, out_o = np.zeros((kc, NUM_HOLES)), np.zeros((kc, NUM_HOLES))
    out_s[:, order[:nv]] = vs[:kc, :nv]
    out_o[:, order[:nv]] = vo[:kc, :nv]
    return out_s, out_o
