"""Local Best Response (Lisý & Bowling, 2017): a lower bound on exploitability.

LBR plays real hands against a fixed blueprint.  It knows the blueprint's
strategy, so it tracks the blueprint's exact range (a Bayesian update over all
1,326 hole-card combos after every blueprint action) and at each of its own
postflop decisions picks the action with the highest myopic expected value:

    fold   -> lose what LBR has committed
    call   -> assume a check-down:      (2 * WP - 1) * opp_commit
    raise  -> per opponent hand h, fold with the blueprint's probability f_h
              at the next node, else check-down for the raise amount:
              sum_h range_h * (f_h * opp_commit + (1 - f_h) * (2 v_h - 1) * R)

where v_h is LBR's showdown equity against hand h over future board cards
(exact on turn and river, sampled runouts on the flop).  Using v_h per hand
(not one WP for the whole range) conditions the equity on the hands that
continue, which makes LBR a slightly stronger exploiter than in the paper.

What the number means
* LBR's actions are restricted to the blueprint's abstract actions, so the
  blueprint never needs action translation and the result is a lower bound
  on exploitability *against in-abstraction bets* in the real card game
  (cards are not abstracted for LBR).
* Preflop, LBR always calls (as in the paper), which makes the bound looser.
* The heuristic only chooses actions: the reported value is the chips LBR
  actually wins, so sampling noise in v_h never inflates the bound.

Each deal is played twice with LBR in both seats (duplicate), and results
are mbb/hand with a 95% CI over deal pairs.
"""
from __future__ import annotations

import math
import time

import numba as nb
import numpy as np

from ..abstraction.betting_tree import DECISION, FOLD
from ..abstraction.buckets import lookup_bucket
from ..abstraction.equity import HOLE_CARDS
from ..abstraction.isomorphism import NUM_HOLES, hole_index, preflop_class
from ..evaluator import evaluate
from ..solver.flat_mccfr import tree_arrays
from .match import MatchResult

BOARD_SEEN = (0, 3, 4, 5)


@nb.njit(cache=True)
def wp_vector(la, lb, board, n_known, samples, hole_cards, out, acc, cnt, rem, full, seven):
    """out[h] = LBR's (hole la, lb) showdown equity vs hand h, ties count 1/2.

    Future board cards are enumerated exactly when there are at most 46
    runouts (turn, river), otherwise ``samples`` runouts are drawn uniformly
    from the cards LBR cannot see.  Runouts colliding with h are skipped for h.
    Hands that collide with LBR's cards or the known board get -1.
    """
    used = np.zeros(52, np.bool_)
    used[la] = True
    used[lb] = True
    for i in range(n_known):
        used[board[i]] = True
        full[i] = board[i]
    n_rem = 0
    for c in range(52):
        if not used[c]:
            rem[n_rem] = c
            n_rem += 1
    acc[:] = 0.0
    cnt[:] = 0
    need = 5 - n_known
    exact = need == 0 or need == 1
    n_runouts = 1 if need == 0 else (n_rem if need == 1 else samples)
    seven[0] = la
    seven[1] = lb
    for r in range(n_runouts):
        if need == 1:
            full[4] = rem[r]
        elif not exact:
            for i in range(need):  # partial Fisher-Yates over the unseen cards
                j = i + np.random.randint(n_rem - i)
                t = rem[i]
                rem[i] = rem[j]
                rem[j] = t
                full[n_known + i] = rem[i]
        for i in range(5):
            seven[2 + i] = full[i]
        mine = evaluate(seven)
        on_board = np.zeros(52, np.bool_)
        for i in range(5):
            on_board[full[i]] = True
        for h in range(NUM_HOLES):
            a, b = hole_cards[h, 0], hole_cards[h, 1]
            if used[a] or used[b] or on_board[a] or on_board[b]:
                continue
            seven[0] = a
            seven[1] = b
            s = evaluate(seven)
            if mine > s:
                acc[h] += 1.0
            elif mine == s:
                acc[h] += 0.5
            cnt[h] += 1
        seven[0] = la
        seven[1] = lb
    for h in range(NUM_HOLES):
        out[h] = acc[h] / cnt[h] if cnt[h] > 0 else -1.0


@nb.njit(cache=True, inline="always")
def node_strategy(node, bucket, k, off, avg_off, regret, ssum, out):
    """Blueprint action probabilities (same rule as ``Blueprint.strategy``)."""
    if avg_off[node] >= 0:
        base = avg_off[node] + bucket * k
        total = 0.0
        for a in range(k):
            total += ssum[base + a]
        if total > 0.0:
            for a in range(k):
                out[a] = ssum[base + a] / total
            return
    base = off[node] + bucket * k
    total = 0.0
    for a in range(k):
        r = regret[base + a]
        out[a] = r if r > 0.0 else 0.0
        total += out[a]
    for a in range(k):
        out[a] = out[a] / total if total > 0.0 else 1.0 / k


@nb.njit
def _play(lbr, deck, kind, street, player, committed, child_start, num_children, child,
          edge_amount, off, avg_off, regret, ssum, card_args, samples, hole_cards,
          rng_w, v, acc, cnt, rem, full, seven, buckets, strat, call_only):
    """Play one hand, LBR in seat ``lbr``; returns LBR's chips won."""
    board = deck[4:9]
    la, lb = deck[2 * lbr], deck[2 * lbr + 1]
    oa, ob = deck[2 * (1 - lbr)], deck[2 * (1 - lbr) + 1]
    o_idx = hole_index(oa, ob)
    for h in range(NUM_HOLES):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        rng_w[h] = 0.0 if (a == la or a == lb or b == la or b == lb) else 1.0
    cur = -1
    node = 0
    while kind[node] == DECISION:
        st = street[node]
        if st != cur:
            cur = st
            nk = BOARD_SEEN[st]
            for h in range(NUM_HOLES):
                if rng_w[h] == 0.0:
                    continue
                a, b = hole_cards[h, 0], hole_cards[h, 1]
                for i in range(nk):
                    if a == board[i] or b == board[i]:
                        rng_w[h] = 0.0
                if rng_w[h] > 0.0 or h == o_idx:
                    buckets[h] = preflop_class(a, b) if st == 0 else lookup_bucket(st, a, b, board, *card_args)
            if st > 0 and not call_only:
                wp_vector(la, lb, board, nk, samples, hole_cards, v, acc, cnt, rem, full, seven)
        k = num_children[node]
        cs = child_start[node]
        pick = 0
        if player[node] == lbr:
            if st == 0 or call_only:
                for e in range(k):
                    if edge_amount[cs + e] == 0:
                        pick = e
            else:
                total = 0.0
                wsum = 0.0
                for h in range(NUM_HOLES):
                    if rng_w[h] > 0.0:
                        total += rng_w[h]
                        wsum += rng_w[h] * v[h]
                wp = wsum / total
                cme = committed[node, lbr]
                cop = committed[node, 1 - lbr]
                best = -1e30
                for e in range(k):
                    amt = edge_amount[cs + e]
                    if amt < 0:
                        ev = -float(cme)
                    elif amt == 0:
                        ev = (2.0 * wp - 1.0) * cop
                    else:
                        c = child[cs + e]
                        kc = num_children[c]
                        fold_e = -1
                        for x in range(kc):
                            if edge_amount[child_start[c] + x] < 0:
                                fold_e = x
                        s = 0.0
                        for h in range(NUM_HOLES):
                            w = rng_w[h]
                            if w == 0.0:
                                continue
                            f = 0.0
                            if fold_e >= 0:
                                node_strategy(c, buckets[h], kc, off, avg_off, regret, ssum, strat)
                                f = strat[fold_e]
                            s += w * (f * cop + (1.0 - f) * (2.0 * v[h] - 1.0) * amt)
                        ev = s / total
                    if ev > best:
                        best = ev
                        pick = e
        else:
            node_strategy(node, buckets[o_idx], k, off, avg_off, regret, ssum, strat)
            x = np.random.random()
            accp = 0.0
            pick = k - 1
            for e in range(k):
                accp += strat[e]
                if x < accp:
                    pick = e
                    break
            top = 0.0
            for h in range(NUM_HOLES):
                if rng_w[h] > 0.0:
                    node_strategy(node, buckets[h], k, off, avg_off, regret, ssum, strat)
                    rng_w[h] *= strat[pick]
                    if rng_w[h] > top:
                        top = rng_w[h]
            if top > 0.0:  # renormalise against underflow
                for h in range(NUM_HOLES):
                    rng_w[h] /= top
        node = child[cs + pick]

    if kind[node] == FOLD:
        if player[node] == lbr:
            return -float(committed[node, lbr])
        return float(committed[node, 1 - lbr])
    seven[2:] = board
    seven[0] = la
    seven[1] = lb
    s_l = evaluate(seven)
    seven[0] = oa
    seven[1] = ob
    s_o = evaluate(seven)
    sign = 1.0 if s_l > s_o else (-1.0 if s_l < s_o else 0.0)
    return sign * committed[node, lbr]


def _lbr_pairs(n_pairs, tarr, edge_amount, off, avg_off, regret, ssum, card_args, samples,
               hole_cards, out, n_chunks, call_only):
    kind, street, player, committed, child_start, num_children, child = tarr
    per = (n_pairs + n_chunks - 1) // n_chunks
    for ch in nb.prange(n_chunks):
        lo = ch * per
        hi = min(n_pairs, lo + per)
        deck = np.arange(52)
        rng_w = np.empty(NUM_HOLES)
        v = np.empty(NUM_HOLES)
        acc = np.empty(NUM_HOLES)
        cnt = np.empty(NUM_HOLES, np.int64)
        rem = np.empty(52, np.int64)
        full = np.empty(5, np.int64)
        seven = np.empty(7, np.int64)
        buckets = np.zeros(NUM_HOLES, np.int64)
        strat = np.empty(16)
        for i in range(lo, hi):
            for d in range(9):
                j = d + np.random.randint(52 - d)
                t = deck[d]
                deck[d] = deck[j]
                deck[j] = t
            total = 0.0
            for seat in range(2):
                total += _play(seat, deck, kind, street, player, committed, child_start,
                               num_children, child, edge_amount, off, avg_off, regret, ssum,
                               card_args, samples, hole_cards, rng_w, v, acc, cnt, rem, full,
                               seven, buckets, strat, call_only)
            out[i] = total / 2.0


_lbr_serial = nb.njit(_lbr_pairs)
_lbr_parallel = nb.njit(parallel=True)(_lbr_pairs)


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


def run_lbr(bp, pairs: int, *, flop_samples: int = 200, seed: int = 0,
            parallel: bool = True, call_only: bool = False) -> tuple[MatchResult, float]:
    """LBR's winnings against blueprint ``bp``.  Returns (result, seconds).

    ``call_only`` replaces LBR's choices with check/call everywhere: a
    cross-check of the hand accounting against ``eval.match`` (tests only).
    """
    _seed(seed)
    out = np.zeros(pairs)
    fn = _lbr_parallel if parallel else _lbr_serial
    t = time.time()
    fn(pairs, tree_arrays(bp.tree), bp.tree.edge_amount, bp.off, bp.avg_off, bp.regret, bp.ssum,
       bp.cards.numba_args(), flop_samples, HOLE_CARDS, out, nb.get_num_threads() if parallel else 1, call_only)
    dt = time.time() - t
    scale = 1000.0 / bp.tree.config.big_blind
    ci = 1.96 * out.std(ddof=1) / math.sqrt(pairs) * scale if pairs > 1 else float("inf")
    return MatchResult(out.mean() * scale, ci, pairs), dt
