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

Variance reduction on the river: once the river is reached, LBR's value is
not sampled but computed exactly as its conditional expectation given the
history (the bot's hand ~ its tracked range, the bot's actions enumerated
with their probabilities, LBR's own choices deterministic).  This is
unbiased and removes all river sampling noise.

River search (``run_lbr_with_search``): the bot re-solves each river from
public ranges with ``search.subgame`` (LBR modelled as a blueprint player,
the bot's own range not conditioned on LBR's cards).  Both bots play
identically before the river, so both river versions are evaluated in the
same hand and the difference has a tight CI.  LBR keeps the blueprint's bet
sizes in both (``edge_mark``).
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
from ..search.river_pack import pack_river_subgames
from ..search.subgame import FRAME as SUB_FRAME
from ..search.subgame import MAX_DEPTH as SUB_MAX_DEPTH
from ..search.subgame import NO_LOCK, board_strengths, cfr_plus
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


@nb.njit(inline="always")
def _sample(strat, k):
    x = np.random.random()
    acc = 0.0
    for e in range(k):
        acc += strat[e]
        if x < acc:
            return e
    return k - 1


@nb.njit(inline="always")
def _renormalise(w):
    top = 0.0
    for h in range(NUM_HOLES):
        if w[h] > top:
            top = w[h]
    if top > 0.0:
        for h in range(NUM_HOLES):
            w[h] /= top


@nb.njit
def _sub_strategy(savg, soff, node, h, k, out):
    base = soff[node] + h * k
    total = 0.0
    for a in range(k):
        total += savg[base + a]
    for a in range(k):
        out[a] = savg[base + a] / total if total > 0.0 else 1.0 / k


@nb.njit
def _solve_river(root, strength, order, n_valid, bot, bot_pub, opp_pub, iters, hole_cards, sub, sbufs):
    """The bot's river re-solve from public ranges (LBR modelled as a blueprint player)."""
    (_, skind, splayer, scommitted, scs, snc, schild, samount, smark, soff, sslots) = sub
    sreg, savg, sbuf, scardbuf, sout, ranges = sbufs
    for p in range(2):
        src = bot_pub if p == bot else opp_pub
        total = 0.0
        for h in range(NUM_HOLES):
            ranges[p, h] = src[h] if strength[h] >= 0 else 0.0
            total += ranges[p, h]
        for h in range(NUM_HOLES):  # normalise; an impossible history falls back to uniform
            if total > 0.0:
                ranges[p, h] /= total
            elif strength[h] >= 0:
                ranges[p, h] = 1.0 / n_valid
    n_slots = sslots[root]
    sreg[:n_slots] = 0.0
    savg[:n_slots] = 0.0
    cfr_plus(iters, 0, ranges, (skind, splayer, scommitted, scs, snc, schild), soff, sreg, savg,
             order, strength, n_valid, hole_cards, sbuf, scardbuf, sout, NO_LOCK, 0.0, root)


@nb.njit
def _bot_strategy(use_sub, node, h, k, buckets, off, avg_off, regret, ssum, soff, savg, out):
    if use_sub:
        _sub_strategy(savg, soff, node, h, k, out)
    else:
        node_strategy(node, buckets[h], k, off, avg_off, regret, ssum, out)


@nb.njit
def _river_ev(node, depth, w, wtot, use_sub, lbr, call_only, kind, player, committed, cs, nc, child,
              amount, mark, buckets, off, avg_off, regret, ssum, soff, savg, v, lstr, strength,
              wbuf, strat):
    """LBR's exact expected river value: the bot's hand ~ w (its range given the
    history, LBR's cards removed), the bot's actions enumerated with their
    probabilities, LBR's (deterministic) choices made as in play.  Normalised
    by ``wtot``, the range mass at the river root."""
    kd = kind[node]
    if kd == FOLD:
        mass = 0.0
        for h in range(NUM_HOLES):
            mass += w[h]
        pay = -float(committed[node, lbr]) if player[node] == lbr else float(committed[node, 1 - lbr])
        return pay * mass / wtot
    if kd != DECISION:
        s = 0.0
        for h in range(NUM_HOLES):
            if w[h] > 0.0:
                if lstr > strength[h]:
                    s += w[h]
                elif lstr < strength[h]:
                    s -= w[h]
        return s * committed[node, lbr] / wtot
    k = nc[node]
    c0 = cs[node]
    if player[node] != lbr:  # the bot: enumerate its actions
        val = 0.0
        wa = wbuf[depth + 1]
        for a in range(k):
            m = 0.0
            for h in range(NUM_HOLES):
                if w[h] > 0.0:
                    _bot_strategy(use_sub, node, h, k, buckets, off, avg_off, regret, ssum, soff, savg, strat)
                    wa[h] = w[h] * strat[a]
                    m += wa[h]
                else:
                    wa[h] = 0.0
            if m > 0.0:
                val += _river_ev(child[c0 + a], depth + 1, wa, wtot, use_sub, lbr, call_only, kind,
                                 player, committed, cs, nc, child, amount, mark, buckets, off, avg_off,
                                 regret, ssum, soff, savg, v, lstr, strength, wbuf, strat)
        return val
    # LBR: pick deterministically, exactly as in play
    total = 0.0
    wsum = 0.0
    for h in range(NUM_HOLES):
        if w[h] > 0.0:
            total += w[h]
            wsum += w[h] * v[h]
    if total == 0.0:
        return 0.0
    pick = 0
    if call_only:
        for e in range(k):
            if amount[c0 + e] == 0:
                pick = e
    else:
        wp = wsum / total
        cme = committed[node, lbr]
        cop = committed[node, 1 - lbr]
        best = -1e30
        for e in range(k):
            if not mark[c0 + e]:
                continue
            amt = amount[c0 + e]
            if amt < 0:
                ev = -float(cme)
            elif amt == 0:
                ev = (2.0 * wp - 1.0) * cop
            else:
                c = child[c0 + e]
                kc = nc[c]
                fold_e = -1
                for x in range(kc):
                    if amount[cs[c] + x] < 0:
                        fold_e = x
                sacc = 0.0
                for h in range(NUM_HOLES):
                    if w[h] == 0.0:
                        continue
                    f = 0.0
                    if fold_e >= 0:
                        _bot_strategy(use_sub, c, h, kc, buckets, off, avg_off, regret, ssum, soff, savg, strat)
                        f = strat[fold_e]
                    sacc += w[h] * (f * cop + (1.0 - f) * (2.0 * v[h] - 1.0) * amt)
                ev = sacc / total
            if ev > best:
                best = ev
                pick = e
    return _river_ev(child[c0 + pick], depth + 1, w, wtot, use_sub, lbr, call_only, kind, player,
                     committed, cs, nc, child, amount, mark, buckets, off, avg_off, regret, ssum, soff,
                     savg, v, lstr, strength, wbuf, strat)


@nb.njit
def _play(lbr, deck, kind, street, player, committed, child_start, num_children, child,
          edge_amount, off, avg_off, regret, ssum, card_args, samples, hole_cards,
          rng_w, v, acc, cnt, rem, full, seven, buckets, strat, call_only,
          bot_pub, opp_pub, search_iters, sub, sbufs, wbuf, all_marked):
    """Play one hand, LBR in seat ``lbr``.

    Returns (LBR's chips vs the blueprint, LBR's chips vs blueprint + river
    search).  Both bots play identically until the river, so when the river
    is reached it is played out twice from the same state (paired samples;
    without search, or if the hand ends earlier, the two values are equal).

    rng_w:   the bot's range as LBR sees it (LBR's own cards removed)
    bot_pub, opp_pub: public beliefs the *bot* uses for search (only the
             board removed; LBR is assumed to follow the blueprint)
    """
    search = search_iters > 0
    sub_of = sub[0]
    board = deck[4:9]
    la, lb = deck[2 * lbr], deck[2 * lbr + 1]
    oa, ob = deck[2 * (1 - lbr)], deck[2 * (1 - lbr) + 1]
    o_idx = hole_index(oa, ob)
    for h in range(NUM_HOLES):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        rng_w[h] = 0.0 if (a == la or a == lb or b == la or b == lb) else 1.0
        bot_pub[h] = 1.0
        opp_pub[h] = 1.0
    cur = -1
    node = 0
    while kind[node] == DECISION:
        st = street[node]
        if st != cur:
            cur = st
            nk = BOARD_SEEN[st]
            for h in range(NUM_HOLES):
                a, b = hole_cards[h, 0], hole_cards[h, 1]
                for i in range(nk):
                    if a == board[i] or b == board[i]:
                        rng_w[h] = 0.0
                        bot_pub[h] = 0.0
                        opp_pub[h] = 0.0
                if rng_w[h] > 0.0 or h == o_idx or (search and bot_pub[h] > 0.0):
                    buckets[h] = preflop_class(a, b) if st == 0 else lookup_bucket(st, a, b, board, *card_args)
            if st == 3:
                # River: replace sampling by LBR's exact conditional expectation
                # (same expected value, far less variance), for the blueprint
                # and, with search, for the re-solved river.
                strength, order, n_valid = board_strengths(board, hole_cards)
                lstr = strength[hole_index(la, lb)]
                if not call_only:
                    wp_vector(la, lb, board, 5, 0, hole_cards, v, acc, cnt, rem, full, seven)
                wtot = 0.0
                for h in range(NUM_HOLES):
                    wtot += rng_w[h]
                v_bp = _river_ev(node, 0, rng_w, wtot, False, lbr, call_only, kind, player, committed,
                                 child_start, num_children, child, edge_amount, all_marked, buckets,
                                 off, avg_off, regret, ssum, sub[9], sbufs[1], v, lstr, strength,
                                 wbuf, strat)
                v_s = v_bp
                if search and sub_of[node] >= 0:
                    root = sub_of[node]
                    _solve_river(root, strength, order, n_valid, 1 - lbr, bot_pub, opp_pub,
                                 search_iters, hole_cards, sub, sbufs)
                    v_s = _river_ev(root, 0, rng_w, wtot, True, lbr, call_only, sub[1], sub[2], sub[3],
                                    sub[4], sub[5], sub[6], sub[7], sub[8], buckets, off, avg_off,
                                    regret, ssum, sub[9], sbufs[1], v, lstr, strength, wbuf, strat)
                return v_bp, v_s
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
            if search:  # the bot models LBR as a blueprint player
                for h in range(NUM_HOLES):
                    if opp_pub[h] > 0.0:
                        node_strategy(node, buckets[h], k, off, avg_off, regret, ssum, strat)
                        opp_pub[h] *= strat[pick]
                _renormalise(opp_pub)
        else:
            node_strategy(node, buckets[o_idx], k, off, avg_off, regret, ssum, strat)
            pick = _sample(strat, k)
            for h in range(NUM_HOLES):
                if rng_w[h] > 0.0 or (search and bot_pub[h] > 0.0):
                    node_strategy(node, buckets[h], k, off, avg_off, regret, ssum, strat)
                    rng_w[h] *= strat[pick]
                    bot_pub[h] *= strat[pick]
            _renormalise(rng_w)
            _renormalise(bot_pub)
        node = child[cs + pick]

    if kind[node] == FOLD:
        if player[node] == lbr:
            v_bp = -float(committed[node, lbr])
        else:
            v_bp = float(committed[node, 1 - lbr])
    else:
        seven[2:] = board
        seven[0] = la
        seven[1] = lb
        s_l = evaluate(seven)
        seven[0] = oa
        seven[1] = ob
        s_o = evaluate(seven)
        sign = 1.0 if s_l > s_o else (-1.0 if s_l < s_o else 0.0)
        v_bp = sign * committed[node, lbr]
    return v_bp, v_bp  # hand ended before the river: search changes nothing


def _lbr_pairs(n_pairs, tarr, edge_amount, off, avg_off, regret, ssum, card_args, samples,
               hole_cards, out, out_search, n_chunks, call_only, search_iters, sub, max_slots,
               all_marked):
    kind, street, player, committed, child_start, num_children, child = tarr
    per = (n_pairs + n_chunks - 1) // n_chunks
    for ch in nb.prange(n_chunks):
        lo = ch * per
        hi = min(n_pairs, lo + per)
        deck = np.arange(52)
        rng_w = np.empty(NUM_HOLES)
        bot_pub = np.empty(NUM_HOLES)
        opp_pub = np.empty(NUM_HOLES)
        wbuf = np.zeros((64, NUM_HOLES))
        v = np.empty(NUM_HOLES)
        acc = np.empty(NUM_HOLES)
        cnt = np.empty(NUM_HOLES, np.int64)
        rem = np.empty(52, np.int64)
        full = np.empty(5, np.int64)
        seven = np.empty(7, np.int64)
        buckets = np.zeros(NUM_HOLES, np.int64)
        strat = np.empty(16)
        n_sl = max_slots if search_iters > 0 else 1
        sbufs = (np.zeros(n_sl), np.zeros(n_sl), np.zeros((SUB_MAX_DEPTH * SUB_FRAME, NUM_HOLES)),
                 np.zeros(104), np.zeros(NUM_HOLES), np.zeros((2, NUM_HOLES)))
        for i in range(lo, hi):
            for d in range(9):
                j = d + np.random.randint(52 - d)
                t = deck[d]
                deck[d] = deck[j]
                deck[j] = t
            total = 0.0
            total_s = 0.0
            for seat in range(2):
                vb, vs = _play(seat, deck, kind, street, player, committed, child_start,
                               num_children, child, edge_amount, off, avg_off, regret, ssum,
                               card_args, samples, hole_cards, rng_w, v, acc, cnt, rem, full,
                               seven, buckets, strat, call_only, bot_pub, opp_pub, search_iters,
                               sub, sbufs, wbuf, all_marked)
                total += vb
                total_s += vs
            out[i] = total / 2.0
            out_search[i] = total_s / 2.0


_lbr_serial = nb.njit(_lbr_pairs)
_lbr_parallel = nb.njit(parallel=True)(_lbr_pairs)


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


def _stats(x: np.ndarray, scale: float) -> MatchResult:
    n = len(x)
    ci = 1.96 * x.std(ddof=1) / math.sqrt(n) * scale if n > 1 else float("inf")
    return MatchResult(x.mean() * scale, ci, n)


def _run(bp, pairs, flop_samples, seed, parallel, call_only, search_iters, pack):
    if search_iters > 0 and pack is None:
        pack = pack_river_subgames(bp.tree)
    if pack is None:
        z1 = np.zeros(1, np.int64)
        sub = (np.full(bp.tree.num_nodes, -1, np.int64), np.zeros(1, np.int8), np.zeros(1, np.int8),
               np.zeros((1, 2), np.int32), z1, np.zeros(1, np.int32), z1, np.zeros(1, np.int32),
               np.zeros(1, np.bool_), z1, z1)
        max_slots = 1
    else:
        sub, max_slots = pack.numba_tuple(), pack.max_slots
    _seed(seed)
    out, out_s = np.zeros(pairs), np.zeros(pairs)
    fn = _lbr_parallel if parallel else _lbr_serial
    t = time.time()
    fn(pairs, tree_arrays(bp.tree), bp.tree.edge_amount, bp.off, bp.avg_off, bp.regret, bp.ssum,
       bp.cards.numba_args(), flop_samples, HOLE_CARDS, out, out_s,
       nb.get_num_threads() if parallel else 1, call_only, search_iters, sub, max_slots,
       np.ones(len(bp.tree.child), np.bool_))
    return out, out_s, time.time() - t


def run_lbr(bp, pairs: int, *, flop_samples: int = 200, seed: int = 0, parallel: bool = True,
            call_only: bool = False) -> tuple[MatchResult, float]:
    """LBR's winnings against blueprint ``bp``.  Returns (result, seconds).

    ``call_only`` replaces LBR's choices with check/call everywhere: a
    cross-check of the hand accounting against ``eval.match`` (tests only).
    """
    out, _, dt = _run(bp, pairs, flop_samples, seed, parallel, call_only, 0, None)
    return _stats(out, 1000.0 / bp.tree.config.big_blind), dt


def run_lbr_with_search(bp, pairs: int, *, search_iters: int = 200, flop_samples: int = 200,
                        seed: int = 0, parallel: bool = True, call_only: bool = False,
                        pack=None) -> dict:
    """LBR against the blueprint and against blueprint + river search, paired.

    The bot re-solves every river with ``search_iters`` CFR+ iterations
    (``search.subgame``) from public ranges; LBR keeps the blueprint's bet
    sizes.  Both versions of the river are played from the same state in the
    same hand, so ``delta`` (search minus blueprint) has a much tighter CI
    than two independent LBR runs.  ``pack`` (``pack_river_subgames``) can be
    reused across calls.
    """
    out, out_s, dt = _run(bp, pairs, flop_samples, seed, parallel, call_only, search_iters, pack)
    scale = 1000.0 / bp.tree.config.big_blind
    return {"blueprint": _stats(out, scale), "search": _stats(out_s, scale),
            "delta": _stats(out_s - out, scale), "seconds": dt}
