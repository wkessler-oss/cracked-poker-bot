"""Card abstraction: (street, hole, board) -> bucket.

* preflop: lossless, 169 classes
* flop / turn: k-medians under EMD on equity-distribution features
* river: equity-vs-random quantile buckets

Built once (``CardAbstraction.build``), saved as a single ``.npz`` and loaded
by the solver and the agent.  ``lookup_bucket`` is numba-compiled so the
solver can call it inside its hot loop.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numba as nb
import numpy as np

from . import clustering
from .equity import HOLE_CARDS, compute_all, valid_mask
from .isomorphism import (
    BINOM, NUM_PREFLOP_CLASSES, SUIT_PERMS, BoardIndex, canonical_lookup, preflop_class,
)


@dataclass(frozen=True)
class BucketConfig:
    flop: int = 200
    turn: int = 200
    river: int = 200
    sample_size: int = 400_000
    iters: int = 25
    seed: int = 0

    @property
    def counts(self) -> tuple[int, int, int, int]:
        return (NUM_PREFLOP_CLASSES, self.flop, self.turn, self.river)


@dataclass
class CardAbstraction:
    config: BucketConfig
    # per postflop street (index 0 = flop): canonical board tables + buckets
    canon_id: tuple[np.ndarray, np.ndarray, np.ndarray]
    perm_of: tuple[np.ndarray, np.ndarray, np.ndarray]
    table: tuple[np.ndarray, np.ndarray, np.ndarray]  # (n_canon, 1326) uint16

    @property
    def counts(self):
        return self.config.counts

    def bucket(self, street: int, hole, board) -> int:
        return int(lookup_bucket(street, int(hole[0]), int(hole[1]),
                                 np.asarray(board, np.int64), *self.numba_args()))

    def numba_args(self):
        """Arrays the numba lookup needs, in a fixed order."""
        return (*self.canon_id, *self.perm_of, *self.table, BINOM, SUIT_PERMS)

    # ------------------------------------------------------------ build
    @staticmethod
    def build(config: BucketConfig = BucketConfig(), log=print) -> "CardAbstraction":
        t0 = time.time()
        idx = [BoardIndex.build(k) for k in (3, 4, 5)]
        log(f"board indexes: {[b.num_canonical for b in idx]} in {time.time() - t0:.1f}s")
        river_eq, turn_f, flop_f = compute_all(idx[2], idx[1], idx[0], log=log)

        tables = []
        for name, feats, k, bi in (("flop", flop_f, config.flop, idx[0]),
                                   ("turn", turn_f, config.turn, idx[1])):
            t = time.time()
            X = feats.reshape(-1, feats.shape[2])
            w = (valid_mask(bi.boards) * bi.weight[:, None]).reshape(-1).astype(np.float64)
            log(f"{name}: fitting {k} clusters on {int((w > 0).sum()):,} points")
            C = clustering.fit_kmedians(X, w, k, sample_size=config.sample_size,
                                        iters=config.iters, seed=config.seed, log=log)
            labels, dist = clustering.assign(X, C)
            emd = float((dist * w).sum() / w.sum() / X.shape[1] / 255.0)
            log(f"{name}: assigned all points, weighted mean EMD {emd:.5f}, {time.time() - t:.0f}s")
            tables.append(labels.reshape(feats.shape[:2]).astype(np.uint16))
            del X
        del turn_f, flop_f

        t = time.time()
        bi = idx[2]
        w = valid_mask(bi.boards) * bi.weight[:, None]
        lut = clustering.quantile_buckets(river_eq.reshape(-1), w.reshape(-1).astype(np.float64), config.river)
        tables.append(lut[river_eq])
        log(f"river: {config.river} equity buckets in {time.time() - t:.1f}s")
        log(f"card abstraction built in {time.time() - t0:.0f}s")
        return CardAbstraction(config, tuple(b.canon_id for b in idx),
                               tuple(b.perm_of for b in idx), tuple(tables))

    # ------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        arrays = {}
        for i, s in enumerate(("flop", "turn", "river")):
            arrays[f"{s}_canon"] = self.canon_id[i]
            arrays[f"{s}_perm"] = self.perm_of[i]
            arrays[f"{s}_table"] = self.table[i]
        np.savez(path, config=json.dumps(asdict(self.config)), **arrays)

    @staticmethod
    def load(path: str | Path) -> "CardAbstraction":
        z = np.load(path)
        cfg = BucketConfig(**json.loads(str(z["config"])))
        s = ("flop", "turn", "river")
        return CardAbstraction(cfg, tuple(z[f"{x}_canon"] for x in s),
                               tuple(z[f"{x}_perm"] for x in s), tuple(z[f"{x}_table"] for x in s))


@nb.njit(cache=True)
def lookup_bucket(street, a, b, board, fc, tc, rc, fp, tp, rp, ft, tt, rt, binom, perms):
    """Bucket of hole (a, b) on ``board`` (first 3/4/5 cards used by street)."""
    if street == 0:
        return preflop_class(a, b)
    if street == 1:
        d, h = canonical_lookup(a, b, board[:3], fc, fp, binom, perms)
        return ft[d, h]
    if street == 2:
        d, h = canonical_lookup(a, b, board[:4], tc, tp, binom, perms)
        return tt[d, h]
    d, h = canonical_lookup(a, b, board[:5], rc, rp, binom, perms)
    return rt[d, h]


@nb.njit(cache=True)
def all_buckets(street, board, hole_cards, fc, tc, rc, fp, tp, rp, ft, tt, rt, binom, perms):
    """Bucket of every hole combo on ``board`` (0 for combos that overlap it)."""
    out = np.zeros(hole_cards.shape[0], np.int64)
    nb_ = (0, 3, 4, 5)[street]
    for h in range(hole_cards.shape[0]):
        a, b = hole_cards[h, 0], hole_cards[h, 1]
        clash = False
        for i in range(nb_):
            if board[i] == a or board[i] == b:
                clash = True
        if not clash:
            out[h] = lookup_bucket(street, a, b, board, fc, tc, rc, fp, tp, rp, ft, tt, rt, binom, perms)
    return out
