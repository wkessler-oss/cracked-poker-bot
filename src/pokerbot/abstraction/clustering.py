"""Clustering of equity-distribution features.

Features are sorted equity samples / quantiles (uint8), so

    EMD(x, y) = mean_i |x_i - y_i| / 255

is the exact 1-D earth mover's distance.  The cluster centre minimising the
summed L1 distance is the coordinate-wise weighted median, hence k-*medians*
(Lloyd iterations with L1 assignment and median update).  Values are uint8,
so medians come from 256-bin histograms: no sorting.

Centroids are fitted on a weighted sample and then every point is assigned.
Buckets are renumbered by mean equity so bucket 0 is the weakest.
"""
from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True, parallel=True)
def assign(X, C):
    """Nearest centroid (L1) for each row of X.  Returns (labels, distances)."""
    n, d = X.shape
    k = C.shape[0]
    labels = np.empty(n, np.int32)
    dist = np.empty(n, np.int32)
    Ci = C.astype(np.int32)
    for i in nb.prange(n):
        best = np.int32(1 << 30)
        bl = 0
        x = X[i].astype(np.int32)
        for j in range(k):
            s = np.int32(0)
            for t in range(d):
                s += abs(x[t] - Ci[j, t])
            if s < best:
                best = s
                bl = j
        labels[i] = bl
        dist[i] = best
    return labels, dist


@nb.njit(cache=True, parallel=True)
def _medians(X, labels, k, order, starts):
    """Coordinate-wise median per cluster; members are X[order[starts[j]:starts[j+1]]]."""
    d = X.shape[1]
    C = np.zeros((k, d), np.uint8)
    empty = np.zeros(k, np.bool_)
    for j in nb.prange(k):
        lo, hi = starts[j], starts[j + 1]
        if hi == lo:
            empty[j] = True
            continue
        hist = np.zeros((d, 256), np.int64)
        for m in range(lo, hi):
            row = X[order[m]]
            for t in range(d):
                hist[t, row[t]] += 1
        half = (hi - lo + 1) // 2
        for t in range(d):
            acc = 0
            for v in range(256):
                acc += hist[t, v]
                if acc >= half:
                    C[j, t] = v
                    break
    return C, empty


def _kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding under L1 (on a modest sample)."""
    C = np.empty((k, X.shape[1]), np.uint8)
    C[0] = X[rng.integers(len(X))]
    _, dist = assign(X, C[:1])
    dmin = dist.astype(np.float64)
    for j in range(1, k):
        total = dmin.sum()
        idx = rng.choice(len(X), p=dmin / total) if total > 0 else rng.integers(len(X))
        C[j] = X[idx]
        _, d = assign(X, C[j : j + 1])
        np.minimum(dmin, d, out=dmin)
    return C


def fit_kmedians(
    X: np.ndarray,
    weights: np.ndarray,
    k: int,
    *,
    sample_size: int = 400_000,
    iters: int = 25,
    seed: int = 0,
    log=None,
) -> np.ndarray:
    """Fit k centroids on a weight-proportional sample.  Returns (k, d) uint8."""
    rng = np.random.default_rng(seed)
    p = weights / weights.sum()
    sample = X[rng.choice(len(X), size=min(sample_size, int((weights > 0).sum())), p=p)]
    seed_pool = sample[: min(len(sample), 20 * k)]
    C = _kmeanspp(seed_pool, k, rng)
    prev = None
    for it in range(iters):
        labels, dist = assign(sample, C)
        obj = dist.mean() / X.shape[1] / 255.0
        order = np.argsort(labels, kind="stable")
        starts = np.searchsorted(labels[order], np.arange(k + 1))
        C, empty = _medians(sample, labels, k, order, starts)
        if empty.any():  # re-seed empty clusters at the worst-fit points
            worst = np.argsort(dist)[::-1][: empty.sum()]
            C[empty] = sample[worst]
        if log:
            log(f"    iter {it:2d}  mean EMD {obj:.5f}  empty {int(empty.sum())}")
        if prev is not None and abs(prev - obj) < 1e-6:
            break
        prev = obj
    return order_by_strength(C)


def order_by_strength(C: np.ndarray) -> np.ndarray:
    return C[np.argsort(C.astype(np.float64).mean(axis=1), kind="stable")]


def quantile_buckets(values: np.ndarray, weights: np.ndarray, k: int, levels: int = 65536) -> np.ndarray:
    """Map integer values in [0, levels) to k buckets of (roughly) equal weight.

    Returns a lookup table ``table[value] -> bucket``.  Equal values always share
    a bucket, so heavy ties (e.g. chopped boards) can leave a few buckets empty.
    """
    hist = np.bincount(values, weights=weights, minlength=levels)
    cdf = np.cumsum(hist)
    cdf /= cdf[-1]
    # bucket of a value = floor(k * mass strictly below its midpoint)
    mid = cdf - hist / hist.sum() / 2
    return np.minimum((mid * k).astype(np.int64), k - 1).astype(np.uint16)
