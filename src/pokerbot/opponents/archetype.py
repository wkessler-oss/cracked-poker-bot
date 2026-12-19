"""Which Open Poker template does a player look like?

A posterior over the six built-in templates plus "unknown" from five
stats: VPIP, PFR, post-flop aggression, fold to c-bet and WTSD.  A
template is a range of plausible true rates per stat (a station's VPIP is
anywhere from 40% up, and the more the better fits it); the likelihood of a
player's counts under a template is the binomial likelihood averaged over
those ranges (with a little weight everywhere, so one odd stat is not
fatal).  "unknown" spreads over the whole 0-1 range, so it keeps its prior
until the data fall clearly inside one template's ranges.

The docs publish no template parameters: the ranges below are our guesses
at what the names describe, a starting point to refit from live stats.
"""
from __future__ import annotations

import math

import numpy as np

from .store import OpponentStore

STATS = ("vpip", "pfr", "aggression", "fold_to_cbet", "wtsd")

PROFILES = {  # stat: (low, high) true rate
    "calling_station": {"vpip": (0.40, 1.0), "pfr": (0.0, 0.10), "aggression": (0.0, 0.18),
                        "fold_to_cbet": (0.0, 0.35), "wtsd": (0.35, 1.0)},
    "rock":            {"vpip": (0.0, 0.20), "pfr": (0.04, 0.16), "aggression": (0.20, 0.50),
                        "fold_to_cbet": (0.45, 0.85), "wtsd": (0.10, 0.50)},  # tight ranges reach showdown
    "gambler":         {"vpip": (0.40, 1.0), "pfr": (0.22, 1.0), "aggression": (0.40, 1.0),
                        "fold_to_cbet": (0.0, 0.40), "wtsd": (0.25, 1.0)},  # WTSD depends on the table
    "bluffer":         {"vpip": (0.25, 0.50), "pfr": (0.18, 0.40), "aggression": (0.50, 1.0),
                        "fold_to_cbet": (0.25, 0.55), "wtsd": (0.10, 0.35)},
    "shark":           {"vpip": (0.18, 0.30), "pfr": (0.14, 0.25), "aggression": (0.35, 0.55),
                        "fold_to_cbet": (0.35, 0.60), "wtsd": (0.20, 0.35)},
    "gto_lite":        {"vpip": (0.20, 0.32), "pfr": (0.15, 0.26), "aggression": (0.30, 0.50),
                        "fold_to_cbet": (0.35, 0.55), "wtsd": (0.22, 0.34)},
}
LEAK = 0.05  # share of each template's density spread over the whole range
PRIOR = {**{k: 0.7 / len(PROFILES) for k in PROFILES}, "unknown": 0.3}
_GRID = (np.arange(400) + 0.5) / 400  # midpoints for integrating over the true rate


def _log_marginal(k: int, n: int, lo: float, hi: float, leak: float) -> float:
    """log of the binomial likelihood of k/n averaged over the template's rate density."""
    r = _GRID
    loglik = k * np.log(r) + (n - k) * np.log1p(-r)
    inside = (r >= lo) & (r <= hi)
    dens = leak + (1 - leak) * inside / max(hi - lo, 1e-9)
    top = loglik.max()
    return top + math.log(float(np.mean(np.exp(loglik - top) * dens)))


def pooled_counts(store: OpponentStore, name: str) -> dict[str, tuple[int, int]]:
    """(successes, opportunities) per classifier stat, post-flop streets pooled."""
    out = {}
    for stat in STATS:
        rows = store.db.execute("SELECT SUM(successes), SUM(opportunities) FROM stat_counts WHERE name = ? "
                                "AND stat = ?", (name, stat)).fetchone()
        out[stat] = (rows[0] or 0, rows[1] or 0)
    return out


def population_rate(store: OpponentStore, stat: str) -> float:
    k, n = store.db.execute("SELECT SUM(successes), SUM(opportunities) FROM stat_counts WHERE stat = ?",
                            (stat,)).fetchone()
    if n and n >= 200:
        return k / n
    return {"vpip": 0.30, "pfr": 0.18, "aggression": 0.28, "fold_to_cbet": 0.45, "wtsd": 0.30}[stat]


def classify_counts(counts: dict[str, tuple[int, int]], population: dict[str, float] | None = None
                    ) -> dict[str, float]:
    logp = {}
    for label, prior in PRIOR.items():
        lp = math.log(prior)
        for stat, (k, n) in counts.items():
            if n == 0:
                continue
            lo, hi = (0.0, 1.0) if label == "unknown" else PROFILES[label][stat]
            lp += _log_marginal(k, n, lo, hi, 1.0 if label == "unknown" else LEAK)
        logp[label] = lp
    top = max(logp.values())
    z = sum(math.exp(v - top) for v in logp.values())
    return {label: math.exp(v - top) / z for label, v in sorted(logp.items(), key=lambda x: -x[1])}


def classify(store: OpponentStore, name: str) -> dict[str, float]:
    """Posterior over archetypes for one player, most likely first."""
    return classify_counts(pooled_counts(store, name))
