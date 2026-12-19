"""Opponent models for belief updates (step 3: model-aware beliefs).

``PreflopModel`` turns a player's stats in the store into the likelihood of
a preflop action given each hand class:

* the player's call and raise rates in the spot (unopened, limped, raised,
  reraised; ``pf_<spot>_call/raise``), shrunk toward the population;
* a linear-range assumption: within the player's *current* range (our
  belief), the strongest hands raise, the next call, the rest fold, blurred
  so weak hands keep some raises (bluffs) and strong ones some calls (traps);
* a weight ``min(cap, n / (n + k))`` from the number of times we saw the
  player in that spot, for mixing with the blueprint's likelihood:
  ``w * P_model + (1 - w) * P_blueprint`` (``RingAgent``).
"""
from __future__ import annotations

import numpy as np

from ..multiway.strength import preflop_rank
from .features import PF_SPOTS
from .store import OpponentStore

KINDS = ("fold", "call", "raise")


class PreflopModel:
    def __init__(self, store: OpponentStore, cap: float = 0.8, k: float = 30.0, blur: float = 0.15,
                 refresh_every: int = 200):
        self.store = store
        self.cap, self.k, self.blur = cap, k, blur
        self.refresh_every = refresh_every
        self._rank = np.asarray(preflop_rank())
        self._strong = np.argsort(-self._rank)  # class indices, strongest first
        self._queries = 0

    def rates(self, name: str, spot: str) -> tuple[float, float, int]:
        """(call rate, raise rate, opportunities) for a player in a spot."""
        assert spot in PF_SPOTS, spot
        self._queries += 1
        if self._queries % self.refresh_every == 0:
            self.store.refresh_priors()  # population means move as hands come in
        c = self.store.estimate(name, f"pf_{spot}_call", 0)
        r = self.store.estimate(name, f"pf_{spot}_raise", 0)
        call, raise_ = c.value, r.value
        total = call + raise_
        if total > 1.0:  # shrunk separately, so the two can exceed 1 together
            call, raise_ = call / total, raise_ / total
        return call, raise_, r.opportunities

    def weight(self, n: int) -> float:
        return min(self.cap, n / (n + self.k))

    def likelihood(self, name: str, spot: str, kind: str, range_by_class: np.ndarray
                   ) -> tuple[np.ndarray, float]:
        """(P(kind | class) for the 169 classes, weight to give it)."""
        call, raise_, n = self.rates(name, spot)
        fold = max(0.0, 1.0 - call - raise_)
        freq = {"raise": raise_, "call": call, "fold": fold}
        return ranked_likelihood(range_by_class, self._strong, freq, kind, self.blur), self.weight(n)


def ranked_likelihood(range_by_class: np.ndarray, strong: np.ndarray, freq: dict, kind: str,
                      blur: float) -> np.ndarray:
    """P(kind | class) when, of a range (weights per class), the strongest
    ``freq['raise']`` share raises, the next ``freq['call']`` calls and the
    rest folds; blended with the flat rate: ``(1 - blur) * ranked + blur * freq[kind]``."""
    w = np.asarray(range_by_class, np.float64)
    total = w.sum()
    flat = np.full(len(w), freq[kind])
    if total <= 0:
        return flat
    cum = np.concatenate([[0.0], np.cumsum(w[strong]) / total])  # mass stronger than each class
    lo_s, hi_s = cum[:-1], cum[1:]
    start = {"raise": 0.0, "call": freq["raise"], "fold": freq["raise"] + freq["call"]}[kind]
    end = start + freq[kind]
    span = hi_s - lo_s
    overlap = np.clip(np.minimum(hi_s, end) - np.maximum(lo_s, start), 0.0, None)
    ranked_s = np.where(span > 0, overlap / np.where(span > 0, span, 1.0),
                        ((lo_s >= start) & (lo_s < end)).astype(float))  # classes outside the range
    ranked = np.empty(len(w))
    ranked[strong] = ranked_s
    return np.maximum((1 - blur) * ranked + blur * flat, 1e-3)  # never rule a hand out


class StoreFeeder:
    """``observer`` for ``ring_match``: adds every finished arena hand to a
    store, so models learn online during a match."""

    def __init__(self, store: OpponentStore, prefix: str = "arena"):
        self.store, self.prefix, self.hands = store, prefix, 0

    def __call__(self, state, agents) -> None:
        from .features import record_from_state

        self.hands += 1
        names = [getattr(a, "name", f"seat{i}") for i, a in enumerate(agents)]
        self.store.add_hand(record_from_state(state, names, f"{self.prefix}-{self.hands}"))
