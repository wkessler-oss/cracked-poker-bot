"""Action translation: map a real bet size onto the abstraction's sizes.

Sizes are measured exactly as the action abstraction defines them: a raise
to ``raise_to`` is the fraction

    x = (raise_to - top) / (pot + to_call)

of the pot after calling.  A real size x between two abstract sizes A < B is
mapped to A with the pseudo-harmonic probability (Ganzfried & Sandholm 2013)

    P(A) = ((B - x) * (1 + A)) / ((B - A) * (1 + x))

and to B otherwise.  The mapping is randomised so that an opponent cannot
find one size that is always misread the same way.  P(A) = 1 at x = A and
0 at x = B, so a size the abstraction contains maps to itself.

Edge cases:
* below the smallest abstract size: mapped to the smallest (mapping a bet to
  a check would leave the bot facing a bet it thinks does not exist);
* above the largest: mapped between the largest and all-in, or to all-in;
* an all-in maps to the abstract all-in when there is one.
"""
from __future__ import annotations

import random

import numpy as np

from ..game import HUNLState


def bet_fraction(state: HUNLState, raise_to: int) -> float:
    """Size of ``raise_to`` as a fraction of the pot after calling, in ``state``."""
    top = max(state.committed)
    return (raise_to - top) / (state.pot + state.to_call())


def pseudo_harmonic(x: float, a: float, b: float) -> float:
    """Probability of mapping x (a <= x <= b) down to a."""
    if b <= a:
        return 1.0
    x = min(max(x, a), b)
    return ((b - x) * (1.0 + a)) / ((b - a) * (1.0 + x))


def translate_raise(x: float, sizes: list[float], rng: random.Random) -> int:
    """Index into ``sizes`` (ascending pot fractions; the last may be all-in)
    that the real size ``x`` is mapped to."""
    if not sizes:
        raise ValueError("no abstract raise sizes")
    if x <= sizes[0]:
        return 0
    if x >= sizes[-1]:
        return len(sizes) - 1
    hi = int(np.searchsorted(sizes, x))  # sizes[hi-1] < x <= sizes[hi]
    lo = hi - 1
    if x == sizes[hi]:
        return hi
    return lo if rng.random() < pseudo_harmonic(x, sizes[lo], sizes[hi]) else hi
