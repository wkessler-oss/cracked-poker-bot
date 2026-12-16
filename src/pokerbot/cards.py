"""Card encoding shared by every module.

A card is an int in [0, 52): ``card = rank * 4 + suit``, rank 0..12 = 2..A,
suit 0..3 = c, d, h, s.  This matches the ACPC ordering, so protocol strings
like ``"AsKd"`` map directly.
"""
from __future__ import annotations

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
NUM_CARDS = 52


def make_card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def rank_of(card: int) -> int:
    return card >> 2


def suit_of(card: int) -> int:
    return card & 3


def card_from_str(s: str) -> int:
    if len(s) != 2 or s[0] not in RANKS or s[1] not in SUITS:
        raise ValueError(f"bad card string {s!r}")
    return make_card(RANKS.index(s[0]), SUITS.index(s[1]))


def card_to_str(card: int) -> str:
    if not 0 <= card < NUM_CARDS:
        raise ValueError(f"bad card {card}")
    return RANKS[rank_of(card)] + SUITS[suit_of(card)]


def cards_from_str(s: str) -> list[int]:
    """Parse a concatenated card string such as ``"AsKd7h"``."""
    s = s.replace(" ", "")
    if len(s) % 2:
        raise ValueError(f"odd-length card string {s!r}")
    return [card_from_str(s[i : i + 2]) for i in range(0, len(s), 2)]


def cards_to_str(cards) -> str:
    return "".join(card_to_str(int(c)) for c in cards)


def deal(rng: np.random.Generator, n: int, exclude=()) -> list[int]:
    """Deal ``n`` distinct cards uniformly, avoiding ``exclude``."""
    if exclude:
        pool = np.setdiff1d(np.arange(NUM_CARDS), np.asarray(list(exclude)))
    else:
        pool = np.arange(NUM_CARDS)
    return [int(c) for c in rng.choice(pool, size=n, replace=False)]
