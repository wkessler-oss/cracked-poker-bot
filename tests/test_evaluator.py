import numpy as np
import pytest

from pokerbot.cards import cards_from_str
from pokerbot.evaluator import (
    category, count_all_7card_categories, evaluate, evaluate_batch, reference_rank,
)


def ev(s):
    return evaluate(np.array(cards_from_str(s)))


@pytest.mark.parametrize(
    "hand, cat",
    [
        ("AsKsQsJsTs2d3c", "straight flush"),
        ("As2s3s4s5s9d9c", "straight flush"),  # steel wheel
        ("9c9d9h9s2d3c4h", "quads"),
        ("9c9d9hKsKd2c2h", "full house"),
        ("9c9d9hKsKdKc2h", "full house"),  # two sets
        ("2h5h9hJhKh2c2d", "flush"),
        ("Ad2c3h4s5d9c9h", "straight"),  # wheel
        ("TdJcQhKsAd2c2h", "straight"),
        ("7c7d7h2s9dKcQh", "trips"),
        ("7c7d2h2s9d9cQh", "two pair"),
        ("7c7d2h3s9dKcQh", "pair"),
        ("2c4d6h8sTdQcAh", "high card"),
    ],
)
def test_categories(hand, cat):
    assert category(ev(hand)) == cat


def test_known_orderings():
    assert ev("Ad2c3h4s5d") < ev("2d3c4h5s6d")  # wheel is lowest straight
    assert ev("AsAdKcQh9s") > ev("AsAdKcQh8s")  # kicker
    assert ev("KsKdQcQh2s") > ev("KsKdJcJhAs")  # second pair beats kicker
    assert ev("AcAdAhKsKd") == ev("AcAdAsKhKc")  # suits irrelevant
    # three pairs: best two pairs + best remaining card
    assert ev("AcAdKcKd2c2dQh") == ev("AhAsKhKsQc3d4c")


def test_matches_reference_on_random_hands():
    rng = np.random.default_rng(0)
    hands = np.array([rng.choice(52, 7, replace=False) for _ in range(3000)])
    fast = evaluate_batch(hands)
    ref = [reference_rank(list(h)) for h in hands]
    # Same total order: compare every hand to its neighbour in a shuffle.
    for i in range(len(hands) - 1):
        a, b = fast[i], fast[i + 1]
        ra, rb = ref[i], ref[i + 1]
        assert (a > b) == (ra > rb) and (a == b) == (ra == rb), (hands[i], hands[i + 1])
    # Category agrees too.
    for f, r in zip(fast, ref):
        assert f >> 20 == r[0]


@pytest.mark.slow
def test_exhaustive_7card_category_counts():
    # Standard counts over all C(52,7) = 133,784,560 hands.
    expected = [23294460, 58627800, 31433400, 6461620, 6180020,
                4047644, 3473184, 224848, 41584]
    assert list(count_all_7card_categories()) == expected
