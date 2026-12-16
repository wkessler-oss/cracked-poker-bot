"""Duplicate matches between policies that act inside the betting abstraction.

Stage 1 tool: lets us measure a blueprint against in-abstraction baselines
(call-station, uniform-random, earlier checkpoints) before action
translation exists.  Every abstract action is also applied to the real rules
engine, so each match doubles as a tree/engine consistency check.

Duplicate format: each deal is played twice with the same cards, the two
policies swapping seats, which cancels most of the card luck.  Results are
mbb/hand (thousandths of a big blind) for policy A with a 95% normal CI over
deal pairs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..abstraction.betting_tree import DECISION, BettingTree
from ..game import Action, Deal, HUNLState

RIVER = 3


class Policy:
    """Chooses an edge (child index) at a decision node of the abstract tree."""

    def choose(self, tree: BettingTree, node: int, hole, board, rng: np.random.Generator) -> int:
        raise NotImplementedError


class CallPolicy(Policy):
    def choose(self, tree, node, hole, board, rng):
        s, k = tree.child_start[node], tree.num_children[node]
        return int(np.flatnonzero(tree.edge_amount[s : s + k] == 0)[0])


class UniformPolicy(Policy):
    def choose(self, tree, node, hole, board, rng):
        return int(rng.integers(tree.num_children[node]))


class BlueprintPolicy(Policy):
    def __init__(self, blueprint, average: bool = True):
        self.bp = blueprint
        self.average = average

    def choose(self, tree, node, hole, board, rng):
        bucket = self.bp.cards.bucket(int(tree.street[node]), hole, board)
        probs = self.bp.strategy(node, bucket, average=self.average)
        return int(rng.choice(len(probs), p=probs))


def _edge_action(tree: BettingTree, node: int, e: int) -> Action:
    amt = int(tree.edge_amount[tree.child_start[node] + e])
    if amt < 0:
        return Action.fold()
    if amt == 0:
        return Action.call()
    return Action.raise_to(amt)


def play_hand(tree: BettingTree, deal: Deal, policies, rng) -> int:
    """Play one hand; seat 0 has the button.  Returns chips won by seat 0."""
    state = HUNLState.new_hand(tree.config, deal, button=0)
    node = 0
    while tree.kind[node] == DECISION:
        q = int(tree.player[node])
        assert q == state.to_act
        board = deal.board[: (0, 3, 4, 5)[tree.street[node]]]
        e = policies[q].choose(tree, node, deal.hole[q], board, rng)
        state.apply(_edge_action(tree, node, e))  # raises if the tree disagrees with the rules
        node = int(tree.child[tree.child_start[node] + e])
        assert tuple(tree.committed[node]) == tuple(state.committed)
    assert state.is_terminal
    return state.utility(0)


@dataclass
class MatchResult:
    mbb_per_hand: float
    ci95: float
    pairs: int

    def __str__(self) -> str:
        return f"{self.mbb_per_hand:+8.1f} ± {self.ci95:6.1f} mbb/hand  ({self.pairs:,} duplicate pairs)"


def duplicate_match(tree: BettingTree, a: Policy, b: Policy, pairs: int, seed: int = 0) -> MatchResult:
    rng = np.random.default_rng(seed)
    per_pair = np.empty(pairs)
    for i in range(pairs):
        deal = Deal.random(rng)
        u1 = play_hand(tree, deal, (a, b), rng)  # A on the button with hole[0]
        u2 = -play_hand(tree, deal, (b, a), rng)  # A in the big blind with hole[1]
        per_pair[i] = (u1 + u2) / 2
    scale = 1000.0 / tree.config.big_blind
    mean = per_pair.mean() * scale
    ci = 1.96 * per_pair.std(ddof=1) / math.sqrt(pairs) * scale if pairs > 1 else float("inf")
    return MatchResult(mean, ci, pairs)
