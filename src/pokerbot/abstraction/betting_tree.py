"""Abstract betting tree (card-independent), flattened into numpy arrays.

The action abstraction gives, per street and per raise depth on that street,
a list of pot-fraction bet sizes.  A fraction ``f`` means "raise by f times
the pot after calling": ``raise_to = top + f * (pot + to_call)``.  Sizes
below the legal minimum become a min-raise, sizes at or above the stack
become all-in, and duplicates are removed.

The tree is built by driving the real rules engine (``HUNLState``) with a
dummy deal, so the abstraction can never disagree with the game rules.  The
MCCFR solver walks the flat arrays; card information comes separately from
the bucketing, indexed by ``node_street``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..game import RIVER, Action, ActionType, Deal, GameConfig, HUNLState

DECISION, FOLD, SHOWDOWN = 0, 1, 2
_DUMMY_DEAL = Deal(hole=((0, 1), (2, 3)), board=(4, 5, 6, 7, 8))


@dataclass(frozen=True)
class ActionAbstraction:
    """Bet sizes as pot fractions: ``sizes[street][raise_depth]``.

    If a street has fewer depth entries than ``max_raises[street]``, the last
    entry is reused for deeper raises.
    """

    sizes: tuple[tuple[tuple[float, ...], ...], ...]
    max_raises: tuple[int, int, int, int] = (4, 3, 3, 3)
    all_in: bool = True
    name: str = "custom"

    def fractions(self, street: int, depth: int) -> tuple[float, ...]:
        per_street = self.sizes[street]
        return per_street[min(depth, len(per_street) - 1)]


# Presets for sizing experiments.  Preflop fractions: with blinds 50/100 a
# 0.5 open is a min-raise to 2bb, 0.75 -> 2.5bb, 1.0 -> 3bb.
PRESETS = {
    # Solver test game only (small-deck hold'em, exact exploitability):
    # one pot-sized bet per street plus all-in, 890 nodes.
    "micro": ActionAbstraction(
        sizes=(((1.0,),), ((1.0,),), ((1.0,),), ((1.0,),)),
        max_raises=(2, 1, 1, 1),
        name="micro",
    ),
    "tiny": ActionAbstraction(
        sizes=(((0.75,), (1.0,)), ((0.75,),), ((0.75,),), ((0.75,),)),
        max_raises=(3, 2, 2, 2),
        name="tiny",
    ),
    "small": ActionAbstraction(
        sizes=(
            ((0.75, 1.5), (1.0,)),
            ((0.33, 0.75), (1.0,)),
            ((0.5, 1.0), (1.0,)),
            ((0.5, 1.0), (1.0,)),
        ),
        max_raises=(4, 3, 3, 3),
        name="small",
    ),
    "medium": ActionAbstraction(
        sizes=(
            ((0.5, 0.75, 1.0, 1.5), (0.75, 1.0), (1.0,)),
            ((0.33, 0.75, 1.25), (0.75,), (1.0,)),
            ((0.5, 1.0, 2.0), (1.0,)),
            ((0.5, 1.0, 2.0), (1.0,)),
        ),
        max_raises=(4, 3, 3, 3),
        name="medium",
    ),
}


@dataclass
class BettingTree:
    abstraction: ActionAbstraction
    config: GameConfig
    # per node
    kind: np.ndarray = field(default=None)  # DECISION / FOLD / SHOWDOWN
    street: np.ndarray = field(default=None)
    player: np.ndarray = field(default=None)  # actor (DECISION) or folder (FOLD)
    committed: np.ndarray = field(default=None)  # (N, 2) chips, in seat order
    child_start: np.ndarray = field(default=None)
    num_children: np.ndarray = field(default=None)
    # per edge (children are contiguous per node)
    child: np.ndarray = field(default=None)
    edge_amount: np.ndarray = field(default=None)  # -1 fold, 0 call/check, else raise_to

    @property
    def num_nodes(self) -> int:
        return len(self.kind)

    def decision_nodes(self, street: int | None = None) -> np.ndarray:
        m = self.kind == DECISION
        if street is not None:
            m &= self.street == street
        return np.flatnonzero(m)

    def stats(self) -> dict:
        out = {"nodes": self.num_nodes, "terminal": int((self.kind != DECISION).sum())}
        for s, name in enumerate(("preflop", "flop", "turn", "river")):
            idx = self.decision_nodes(s)
            out[name] = {
                "decision_nodes": int(len(idx)),
                "action_slots": int(self.num_children[idx].sum()),
            }
        return out


def abstract_actions(state: HUNLState, abst: ActionAbstraction) -> list[Action]:
    """Abstract actions available in ``state`` (also used by the live agent)."""
    acts: list[Action] = []
    if state.can_fold():
        acts.append(Action.fold())
    acts.append(Action.call())
    bounds = state.raise_bounds()
    depth = sum(a.kind == ActionType.RAISE for a in state.history[state.street])
    if bounds is None or depth >= abst.max_raises[state.street]:
        return acts
    lo, hi = bounds
    top = max(state.committed)
    pot_after_call = state.pot + state.to_call()
    targets = set()
    for f in abst.fractions(state.street, depth):
        targets.add(int(min(max(round(top + f * pot_after_call), lo), hi)))
    if abst.all_in:
        targets.add(hi)
    acts.extend(Action.raise_to(t) for t in sorted(targets))
    return acts


def build_tree(abst: ActionAbstraction, config: GameConfig = GameConfig(), button: int = 0) -> BettingTree:
    """Build the tree for a hand where seat ``button`` has the button.

    The solver uses button=0 and maps seats to positions; position, not seat,
    is what matters strategically.
    """
    kind, street, player, committed = [], [], [], []
    edges: list[list[tuple[int, int]]] = []  # per node: [(amount, child id)]

    def add(state: HUNLState) -> int:
        nid = len(kind)
        committed.append(tuple(state.committed))
        edges.append([])
        street.append(min(state.street, RIVER))
        if state.folded >= 0:
            kind.append(FOLD); player.append(state.folded)
            return nid
        if state.is_terminal:
            kind.append(SHOWDOWN); player.append(-1)
            return nid
        kind.append(DECISION); player.append(state.to_act)
        for a in abstract_actions(state, abst):
            cid = add(state.child(a))
            amt = -1 if a.kind == ActionType.FOLD else (0 if a.kind == ActionType.CALL else a.amount)
            edges[nid].append((amt, cid))
        return nid

    add(HUNLState.new_hand(config, _DUMMY_DEAL, button))

    n = len(kind)
    num_children = np.array([len(e) for e in edges], np.int32)
    child_start = np.zeros(n, np.int64)
    np.cumsum(num_children[:-1], out=child_start[1:])
    flat = [x for e in edges for x in e]
    return BettingTree(
        abstraction=abst,
        config=config,
        kind=np.array(kind, np.int8),
        street=np.array(street, np.int8),
        player=np.array(player, np.int8),
        committed=np.array(committed, np.int32),
        child_start=child_start,
        num_children=num_children,
        child=np.array([c for _, c in flat], np.int64),
        edge_amount=np.array([a for a, _ in flat], np.int32),
    )
