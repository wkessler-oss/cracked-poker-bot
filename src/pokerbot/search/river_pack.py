"""All river search trees a blueprint can reach, packed for numba.

A river subgame's betting tree depends only on the pot at the start of the
river (stacks reset each hand, the big blind acts first, the minimum raise
resets to one big blind).  So we build one search tree per distinct river
pot in the blueprint tree, concatenate them into one set of flat arrays, and
map each blueprint river-root node to its subgame's root.

``edge_mark`` flags the search-tree edges that are also actions of the
blueprint's abstraction at that state, which is how LBR is kept to the same
action set whether or not the bot searches.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..abstraction.betting_tree import DECISION, SEARCH_RIVER, BettingTree, build_tree
from ..abstraction.isomorphism import NUM_HOLES
from ..game import RIVER, Deal, HUNLState

_DUMMY = Deal(hole=((0, 1), (2, 3)), board=(4, 5, 6, 7, 8))


@dataclass
class RiverPack:
    kind: np.ndarray
    player: np.ndarray
    committed: np.ndarray
    child_start: np.ndarray
    num_children: np.ndarray
    child: np.ndarray
    edge_amount: np.ndarray
    edge_mark: np.ndarray
    off: np.ndarray  # slot offset of a decision node, relative to its own subgame
    slots_of_root: np.ndarray  # total slots of the subgame rooted here (0 elsewhere)
    sub_of: np.ndarray  # blueprint node -> packed subgame root (-1 if not a river root)
    max_slots: int
    n_subgames: int

    def numba_tuple(self):
        return (self.sub_of, self.kind, self.player, self.committed, self.child_start,
                self.num_children, self.child, self.edge_amount, self.edge_mark, self.off,
                self.slots_of_root)


def river_roots(tree: BettingTree) -> np.ndarray:
    """Blueprint decision nodes where the river betting starts."""
    parent = np.full(tree.num_nodes, -1, np.int64)
    for n in tree.decision_nodes():
        s, k = tree.child_start[n], tree.num_children[n]
        parent[tree.child[s : s + k]] = n
    river = (tree.kind == DECISION) & (tree.street == RIVER)
    has_parent = parent >= 0
    roots = river & has_parent
    roots[has_parent] &= tree.street[parent[has_parent]] < RIVER
    return np.flatnonzero(roots)


def pack_river_subgames(bp_tree: BettingTree, search=SEARCH_RIVER) -> RiverPack:
    config = bp_tree.config
    roots = river_roots(bp_tree)
    by_pot: dict[int, list[int]] = {}
    for r in roots:
        c = int(bp_tree.committed[r, 0])
        assert c == bp_tree.committed[r, 1]
        by_pot.setdefault(c, []).append(int(r))

    parts = {k: [] for k in ("kind", "player", "committed", "num_children", "child",
                             "edge_amount", "edge_mark", "off", "slots")}
    sub_of = np.full(bp_tree.num_nodes, -1, np.int64)
    base = 0
    max_slots = 0
    for c, bp_nodes in sorted(by_pot.items()):
        state = HUNLState(config=config, cards=_DUMMY, button=0, committed=[c, c], street=RIVER,
                          to_act=1, min_raise_inc=config.big_blind)
        t = build_tree(search, root=state, stop_after_street=RIVER, mark=bp_tree.abstraction)
        off = np.zeros(t.num_nodes, np.int64)
        slots = 0
        for n in t.decision_nodes():
            off[n] = slots
            slots += int(t.num_children[n]) * NUM_HOLES
        slots_arr = np.zeros(t.num_nodes, np.int64)
        slots_arr[0] = slots
        max_slots = max(max_slots, slots)
        for k, arr in (("kind", t.kind), ("player", t.player), ("committed", t.committed),
                       ("num_children", t.num_children), ("child", t.child + base),
                       ("edge_amount", t.edge_amount), ("edge_mark", t.edge_mark),
                       ("off", off), ("slots", slots_arr)):
            parts[k].append(arr)
        sub_of[bp_nodes] = base
        base += t.num_nodes

    num_children = np.concatenate(parts["num_children"])
    child_start = np.zeros(len(num_children), np.int64)
    np.cumsum(num_children[:-1], out=child_start[1:])
    return RiverPack(
        kind=np.concatenate(parts["kind"]), player=np.concatenate(parts["player"]),
        committed=np.concatenate(parts["committed"]), child_start=child_start,
        num_children=num_children, child=np.concatenate(parts["child"]),
        edge_amount=np.concatenate(parts["edge_amount"]),
        edge_mark=np.concatenate(parts["edge_mark"]), off=np.concatenate(parts["off"]),
        slots_of_root=np.concatenate(parts["slots"]), sub_of=sub_of, max_slots=max(max_slots, 1),
        n_subgames=len(by_pot),
    )
