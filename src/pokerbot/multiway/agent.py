"""The ring-game agent: a preflop blueprint, heads-up search after the flop,
and an equity rule for multiway pots.

Preflop.  The agent follows the preflop blueprint for the table size
(``multiway/preflop.py``), keeping a pointer into its tree.  Other players'
raises are mapped onto the tree's raise sizes by pseudo-harmonic
translation of their pot fraction; its own raises are re-expressed as the
same pot fraction of the real pot.  Every action multiplies the actor's
belief (a weight per hole combo) by the blueprint's probability of that
action.  If the tree cannot follow the hand (an open-limp, too many
raises), the agent is "lost" for the rest of the preflop and uses the
equity rule.

Two-player pots.  If exactly two players see a postflop street, that pot is
embedded as a heads-up game (``HUNLState.street_root``): the pot so far is
split evenly into both players' commitments, stacks become the effective
stack, chips are scaled to a 100-chip big blind, the player first to act is
the heads-up big blind.  The agent then runs the heads-up search from the
players' beliefs: depth-limited flop/turn subgames with leaf values from a
heads-up blueprint, the exact river solver on the river, re-solving when an
opponent leaves the subgame's action set.  If the opponent acted on the
street before the agent's first decision, it first solves from the start of
the street (part of the time budget), to read that action with a strategy.

Multiway pots (and a lost preflop).  The agent estimates its equity against
the other players' beliefs by Monte Carlo and compares it with the pot
odds: raise when far ahead, call when the price is right, otherwise
check/fold; bet when checked to with enough equity.

``search_seconds`` is a hard per-decision limit, as in the heads-up agent.
"""
from __future__ import annotations

import random
import time

import numpy as np

from ..abstraction.betting_tree import SEARCH_RIVER
from ..abstraction.equity import HOLE_CARDS
from ..abstraction.isomorphism import hole_index, preflop_class
from ..agent.blueprint_agent import translate_action
from ..agent.translation import translate_raise
from ..game import RIVER as HU_RIVER
from ..game import Action, ActionType, Deal, GameConfig, HUNLState
from ..search.depth_limited import DepthLimitedSubgame
from ..search.subgame import Subgame
from .arena import TableAgent
from .equity import equity
from .preflop import DECISION, PreflopBlueprint
from .strength import action_likelihood, board_strength, preflop_rank, range_percentile
from .table import FLOP, PREFLOP, RIVER, TableConfig, TableState

NUM_HOLES = len(HOLE_CARDS)
COMBO_CLASS = np.array([preflop_class(int(a), int(b)) for a, b in HOLE_CARDS])

# Preflop safety, from live losses on 2026-12-19 (each part its own flag; pf_safe = all three):
PF_PURIFY = 0.05  # pf_purify: actions the blueprint takes less often than this are not played
PF_THIN_MASS = 5_000.0  # pf_rank: nodes whose median strategy weight per hand class is lower are
#                         undertrained: their frequencies are kept but given out by hand strength
PF_DEEP = 1.2  # pf_deep_cap: a tree all-in is a raise to the tree's stack when ours is deeper than this
PF_PUSH_BB = 40  # pf_push_top: raises of this many big blinds or more are left to the other rules
HU_BB = 100  # the heads-up engine's big blind
OVERBET = 1.5  # pot fraction from which ``overbet_reads`` reads a bet
STATION_VPIP = 0.6  # station_tilt: a player who voluntarily enters this share of pots or more ...
STATION_HANDS = 30  # ... over at least this many hands (live: leaderboard stations 86-91%, the rest ~30%)
MANIAC_3BET = 0.2  # pf_defend: a player who re-raises a single raise this often or more ...
MANIAC_CHANCES = 15  # ... over at least this many chances (DevFun maniacs 3-bet ~31%, the rest 4-7%)
HYPER_PFR = 0.4  # aggro_damp: a player who raises preflop this share of hands or more ...
HYPER_HANDS = 30  # ... over at least this many hands (DevFun's donors: PFR 44-57%; regulars 15-22%)
HYPER_AF = 8.0  # ... and, where the reads know it (the arena's AF), this aggression factor or more:
# a loose raiser with AF 4.9 (Slippin' Jimmy, PFR 66%) is not a bluffing machine (AF 23-30); damping his
# raises called down top pair against trips for 1,183 chips on 2026-12-21.
DAMP_FLOOR = 1e-3  # aggro_damp: likelihoods are floored here before tempering (no hand ruled out)
FOLDER_WTSD = 0.22  # read_bluff: a player reaching showdown in at most this share of flops seen ...
FOLDER_FLOPS = 15  # ... over at least this many flops (DevFun regulars 13-16%, fish 22%)
COMMIT_BB = 40  # eq_commit: calls of at least this many big blinds facing a re-raise are checked
_DUMMY = Deal(hole=((0, 1), (2, 3)), board=(4, 5, 6, 7, 8))


class _HeadsUp:
    """A two-player postflop street embedded as a heads-up game."""

    def __init__(self, real: TableState, street: int, seats: list[int]):
        n = real.n
        oop = min(seats, key=lambda s: (s - real.button - 1) % n)  # first to act postflop
        ip = seats[0] if seats[1] == oop else seats[1]
        self.street, self.oop, self.ip = street, oop, ip
        self.scale = HU_BB / real.config.big_blind
        pot0 = sum(real.committed) - sum(real.street_bet)
        rem = [real.stacks[s] - (real.committed[s] - real.street_bet[s]) for s in (oop, ip)]
        self.c_each = max(1, int(round(pot0 * self.scale / 2)))
        eff = int(round(min(rem) * self.scale))
        self.config = GameConfig(stack=self.c_each + max(eff, 1), small_blind=HU_BB // 2, big_blind=HU_BB)
        self.state = HUNLState.street_root(self.config, _DUMMY, 0, self.c_each, min(street, HU_RIVER))

    def hu_seat(self, real_seat: int) -> int:
        return 0 if real_seat == self.ip else 1  # heads-up seat 0 is the button (in position)

    def to_hu(self, real: TableState, seat: int, a: Action) -> Action:
        """A real action (taken in ``real``) as a legal heads-up action."""
        if a.kind != ActionType.RAISE:
            if a.kind == ActionType.FOLD and not self.state.can_fold():
                return Action.call()
            return a
        b = self.state.raise_bounds()
        if b is None:
            return Action.call()
        if a.amount >= real.street_bet[seat] + real.remaining(seat):  # real all-in
            return Action.raise_to(b[1])
        total = self.c_each + int(round(a.amount * self.scale))
        return Action.raise_to(min(max(total, b[0]), b[1]))


def purify(strategy: np.ndarray, threshold: float) -> np.ndarray:
    """Per row (hand): zero the actions below ``threshold`` and renormalise; a row
    with nothing left keeps its largest action."""
    kept = np.where(strategy >= threshold, strategy, 0.0)
    empty = kept.sum(axis=1) <= 0
    if empty.any():
        top = strategy[empty].argmax(axis=1)
        kept[empty] = 0.0
        kept[np.flatnonzero(empty), top] = 1.0
    return kept / kept.sum(axis=1, keepdims=True)


OVERBET_RATIO = 3.0  # hu_overbet_floor: a raise this many times the pot (after calling) or more


def overbets(edge_amounts: list[int], committed) -> np.ndarray:
    """Which edges are raises of more than OVERBET_RATIO pots; ``committed`` is each
    player's chips in the hand before the action, edges are raise-to totals."""
    top, pot = max(committed), sum(committed)
    after_call = pot + top - min(committed)
    return np.array([a > 0 and (a - top) > OVERBET_RATIO * after_call for a in edge_amounts])


def drop_rare(strategy: np.ndarray, columns: np.ndarray, floor: float) -> np.ndarray:
    """Zero the given columns where a hand plays them less often than ``floor``, and
    renormalise; other actions keep their relative weights."""
    s = strategy.copy()
    s[:, columns] = np.where(s[:, columns] >= floor, s[:, columns], 0.0)
    tot = s.sum(axis=1, keepdims=True)
    return np.where(tot > 0, s / np.where(tot > 0, tot, 1), strategy)


def cap_overbets(strategy: np.ndarray, columns: np.ndarray, edge_amounts: list[int]) -> np.ndarray:
    """Move the given columns' probability to the biggest other raise, or to the call
    (check) when there is none (edge amounts: fold < 0, call 0)."""
    s = strategy.copy()
    to = max(np.flatnonzero(~columns), key=lambda e: edge_amounts[e])
    s[:, to] += s[:, columns].sum(axis=1)
    s[:, columns] = 0.0
    return s


class RingAgent(TableAgent):
    def __init__(self, preflop: dict[int, PreflopBlueprint], hu_blueprint, seed: int = 0, *,
                 search_seconds: float | None = 5.0, search_iters: int = 100_000, k_cont: int = 4,
                 runouts: int = 1, equity_samples: int = 300, time_margin: float | None = None,
                 multiway_reads: bool = False, overbet_reads: bool = False, pf_safe: bool = False,
                 pf_purify: bool = False, pf_rank: bool = False, pf_deep_cap: bool = False,
                 hu_purify: float = 0.0, hu_overbet_floor: float = 0.0, hu_overbet_cap: bool = False, models=None,
                 pf_no_limp: bool = False, station_tilt: float = 0.0, station_vpip: float = STATION_VPIP,
                 station_hands: int = STATION_HANDS, pf_defend: float = 0.0, pf_light3: float = 0.0,
                 pf_flat3: float = 0.0, aggro_damp: float = 0.0, eq_escalate: float = 0.0, pf_open: float = 0.0, eq_bet: float = 2 / 3,
                 eq_thin: float = 0.0, eq_commit: float = 0.0, eq_commit_from: int = 2, eq_bluff: float = 0.0, read_bluff: float = 0.0, pf_hyper3: float = 0.0,
                 pf_hyper_call: float = 0.0, pf_shove_top: float = 0.0, pf_jam_top: float = 0.0,
                 pf_push_top: float = 0.0, name: str = "ring-agent"):
        self.preflop = preflop
        self.hu_bp = hu_blueprint
        self.rng = random.Random(seed)
        self.search_seconds, self.search_iters = search_seconds, search_iters
        self.k_cont, self.runouts = k_cont, runouts
        self.equity_samples = equity_samples
        self.multiway_reads = multiway_reads  # narrow ranges from post-flop actions in 3+ player pots
        self.overbet_reads = overbet_reads  # ... but only from bets/raises of at least OVERBET pot
        self.pf_purify = pf_purify or pf_safe  # see PF_* above
        self.pf_rank = pf_rank or pf_safe
        self.pf_deep_cap = pf_deep_cap or pf_safe
        # First into the pot preflop, never limp: the blueprint's limp share moves to its
        # smallest open raise (DevFun's winners raise first in ~20% and rarely limp).
        self.pf_no_limp = pf_no_limp
        # Facing a re-raise from a player the store (``reads``) has down as a maniac
        # (MANIAC_3BET / MANIAC_CHANCES), the strongest hands holding this share of our
        # range's fold mass call instead of folding (0: off).
        self.pf_defend = pf_defend
        self.pf_defends = 0
        # Facing one raise and no callers, the strongest hands holding this share of
        # our range's fold mass re-raise (the smallest size) instead (0: off).
        self.pf_light3 = pf_light3
        # Facing one raise and no callers, the strongest hands holding this share of
        # our range's calls re-raise (the smallest size) instead of flatting (0: off).
        self.pf_flat3 = pf_flat3
        # First in, the strongest hands holding this share of the fold mass open
        # (the smallest size) instead of folding (0: off).
        self.pf_open = pf_open
        # Facing one raise, no callers, from a player the store has down as hyper
        # (HYPER_PFR / HYPER_HANDS): the strongest hands holding pf_hyper3 of our calls
        # re-raise (the smallest size) instead, and those holding pf_hyper_call of our
        # folds call instead (0: off).  Hypers open over half their hands.
        self.pf_hyper3, self.pf_hyper_call = pf_hyper3, pf_hyper_call
        self.pf_shifts = 0
        # Equity rule (pots of 3+ players): bet size as a pot fraction, and how much
        # lower the equity needed to bet or raise for value is (0: as tuned).
        self.eq_bet, self.eq_thin = eq_bet, eq_thin
        # ... and checked to with one or two opponents left, it bets (eq_bet) this share
        # of the hands it would otherwise check (0: off).  DevFun's regulars go to
        # showdown in 13-17% of hands.
        self.eq_bluff = eq_bluff
        # Against players the reads have down as giving up before showdown (WTSD at most
        # FOLDER_WTSD over FOLDER_FLOPS flops): checked to after the flop, bet this share
        # of the hands we would check, in both the equity rule (every opponent left a
        # folder, one or two of them) and the heads-up search (its check mass moves to
        # its smallest bet) (0: off).
        self.read_bluff = read_bluff
        self.read_bluffs = 0
        self._folders: dict = {}
        # Equity rule once a street has escalated (a bet and a raise or more): each
        # re-raise narrows the raiser's range (multiway/strength.py), and we re-raise
        # only with at least this much equity, else call or fold on the price (0: off).
        # Without it two pair re-raised a set's 3-bet and 5-bet all-in 450bb deep.
        self.eq_escalate = eq_escalate
        # Equity rule facing a re-raise that costs at least COMMIT_BB to call (and not from
        # a hyper): our equity is taken against only the raiser's strongest hands on this
        # board, the top eq_commit of their range at the street's eq_commit_from-th
        # bet or raise (the opening bet counts), eq_commit**2 at the next, and so on
        # (0: off).  The equity rule otherwise
        # weighs a flop 5-bet all-in against the raiser's whole preflop range.
        self.eq_commit = eq_commit
        self.eq_commit_from = int(eq_commit_from)  # 2: facing a raise of a bet; 4: a 4-bet
        self.commit_checks = 0
        # Against a player the store has down as hyper-aggressive (HYPER_PFR / HYPER_HANDS),
        # each update of their range is tempered (likelihood ** (1 - aggro_damp)), so
        # their bets and raises narrow it less, and the heads-up search re-solves after
        # each of their post-flop actions from that wider range (0: off).
        self.aggro_damp = aggro_damp
        self._hypers: dict = {}
        self.damped_updates = 0
        # Heads-up search: actions a hand plays less often than this are dropped and the
        # rest renormalised before sampling (0: off).  A short search leaves small,
        # noisy probabilities on every action, including all-ins of 20x the pot.
        self.hu_purify = hu_purify
        # Narrower: only raises of more than OVERBET_RATIO times the pot (after calling)
        # are dropped, and only for hands that play them less often than this (0: off).
        self.hu_overbet_floor = hu_overbet_floor
        # Never make those raises: the biggest smaller one (or the call) takes their share.
        self.hu_overbet_cap = hu_overbet_cap
        # Facing a preflop all-in that costs more than PF_DEEP times the tree's stack (the tree
        # takes every all-in for one of its own stack): call only with the equity for it
        # against this top share of hands (0: off).  Live, 75 shown ones: 0.05 fits best.
        self.pf_shove_top = pf_shove_top
        # Our own preflop all-ins that put more than PF_DEEP times the tree's stack at risk: only
        # with this top share of hands; the others play the tree's other actions (0: off).  Live,
        # 35 such all-ins below the top 10% lost 14,500 +- 9,200 chips against folding.
        self.pf_jam_top = pf_jam_top
        # First in, or over one raise below PF_PUSH_BB: all-in with this top share of hands (0: off).
        # Live, 81 tight players who rarely fold call an all-in open 28% of the time, as often as a
        # small one, and 70% when they have raised themselves.
        self.pf_push_top = pf_push_top
        # Opponent models (opponents/model.py PreflopModel) mixed into the preflop belief
        # updates; players are known by name through ``seat_names`` (set before new_hand).
        self.models = models
        self.seat_names: list | None = None
        self.model_updates = 0
        # Station exploit: in heads-up search against a player the opponent store
        # (``reads``, an OpponentStore) has seen voluntarily put chips in preflop at
        # least ``station_vpip`` of the time over ``station_hands`` hands, the search
        # moves ``station_tilt`` of that player's fold probability to calling
        # (search.subgame.fold_lock).  0: off.
        self.station_tilt = station_tilt
        self.station_vpip, self.station_hands = station_vpip, station_hands
        self.reads = None
        self._stations: dict = {}
        self._maniacs: dict = {}
        self.station_solves = 0
        self._pf_mass_cache: dict = {}
        if search_seconds is not None and time_margin is None:
            time_margin = max(0.05, 0.05 * search_seconds)
        self.time_margin = time_margin or 0.0
        self.name = name
        self.hands = 0
        self.preflop_lost = 0  # hands where the preflop tree lost the hand
        self.hu_solves = 0
        self.solve_iterations = 0
        self.equity_decisions = 0
        self.timeouts = 0
        self.max_decision_seconds = 0.0
        self._tables: dict = {}
        self._iter_seconds: dict[int, float] = {}  # slowest recent iteration, per street

    def warmup(self) -> None:
        """Compile the numba code paths (some seconds) before the first timed decision."""
        board = [4, 5, 6, 7, 8]
        config = GameConfig(stack=10_000, small_blind=HU_BB // 2, big_blind=HU_BB)
        for street in (FLOP, FLOP + 1):
            st = HUNLState.street_root(config, _DUMMY, 0, 1_000, street)
            DepthLimitedSubgame(st, np.ones((2, NUM_HOLES)), self.hu_bp, searcher=0,
                                board=board[: street + 2], k_cont=self.k_cont,
                                runouts=self.runouts).solve(2)
        st = HUNLState.street_root(config, _DUMMY, 0, 1_000, HU_RIVER)
        Subgame(st, np.ones((2, NUM_HOLES)), SEARCH_RIVER, board=np.asarray(board, np.int64)).solve(2)
        equity((0, 1), board[:3], [np.ones(NUM_HOLES)], 10, random.Random(0))
        if self.pf_rank:
            preflop_rank()  # cached hand ranking for thin preflop nodes

    # ------------------------------------------------------------ hand state
    def new_hand(self, seat: int, n: int, button: int) -> None:
        super().new_hand(seat, n, button)
        self.hands += 1
        self.real: TableState | None = None
        self.seen = 0
        self.beliefs = np.ones((n, NUM_HOLES))
        self._stations = {}
        self._maniacs: dict = {}
        self._hypers = {}
        self._folders = {}
        self.pf = self.preflop.get(n)
        self.pf_node = 0
        self.pf_lost = self.pf is None
        self.first = button if n == 2 else (button + 3) % n  # first to act preflop
        self.hu: _HeadsUp | None = None
        self.sub = None
        self.sub_node = 0

    def _tree_seat(self, seat: int) -> int:
        return (seat - self.first) % self.n

    def _lose_preflop(self) -> None:
        if not self.pf_lost:
            self.pf_lost = True
            self.preflop_lost += 1

    # ------------------------------------------------------------ syncing
    def _sync(self, view: TableState) -> None:
        if self.real is None:
            self.real = TableState.new_hand(view.config, view.stacks, view.button,
                                            [(-1, -1)] * view.n, (-1,) * 5)
        self._board = view.board
        flat = [(st, s, a) for st, h in enumerate(view.history) for s, a in h]
        for st, s, a in flat[self.seen :]:
            if s != self.seat:
                self._observe(st, s, a)
            self.real.apply(a)
            self.seen += 1

    def _observe(self, street: int, seat: int, a: Action) -> None:
        if street == PREFLOP:
            e = self._pf_edge(seat, a)
            lk = self._model_likelihood(seat, a)
            if e is None:
                self._lose_preflop()
                if lk is not None:  # off the tree the model alone still narrows the range
                    self._update(seat, lk[1] * lk[0] + (1 - lk[1]))
            else:
                self._pf_advance(seat, e, lk)
            return
        if self._players_at_start(street) >= 3:
            if self.multiway_reads or self.overbet_reads:
                self._read_multiway(street, seat, a)
            elif self.eq_escalate > 0 and a.kind == ActionType.RAISE and self._street_raises(street) >= 1:
                self._read_multiway(street, seat, a, force=True)  # a re-raise: the one read we trust
            return
        hu = self.hu
        if hu is None or hu.street != street:
            return  # a heads-up street the agent has not reached a decision on yet
        ha = hu.to_hu(self.real, seat, a)
        if self.sub is not None:
            t, n = self.sub.tree, self.sub_node
            e = translate_action(t, n, hu.state, ha, self.rng)
            s0 = int(t.child_start[n])
            exact = e is not None and hu.state.child(ha).committed == list(t.committed[t.child[s0 + e]])
            if e is not None:
                self._update(seat, self.sub.strategy(n)[:, e])
            if exact and not (self.aggro_damp > 0 and self.is_hyper(seat)):
                self.sub_node = int(t.child[s0 + e])
            else:  # off the tree, or a hyper acted: re-solve from here with the new ranges
                self.sub = None
        hu.state.apply(ha)

    def _players_at_start(self, street: int) -> int:
        folded = sum(1 for st in range(street) for _, a in self.real.history[st] if a.kind == ActionType.FOLD)
        return self.n - folded

    def _street_raises(self, street: int) -> int:
        """Bets and raises so far on ``street`` (in the agent's replica)."""
        return sum(1 for _, x in self.real.history[street] if x.kind == ActionType.RAISE)

    def _read_multiway(self, street: int, seat: int, a: Action, force: bool = False) -> None:
        """Narrow a player's range from a post-flop action in a 3+ player pot
        (generic strength model, ``multiway/strength.py``)."""
        board = tuple(c for c in self._board[: street + 2] if c >= 0)
        if len(board) != street + 2 or a.kind == ActionType.FOLD:
            return
        real = self.real
        to_call = real.to_call(seat)
        if a.kind == ActionType.CALL:
            kind = "call" if to_call > 0 else "check"
            frac = to_call / max(real.pot, 1)
            facing = False
        else:
            kind = "bet"
            frac = (a.amount - real.max_bet()) / max(real.pot + to_call, 1)
            facing = real.max_bet() > 0
        if not force and self.overbet_reads and not self.multiway_reads and (kind != "bet" or frac < OVERBET):
            return
        strength = board_strength(board)
        w = self.beliefs[seat]
        q = range_percentile(strength, w)
        lk = action_likelihood(q, kind, frac, facing)
        if self.aggro_damp > 0 and self.is_hyper(seat):  # a hyper's raises say little
            lk = np.power(np.maximum(lk, DAMP_FLOOR), 1.0 - self.aggro_damp)
            self.damped_updates += 1
        new = w * lk
        if new[strength >= 0].sum() > 0:
            self.beliefs[seat] = new

    # ------------------------------------------------------------ preflop
    def _pf_table(self, node: int) -> np.ndarray:
        key = (self.n, node)
        if key not in self._tables:
            self._tables[key] = self.pf.strategy_table(node)
        return self._tables[key]

    def _pf_edge(self, seat: int, a: Action) -> int | None:
        if self.pf_lost:
            return None
        t, node = self.pf.tree, self.pf_node
        if t.kind[node] != DECISION or t.player[node] != self._tree_seat(seat):
            return None
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        amounts = t.edge_amount[s0 : s0 + k]
        if a.kind == ActionType.FOLD:
            hit = np.flatnonzero(amounts == -1)
            return int(hit[0]) if len(hit) else None
        if a.kind == ActionType.CALL:
            hit = np.flatnonzero(amounts == 0)
            return int(hit[0]) if len(hit) else None
        c = t.committed[node]
        q = int(t.player[node])
        top, pot = int(c.max()), int(c.sum())
        to_call = top - int(c[q])
        edges = [e for e in range(k) if amounts[e] > 0]
        if not edges:
            return None
        real = self.real
        if a.amount >= real.street_bet[seat] + real.remaining(seat):  # real all-in
            allin = [e for e in edges if amounts[e] >= t.stack]
            if allin:
                return allin[0]
        fracs = [(amounts[e] - top) / (pot + to_call) for e in edges]
        x = (a.amount - real.max_bet()) / (real.pot + real.to_call(seat))
        return edges[translate_raise(x, fracs, self.rng)]

    def _model_likelihood(self, seat: int, a: Action):
        """(P_model(action | combo) over 1326 combos, weight) for an observed
        preflop action, or None without a model, a name or chips to call."""
        if self.models is None or not self.seat_names or self.seat_names[seat] is None:
            return None
        real = self.real
        if real.to_call(seat) <= 0:
            return None
        pre = real.history[PREFLOP]
        raises = sum(1 for _, x in pre if x.kind == ActionType.RAISE)
        if raises:
            spot = "raised" if raises == 1 else "reraised"
        else:
            spot = "limped" if any(x.kind == ActionType.CALL for _, x in pre) else "unopened"
        if a.kind == ActionType.RAISE and a.amount > real.max_bet():
            kind = "raise"
        else:
            kind = "fold" if a.kind == ActionType.FOLD else "call"
        rng = np.bincount(COMBO_CLASS, weights=self.beliefs[seat], minlength=169)
        lm, w = self.models.likelihood(self.seat_names[seat], spot, kind, rng)
        if w <= 0:
            return None
        self.model_updates += 1
        return lm[COMBO_CLASS], w

    def _pf_advance(self, seat: int, e: int, lk=None) -> None:
        bp = self._pf_table(self.pf_node)[COMBO_CLASS, e]
        self._update(seat, bp if lk is None else lk[1] * lk[0] + (1 - lk[1]) * bp)
        t = self.pf.tree
        self.pf_node = int(t.child[t.child_start[self.pf_node] + e])

    def _pf_probs(self, node: int, hole) -> np.ndarray:
        cls = preflop_class(*hole)
        probs = self.pf.strategy(node, cls)
        if self.pf_rank and self._pf_mass(node) < PF_THIN_MASS:
            probs = self._pf_ranked(node, cls)
        if not self.pf_purify:
            return probs
        kept = np.where(probs >= PF_PURIFY, probs, 0.0)
        return kept / kept.sum() if kept.sum() > 0 else probs

    def _pf_mass(self, node: int) -> float:
        key = (self.n, node)
        if key not in self._pf_mass_cache:
            k = int(self.pf.tree.num_children[node])
            o = int(self.pf.off[node])
            self._pf_mass_cache[key] = float(np.median(self.pf.ssum[o:o + 169 * k].reshape(169, k).sum(1)))
        return self._pf_mass_cache[key]

    def _pf_ranked(self, node: int, cls: int) -> np.ndarray:
        """The node's action frequencies over our range, handed out by hand
        strength: the most aggressive action to the strongest hands, fold to
        the weakest.  Returns the action mix for class ``cls``."""
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        tab = self._pf_table(node)
        w = np.bincount(COMBO_CLASS, weights=self.beliefs[self.seat], minlength=169)
        total = w.sum()
        if total <= 0:
            return tab[cls]
        freq = (w[:, None] * tab).sum(0) / total
        rank = np.asarray(preflop_rank())
        strong = np.argsort(-rank)
        cum = np.cumsum(w[strong]) / total
        pos = int(np.flatnonzero(strong == cls)[0])
        hi = cum[pos]
        lo = hi - w[cls] / total
        by_aggression = np.argsort(-t.edge_amount[s0:s0 + k], kind="stable")  # all-in first, fold last
        bounds = np.concatenate([[0.0], np.cumsum(freq[by_aggression])])
        probs = np.zeros(k)
        for i, e in enumerate(by_aggression):
            probs[e] = max(0.0, min(hi, bounds[i + 1]) - max(lo, bounds[i]))
        if probs.sum() <= 0:  # a class outside our range: the action at its place in the order
            i = min(int(np.searchsorted(bounds, hi, side="left")) - 1, k - 1)
            probs[by_aggression[max(i, 0)]] = 1.0
        return probs / probs.sum()

    def _no_limp_edges(self, node: int) -> tuple[int, int] | None:
        """(limp edge, smallest open-raise edge) when we are first in with chips to call."""
        real = self.real
        if real.to_call() <= 0 or any(a.kind != ActionType.FOLD for _, a in real.history[PREFLOP]):
            return None
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        amts = [int(t.edge_amount[s0 + e]) for e in range(k)]
        raises = [e for e in range(k) if amts[e] > 0]
        if 0 not in amts or not raises:
            return None
        return amts.index(0), min(raises, key=lambda e: amts[e])

    def is_hyper(self, seat: int) -> bool:
        """Whether the store has ``seat``'s player raising preflop at least HYPER_PFR
        of hands over HYPER_HANDS hands (cached per hand)."""
        if seat not in self._hypers:
            name = self.seat_names[seat] if self.seat_names else None
            yes = False
            if self.reads is not None and name is not None and seat != self.seat:
                est = self.reads.estimate(name, "pfr", 0)
                yes = est.opportunities >= HYPER_HANDS and est.value >= HYPER_PFR
                if yes:
                    af = self.reads.estimate(name, "af_share", -1)
                    if af.opportunities >= HYPER_HANDS and af.raw < HYPER_AF / (1.0 + HYPER_AF):
                        yes = False
            self._hypers[seat] = yes
        return self._hypers[seat]

    def is_folder(self, seat: int) -> bool:
        """Whether the reads have ``seat``'s player reaching showdown in at most FOLDER_WTSD
        of the flops they see, over FOLDER_FLOPS flops or more (cached per hand)."""
        if seat not in self._folders:
            name = self.seat_names[seat] if self.seat_names else None
            yes = False
            if self.reads is not None and name is not None and seat != self.seat:
                est = self.reads.estimate(name, "wtsd", -1)
                yes = est.opportunities >= FOLDER_FLOPS and est.value <= FOLDER_WTSD
            self._folders[seat] = yes
        return self._folders[seat]

    def _update(self, seat: int, likelihood) -> None:
        """Multiply ``seat``'s range by an action's likelihood (tempered for hypers)."""
        if self.aggro_damp > 0 and seat != self.seat and self.is_hyper(seat):
            likelihood = np.power(np.maximum(likelihood, DAMP_FLOOR), 1.0 - self.aggro_damp)
            self.damped_updates += 1
        self.beliefs[seat] *= likelihood

    def is_maniac(self, seat: int) -> bool:
        """Whether the store has ``seat``'s player re-raising single raises at least
        MANIAC_3BET of the time over MANIAC_CHANCES chances (cached per hand)."""
        if seat not in self._maniacs:
            name = self.seat_names[seat] if self.seat_names else None
            yes = False
            if self.reads is not None and name is not None:
                est = self.reads.estimate(name, "three_bet", 0)
                yes = est.opportunities >= MANIAC_CHANCES and est.value >= MANIAC_3BET
            self._maniacs[seat] = yes
        return self._maniacs[seat]

    def _shift_columns(self, node: int):
        """(source edge, target edge, per-class share of the source moved to the
        target) for the first preflop shift that applies here, else None:

        pf_defend   a maniac re-raised (two or more raises): fold -> call
        pf_hyper3   one raise, from a hyper, no callers yet: call -> the smallest re-raise
        pf_hyper_call  the same spot: fold -> call
        pf_flat3    one raise and no callers yet: call -> the smallest re-raise
        pf_light3   one raise and no callers yet: fold -> the smallest re-raise
        pf_open     first in (only folds before us): fold -> the smallest open

        The share goes to the strongest classes first until that option's share of
        our range's mass on the source edge at the node has moved."""
        real = self.real
        if real.to_call() <= 0:
            return None
        pre = real.history[PREFLOP]
        raisers = [s for s, a in pre if a.kind == ActionType.RAISE]
        t = self.pf.tree
        s0, k = int(t.child_start[node]), int(t.num_children[node])
        amts = [int(t.edge_amount[s0 + e]) for e in range(k)]
        if -1 not in amts:
            return None
        raises = [e for e in range(k) if amts[e] > 0]
        smallest = min(raises, key=lambda e: amts[e]) if raises else None
        target, src = None, amts.index(-1)
        lone = len(raisers) == 1 and smallest is not None and not any(a.kind == ActionType.CALL for _, a in pre)
        if self.pf_defend > 0 and len(raisers) >= 2 and 0 in amts and self.is_maniac(raisers[-1]):
            target, frac = amts.index(0), self.pf_defend
            self.pf_defends += 1
        elif self.pf_hyper3 > 0 and lone and 0 in amts and self.is_hyper(raisers[0]):
            target, frac, src = smallest, self.pf_hyper3, amts.index(0)
        elif self.pf_hyper_call > 0 and lone and 0 in amts and self.is_hyper(raisers[0]):
            target, frac = amts.index(0), self.pf_hyper_call
        elif self.pf_flat3 > 0 and lone and 0 in amts:
            target, frac, src = smallest, self.pf_flat3, amts.index(0)
        elif self.pf_light3 > 0 and lone:
            target, frac = smallest, self.pf_light3
        elif self.pf_open > 0 and not raisers and smallest is not None \
                and all(a.kind == ActionType.FOLD for _, a in pre):
            target, frac = smallest, self.pf_open
        if target is None:
            return None
        mass = np.bincount(COMBO_CLASS, weights=self.beliefs[self.seat], minlength=169)
        mass = mass * self._pf_table(node)[:, src]
        total = mass.sum()
        if total <= 0:
            return None
        strong = np.argsort(-np.asarray(preflop_rank()))
        hi = np.cumsum(mass[strong]) / total
        lo = hi - mass[strong] / total
        part = np.where(hi > lo, np.clip((frac - lo) / np.maximum(hi - lo, 1e-12), 0, 1), 0.0)
        share = np.zeros(169)
        share[strong] = part
        self.pf_shifts += 1
        return src, target, share

    def _deep_shove_act(self, view: TableState) -> Action | None:
        """pf_shove_top: call or fold to an all-in much deeper than the tree, else None."""
        real, me = self.real, self.seat
        cost = real.to_call()
        if not self.pf_shove_top or self.pf is None:
            return None
        deep = PF_DEEP * self.pf.config.stack_bb * real.config.big_blind
        raiser = next((s for s, a in reversed(real.history[PREFLOP]) if a.kind == ActionType.RAISE), None)
        if raiser is None or not real.all_in(raiser) or cost <= deep:
            return None
        top = np.asarray(preflop_rank())[COMBO_CLASS] >= 1.0 - self.pf_shove_top
        weights = [np.where(top, 1.0, 0.0) if real.committed[s] > deep else self.beliefs[s]
                   for s in real.in_hand() if s != me and (real.all_in(s) or real.committed[s] > deep)]
        eq = equity(view.hole[me], (), weights, self.equity_samples, self.rng)
        ours = real.committed[me] + cost
        pot = sum(min(c, ours) for c in real.committed)
        self._lose_preflop()  # the tree has no such call: the equity rule plays on from here
        return Action.call() if eq > cost / (pot + cost) + 0.05 else Action.fold()

    def _push_act(self, hole) -> Action | None:
        """pf_push_top: all-in with the strongest hands, first in or over one normal raise, else None."""
        real = self.real
        b = real.raise_bounds()
        if not self.pf_push_top or b is None or self._street_raises(PREFLOP) > 1 \
                or real.max_bet() >= PF_PUSH_BB * real.config.big_blind \
                or preflop_rank()[preflop_class(*hole)] < 1.0 - self.pf_push_top:
            return None
        self._lose_preflop()
        return Action.raise_to(b[1])

    def _strong_jams(self, table: np.ndarray, classes, amounts) -> np.ndarray:
        """pf_jam_top: action mixes (one row per hand class in ``classes``) with the all-ins of
        the weaker hands moved to their other actions, in proportion (all to the fold, or the
        call, when there are none)."""
        jam = np.asarray(amounts) >= self.pf.tree.stack
        weak = np.asarray(preflop_rank())[classes] < 1.0 - self.pf_jam_top
        t = table.copy()
        t[np.ix_(weak, jam)] = 0.0
        left = t.sum(axis=1)
        t[left <= 0, int(np.argmin(amounts))] = 1.0
        return t / t.sum(axis=1, keepdims=True)

    def _deep_jam(self) -> bool:
        """Would an all-in here put more than PF_DEEP times the tree's stack at risk?"""
        real, me = self.real, self.seat
        risk = min(real.stacks[me], max(real.stacks[s] for s in real.in_hand() if s != me))
        return risk > PF_DEEP * self.pf.config.stack_bb * real.config.big_blind

    def _pf_act(self, hole) -> Action | None:
        if self.pf_lost:
            return None
        t, node, real = self.pf.tree, self.pf_node, self.real
        if t.kind[node] != DECISION or t.player[node] != self._tree_seat(self.seat):
            self._lose_preflop()
            return None
        probs = self._pf_probs(node, hole)
        table = self._pf_table(node)
        strong_jams = self.pf_jam_top > 0 and self._deep_jam()
        if strong_jams:
            amounts = t.edge_amount[int(t.child_start[node]):][:int(t.num_children[node])]
            table = self._strong_jams(table, np.arange(169), amounts)
            probs = self._strong_jams(probs[None], [preflop_class(*hole)], amounts)[0]
        limp_to = self._no_limp_edges(node) if self.pf_no_limp else None
        if limp_to is not None:
            call, opener = limp_to
            probs = probs.copy()
            probs[opener] += probs[call]
            probs[call] = 0.0
        shifting = self.pf_defend > 0 or self.pf_flat3 > 0 or self.pf_light3 > 0 or self.pf_open > 0 \
            or self.pf_hyper3 > 0 or self.pf_hyper_call > 0
        shift = self._shift_columns(node) if shifting and limp_to is None else None
        if shift is not None:
            src, target, share = shift
            cls = preflop_class(*hole)
            probs = probs.copy()
            moved = probs[src] * share[cls]
            probs[src] -= moved
            probs[target] += moved
        e = self.rng.choices(range(len(probs)), weights=probs)[0]
        amt = int(t.edge_amount[t.child_start[node] + e])
        if limp_to is not None and e == limp_to[1]:  # our range now holds the old limps too
            self._pf_advance(self.seat, e, (table[COMBO_CLASS, e] + table[COMBO_CLASS, limp_to[0]], 1.0))
        elif shift is not None and e in (shift[0], shift[1]):  # our range: the shifted columns
            src, target, share = shift
            col = table[:, target] + share * table[:, src] if e == target else (1 - share) * table[:, src]
            self._pf_advance(self.seat, e, (col[COMBO_CLASS], 1.0))
        else:
            self._pf_advance(self.seat, e, (table[COMBO_CLASS, e], 1.0) if strong_jams else None)
        if amt < 0:
            return Action.fold() if real.can_fold() else Action.call()
        if amt == 0:
            return Action.call()
        b = real.raise_bounds()
        if b is None:
            return Action.call()
        if amt >= t.stack:
            cap = self.pf.config.stack_bb * real.config.big_blind
            if self.pf_deep_cap and b[1] > PF_DEEP * cap:  # deeper than the tree: risk what it assumed
                return Action.raise_to(int(max(b[0], cap)))
            return Action.raise_to(b[1])
        c = t.committed[node]
        q = int(t.player[node])
        f = (amt - int(c.max())) / (int(c.sum()) + int(c.max()) - int(c[q]))
        target = real.max_bet() + f * (real.pot + real.to_call())
        return Action.raise_to(int(min(max(round(target), b[0]), b[1])))

    # ------------------------------------------------------------ acting
    def act(self, view: TableState) -> Action:
        t0 = time.perf_counter()
        deadline = t0 + self.search_seconds - self.time_margin if self.search_seconds else None
        self._sync(view)
        real = self.real
        hole = view.hole[self.seat]
        action = None
        if real.street == PREFLOP:
            action = self._deep_shove_act(view) or self._push_act(hole) or self._pf_act(hole)
        elif self._heads_up_street(real.street):
            action = self._hu_act(view, hole, deadline)
        if action is None:
            action = self._equity_act(view)
        real.apply(action)
        self.seen += 1
        self.max_decision_seconds = max(self.max_decision_seconds, time.perf_counter() - t0)
        return action

    def _read_bluff_hu(self, strat, t, node):
        """read_bluff in the heads-up search: against a folder, with nothing to call, move
        that share of every hand's check probability to the smallest bet."""
        villain = next((s for s in self.real.in_hand() if s != self.seat), None)
        if villain is None or self.real.to_call() > 0 or not self.is_folder(villain):
            return strat
        s0, nc = int(t.child_start[node]), int(t.num_children[node])
        amts = [int(t.edge_amount[s0 + e]) for e in range(nc)]
        bets = [e for e in range(nc) if amts[e] > 0]
        if 0 not in amts or not bets:
            return strat
        check, bet = amts.index(0), min(bets, key=lambda e: amts[e])
        strat = strat.copy()
        moved = self.read_bluff * strat[:, check]
        strat[:, bet] += moved
        strat[:, check] -= moved
        self.read_bluffs += 1
        return strat

    def _heads_up_street(self, street: int) -> bool:
        folded_before = {s for st in range(street) for s, a in self.real.history[st]
                         if a.kind == ActionType.FOLD}
        return self.n - len(folded_before) == 2 and len(self.real.in_hand()) == 2

    # ------------------------------------------------------------ heads-up search
    def _hu_act(self, view: TableState, hole, deadline) -> Action | None:
        real = self.real
        st = real.street
        if self.hu is None or self.hu.street != st:
            self.hu = _HeadsUp(real, st, real.in_hand())
            self.sub = None
            prior = real.history[st]  # opponent actions already taken this street
            if prior:
                root = self.hu.state.clone()
                budget = None if deadline is None else time.perf_counter() + 0.4 * (deadline - time.perf_counter())
                self._solve(root, view, budget)
                if self.sub is None:
                    return None
                for s, a in prior:
                    self._observe_hu_prior(s, a)
        hs = self.hu.state
        if hs.is_terminal or hs.to_act != self.hu.hu_seat(self.seat):
            return None  # the embedding lost the hand: fall back to the equity rule
        if self.sub is None:
            self._solve(self.hu.state, view, deadline)
            if self.sub is None:
                return None
        sub, node = self.sub, self.sub_node
        t = sub.tree
        strat = sub.strategy(node)
        if self.hu_purify > 0:
            strat = purify(strat, self.hu_purify)
        if self.read_bluff > 0:
            strat = self._read_bluff_hu(strat, t, node)
        if self.hu_overbet_floor > 0 or self.hu_overbet_cap:
            s0, nc = int(t.child_start[node]), int(t.num_children[node])
            amts = [int(t.edge_amount[s0 + e]) for e in range(nc)]
            big = overbets(amts, self.hu.state.committed)
            if big.any():
                strat = (cap_overbets(strat, big, amts) if self.hu_overbet_cap
                         else drop_rare(strat, big, self.hu_overbet_floor))
        probs = strat[hole_index(*hole)]
        e = self.rng.choices(range(len(probs)), weights=probs)[0]
        amt = int(t.edge_amount[t.child_start[node] + e])
        ha = Action.fold() if amt < 0 else Action.call() if amt == 0 else Action.raise_to(amt)
        self.beliefs[self.seat] *= strat[:, e]
        self.sub_node = int(t.child[t.child_start[node] + e])
        action = self._hu_to_real(ha)
        self.hu.state.apply(ha)
        return action

    def _observe_hu_prior(self, seat: int, a: Action) -> None:
        """Replay an action taken before the heads-up context existed (its
        real state is reconstructed from the table history)."""
        hu = self.hu
        before = self._real_before(seat, a)
        ha = hu.to_hu(before, seat, a)
        if self.sub is not None:
            t, n = self.sub.tree, self.sub_node
            e = translate_action(t, n, hu.state, ha, self.rng)
            s0 = int(t.child_start[n])
            exact = e is not None and hu.state.child(ha).committed == list(t.committed[t.child[s0 + e]])
            if e is not None:
                self._update(seat, self.sub.strategy(n)[:, e])
            if exact and not (self.aggro_damp > 0 and self.is_hyper(seat)):
                self.sub_node = int(t.child[s0 + e])
            else:
                self.sub = None
        hu.state.apply(ha)

    def _real_before(self, seat: int, a: Action) -> TableState:
        """The real state just before (seat, a) on the current street."""
        r = TableState.new_hand(self.real.config, self.real.stacks, self.real.button,
                                [(-1, -1)] * self.n, (-1,) * 5)
        for st, h in enumerate(self.real.history):
            for s, x in h:
                if st == self.real.street and s == seat and x == a:
                    return r
                r.apply(x)
        return r

    def _hu_to_real(self, ha: Action) -> Action:
        """A heads-up action (in the embedded game) as a legal real action."""
        real, hu = self.real, self.hu
        if ha.kind != ActionType.RAISE:
            if ha.kind == ActionType.FOLD and not real.can_fold():
                return Action.call()
            return ha
        b = real.raise_bounds()
        if b is None:
            return Action.call()
        amt = min(max(int(round((ha.amount - hu.c_each) / hu.scale)), b[0]), b[1])
        hb = hu.state.raise_bounds()
        if hb is not None and ha.amount >= hb[1] and amt >= b[1] - 1:
            amt = b[1]  # all-in for the effective stack is all-in for the shorter player
        return Action.raise_to(amt)

    def is_station(self, seat: int) -> bool:
        """Whether the store has ``seat``'s player down as a station (cached per hand)."""
        if seat not in self._stations:
            name = self.seat_names[seat] if self.seat_names else None
            yes = False
            if self.reads is not None and name is not None:
                est = self.reads.estimate(name, "vpip", 0)
                yes = est.opportunities >= self.station_hands and est.value >= self.station_vpip
            self._stations[seat] = yes
        return self._stations[seat]

    def _solve(self, state: HUNLState, view: TableState, deadline) -> None:
        hu = self.hu
        ranges = np.stack([self.beliefs[hu.ip], self.beliefs[hu.oop]])
        board = [c for c in view.board if c >= 0]
        me = hu.hu_seat(self.seat)
        opp = hu.oop if self.seat == hu.ip else hu.ip
        tilt = self.station_tilt if self.station_tilt > 0 and self.is_station(opp) else 0.0
        if state.street == HU_RIVER:
            sub = Subgame(state, ranges, SEARCH_RIVER, board=np.asarray(board, np.int64),
                          fold_tilt=tilt, locked=1 - me)
        else:
            sub = DepthLimitedSubgame(state, ranges, self.hu_bp, searcher=me,
                                      board=board, k_cont=self.k_cont, runouts=self.runouts,
                                      rng=self.rng, fold_tilt=tilt)
        for p in range(2):
            tot = sub.ranges[p].sum()
            if tot > 0:
                sub.ranges[p] /= tot
            else:
                sub.ranges[p, sub.order] = 1.0 / sub.n_valid
        # Stop before an iteration predicted to cross the deadline: 1.5x the slowest of
        # the last five, or before any, of the last solve on this street.
        recent: list[float] = []
        while sub.iterations < self.search_iters:
            now = time.perf_counter()
            guess = max(recent[-5:]) if recent else self._iter_seconds.get(state.street)
            if deadline is not None and (now >= deadline or (guess and now + 1.5 * guess > deadline)):
                break
            sub.solve(1)
            recent.append(time.perf_counter() - now)
        if recent:
            self._iter_seconds[state.street] = max(recent[-5:])
        if sub.iterations == 0:
            self.timeouts += 1
            self.sub = None
            return
        self.hu_solves += 1
        self.station_solves += tilt > 0
        self.solve_iterations += sub.iterations
        self.sub, self.sub_node = sub, 0

    # ------------------------------------------------------------ equity rule
    def _commit_equity(self, view: TableState, opps: list[int], to_call: int, eq: float) -> float:
        """eq_commit: our equity with the last raiser's range cut to its strongest hands."""
        real = self.real
        raises = self._street_raises(real.street)
        if raises < max(2, self.eq_commit_from) or to_call < COMMIT_BB * real.config.big_blind:
            return eq
        agg = next((s for s, x in reversed(real.history[real.street]) if x.kind == ActionType.RAISE), None)
        if agg is None or agg == self.seat or agg not in opps or self.is_hyper(agg):
            return eq
        board = tuple(view.visible_board())
        if len(board) < 3:  # preflop (the equity rule plays it when the blueprint is lost)
            return eq
        w = self.beliefs[agg]
        q = range_percentile(board_strength(board), w)
        start = max(2, self.eq_commit_from)
        top = np.where(q >= 1.0 - self.eq_commit ** (raises - start + 1), w, 0.0)
        if top.sum() <= 0:
            return eq
        self.commit_checks += 1
        weights = [top if o == agg else self.beliefs[o] for o in opps]
        return equity(view.hole[self.seat], board, weights, self.equity_samples, self.rng)

    def _equity_act(self, view: TableState) -> Action:
        self.equity_decisions += 1
        real, me = self.real, self.seat
        opps = [s for s in real.in_hand() if s != me]
        eq = equity(view.hole[me], view.visible_board(), [self.beliefs[o] for o in opps],
                    self.equity_samples, self.rng)
        k = len(opps)
        to_call = real.to_call()
        ours = real.committed[me] + to_call  # chips bet beyond our stack go back to the bettor
        pot = sum(min(c, ours) for c in real.committed)
        b = real.raise_bounds()
        if to_call > 0 and self.eq_commit > 0:
            eq = self._commit_equity(view, opps, to_call, eq)
        if to_call > 0:
            odds = to_call / (pot + to_call)
            need = 0.75 - 0.08 * (k - 1) - self.eq_thin
            if self.eq_escalate > 0 and self._street_raises(real.street) >= 2:
                need = self.eq_escalate  # facing a re-raise: raise again only near the nuts
            if b is not None and eq > need:
                return Action.raise_to(int(min(max(real.max_bet() + pot + to_call, b[0]), b[1])))
            return Action.call() if eq > odds + 0.05 else Action.fold()
        value = eq > 0.6 - 0.07 * (k - 1) - self.eq_thin
        bluff = self.eq_bluff > 0 and k <= 2 and real.street > PREFLOP and self.rng.random() < self.eq_bluff
        if not value and not bluff and self.read_bluff > 0 and k <= 2 and real.street > PREFLOP \
                and all(self.is_folder(o) for o in opps) and self.rng.random() < self.read_bluff:
            bluff = True
            self.read_bluffs += 1
        if b is not None and (value or bluff):
            return Action.raise_to(int(min(max(real.max_bet() + round(self.eq_bet * pot), b[0]), b[1])))
        return Action.call()
