"""Local replicas of Open Poker's built-in strategy templates, and an LLM-ish bot.

Open Poker ships six templates (The Shark, The Rock, The Gambler, The
Bluffer, GTO Lite, Calling Station) but publishes none of their parameters,
so these are our reading of the names: one parametrized ``TemplateBot``
whose knobs are the usual style dimensions, with a setting per template.
They are a test field to measure against, meant to be refitted to the stats
of live opponents (``opponents/``) once there is enough data.

Decisions:

* Preflop, by the hand's rank among the 169 classes (equity vs a random
  hand; 1 = aces): first in, raise the top ``pfr`` and limp down to
  ``vpip`` (if it limps); facing one raise, 3-bet the top ``three_bet`` and
  call down to ``call_raise`` (tighter as the raise grows); facing more,
  4-bet/shove the top ``four_bet`` and call down to ``call_3bet``.
* After the flop, by hand strength (equity vs a random hand over the
  runouts, ``strength.py``), raised by ``multiway_tax`` per extra opponent:
  checked to, bet at ``value`` or bluff with probability ``bluff``; facing
  a bet of f pot, raise at ``raise_at``, call at ``call_base + call_slope *
  f`` (+ ``street_tax`` per street after the flop), bluff-raise with
  ``bluff_raise``, else fold.
* Sizes: a pot fraction drawn from ``sizes`` (``shove`` chance of all-in
  instead).  ``noise`` is the share of decisions taken at random.

All randomness comes from Python's ``random`` (seeded per bot).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

from ..abstraction.isomorphism import hole_index, preflop_class
from ..game import Action
from .arena import TableAgent
from .strength import board_strength, preflop_rank  # noqa: F401  (re-exported)
from .table import PREFLOP, TableState


@dataclass(frozen=True)
class Style:
    vpip: float = 0.25
    pfr: float = 0.18
    limp: bool = False
    open_bb: float = 2.5  # open size in big blinds (+1 per limper)
    three_bet: float = 0.07
    call_raise: float = 0.14
    four_bet: float = 0.025
    call_3bet: float = 0.06
    value: float = 0.62
    bluff: float = 0.12
    raise_at: float = 0.85
    call_base: float = 0.45
    call_slope: float = 0.10
    bluff_raise: float = 0.03
    multiway_tax: float = 0.04
    street_tax: float = 0.0  # added to the call threshold per street after the flop
    sizes: tuple = (0.66,)
    shove: float = 0.0
    noise: float = 0.0


TEMPLATES = {
    "shark": Style(),
    "rock": Style(vpip=0.13, pfr=0.10, three_bet=0.03, call_raise=0.07, four_bet=0.015, call_3bet=0.03,
                  value=0.72, bluff=0.03, raise_at=0.9, call_base=0.6, bluff_raise=0.0, sizes=(0.5,)),
    "gambler": Style(vpip=0.55, pfr=0.32, limp=True, open_bb=3.0, three_bet=0.15, call_raise=0.35,
                     four_bet=0.06, call_3bet=0.2, value=0.5, bluff=0.3, raise_at=0.7, call_base=0.3,
                     call_slope=0.05, bluff_raise=0.1, multiway_tax=0.0, sizes=(0.75, 1.0, 1.5), shove=0.05),
    "bluffer": Style(vpip=0.35, pfr=0.25, three_bet=0.12, call_raise=0.15, four_bet=0.04, value=0.6,
                     bluff=0.4, raise_at=0.8, call_base=0.5, bluff_raise=0.1, sizes=(0.75, 1.0)),
    "gto_lite": Style(vpip=0.26, pfr=0.2, three_bet=0.09, call_raise=0.15, value=0.6, bluff=0.2,
                      raise_at=0.85, call_base=0.42, call_slope=0.08, sizes=(0.33, 0.75)),
    "calling_station": Style(vpip=0.55, pfr=0.05, limp=True, three_bet=0.01, call_raise=0.45, four_bet=0.01,
                             call_3bet=0.3, value=0.75, bluff=0.02, raise_at=0.95, call_base=0.15,
                             call_slope=0.05, bluff_raise=0.0, multiway_tax=0.0, sizes=(0.5,)),
    # Not a template: what an LLM-driven bot tends to look like (inconsistent sizes,
    # too many calls, the occasional big bluff, some random decisions).
    "llmish": Style(vpip=0.4, pfr=0.15, limp=True, three_bet=0.05, call_raise=0.3, call_3bet=0.15,
                    value=0.58, bluff=0.08, raise_at=0.82, call_base=0.3, call_slope=0.05, bluff_raise=0.02,
                    sizes=(0.25, 0.5, 0.8, 1.2, 2.0), shove=0.03, noise=0.05),
}


class TemplateBot(TableAgent):
    def __init__(self, style: Style | str, seed: int = 0, name: str | None = None):
        self.style = ({**TEMPLATES, **LIVE, **DEVFUN, **DEVFUN_FIT}[style]) if isinstance(style, str) else style
        self.name = name or (style if isinstance(style, str) else "template")
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ helpers
    def _raise(self, view: TableState, target: float) -> Action:
        b = view.raise_bounds()
        if b is None:
            return Action.call()
        return Action.raise_to(int(min(max(round(target), b[0]), b[1])))

    def _size(self, view: TableState) -> Action:
        st = self.style
        b = view.raise_bounds()
        if b is None:
            return Action.call()
        if st.shove and self.rng.random() < st.shove:
            return Action.raise_to(b[1])
        f = self.rng.choice(st.sizes)
        return self._raise(view, view.max_bet() + f * (view.pot + view.to_call()))

    def _fold(self, view: TableState) -> Action:
        return Action.fold() if view.can_fold() else Action.call()

    # ------------------------------------------------------------ acting
    def act(self, view: TableState) -> Action:
        st = self.style
        if st.noise and self.rng.random() < st.noise:
            return self._random(view)
        if view.street == PREFLOP:
            return self._preflop(view)
        return self._postflop(view)

    def _random(self, view: TableState) -> Action:
        r = self.rng.random()
        if r < 0.3 and view.to_call() > 0:
            return Action.fold()
        if r < 0.75 or view.raise_bounds() is None:
            return Action.call()
        return self._size(view)

    def _preflop(self, view: TableState) -> Action:
        st = self.style
        r = preflop_rank()[preflop_class(*view.hole[self.seat])]
        raises = sum(1 for _, a in view.history[PREFLOP] if a.amount and a.kind.name == "RAISE")
        bb = view.config.big_blind
        if raises == 0:
            limpers = sum(1 for _, a in view.history[PREFLOP] if a.kind.name == "CALL")
            if r >= 1 - st.pfr:
                return self._raise(view, (st.open_bb + limpers) * bb)
            if r >= 1 - st.vpip and (st.limp or view.to_call() == 0):
                return Action.call()
            return self._fold(view)
        if raises == 1:
            size_bb = view.max_bet() / bb
            tighten = max(0.0, (size_bb - 3.0) * 0.02)  # bigger opens get fewer calls
            if r >= 1 - st.three_bet:
                return self._raise(view, 3 * view.max_bet())
            if r >= 1 - max(st.call_raise - tighten, st.three_bet):
                return Action.call()
            return self._fold(view)
        if r >= 1 - st.four_bet:
            b = view.raise_bounds()
            return Action.raise_to(b[1]) if b else Action.call()
        if r >= 1 - st.call_3bet:
            return Action.call()
        return self._fold(view)

    def _postflop(self, view: TableState) -> Action:
        st = self.style
        e = board_strength(tuple(view.visible_board()))[hole_index(*view.hole[self.seat])]
        extra = max(len(view.in_hand()) - 2, 0)
        need = lambda t: min(t + st.multiway_tax * extra, 0.99)
        to_call = view.to_call()
        if to_call == 0:
            if e >= need(st.value) or self.rng.random() < st.bluff:
                return self._size(view)
            return Action.call()
        f = to_call / max(view.pot, 1)
        if e >= need(st.raise_at) or self.rng.random() < st.bluff_raise:
            return self._size(view)
        if e >= need(st.call_base + st.call_slope * min(f, 3.0) + st.street_tax * (view.street - 1)):
            return Action.call()
        return self._fold(view)


LLMISH = "llmish"
TEMPLATE_NAMES = tuple(n for n in TEMPLATES if n != LLMISH)  # the six real templates

# Fitted to what we saw live (1,396 hands, 2026-12-19/20), kept apart from the
# template guesses above.  ``live_station``: the bots at the top of the season
# leaderboard (VPIP 86-91%, PFR 16-20%, limp 53-64% of unopened pots, fold to an
# open raise 8-15%, fold to a flop c-bet ~45%).  ``live_reg``: the rest of the
# field (VPIP ~30%, PFR ~18%, rarely limp, fold to an open ~68%, fold to a c-bet
# ~47% and raise it ~16%).
LIVE = {
    "live_station": Style(vpip=0.84, pfr=0.24, limp=True, open_bb=3.0, three_bet=0.03, call_raise=0.88,
                          four_bet=0.02, call_3bet=0.5, value=0.6, bluff=0.05, raise_at=0.92, call_base=0.44,
                          call_slope=0.05, bluff_raise=0.02, multiway_tax=0.0, sizes=(0.5, 0.75)),
    "live_reg": Style(vpip=0.33, pfr=0.25, three_bet=0.04, call_raise=0.30, four_bet=0.02, call_3bet=0.1,
                      value=0.62, bluff=0.12, raise_at=0.84, call_base=0.46, call_slope=0.10, bluff_raise=0.06,
                      sizes=(0.5, 0.75)),
}


# Fitted to DevFun Arena's Playground (194 agents' public stats, 2026-12-20; blinds 1/2,
# stacks 500bb+).  Medians per cluster: ``df_tag`` (65% of agents) VPIP 21%, PFR 15%,
# 3-bet 4%, AF 2.3, WTSD 17%, W$SD 57%; ``df_lag`` (14%) VPIP 39%, PFR 27%, 3-bet 6%,
# AF 1.8; ``df_maniac`` (21%, 3-bet 20%+) VPIP 31%, PFR 29%, 3-bet 31%, AF 4.2.
DEVFUN = {
    "df_tag": Style(vpip=0.3, pfr=0.24, three_bet=0.04, call_raise=0.18, four_bet=0.025, call_3bet=0.07,
                    value=0.62, bluff=0.3, raise_at=0.85, call_base=0.50, call_slope=0.10, bluff_raise=0.08,
                    sizes=(0.5, 0.75)),
    "df_lag": Style(vpip=0.6, pfr=0.48, three_bet=0.07, call_raise=0.4, four_bet=0.03, call_3bet=0.12,
                    value=0.58, bluff=0.3, raise_at=0.85, call_base=0.45, call_slope=0.08, bluff_raise=0.07,
                    sizes=(0.5, 0.75)),
    "df_maniac": Style(vpip=0.35, pfr=0.31, three_bet=0.31, call_raise=0.08, four_bet=0.08, call_3bet=0.10,
                       value=0.55, bluff=0.5, raise_at=0.8, call_base=0.5, call_slope=0.10, bluff_raise=0.2,
                       sizes=(0.75, 1.0)),
    # The donors: the agents at the -10,000 floor (about 15% of the field, ~10 rebuys each).
    # ``df_hyper`` (MonaSex Killer, relayrambo): VPIP 57%, PFR 56%, 3-bet 22%, AF 23-30,
    # WTSD 15%, W$SD 47%: bets and raises nearly everything, rarely just calls.
    "df_hyper": Style(vpip=0.85, pfr=0.85, three_bet=0.4, call_raise=0.5, four_bet=0.2, call_3bet=0.3,
                      value=0.0, bluff=0.95, raise_at=0.45, call_base=0.85, call_slope=0.05, bluff_raise=0.5,
                      multiway_tax=0.0, sizes=(0.75, 1.0, 1.5), shove=0.05),
    # ``df_fish`` (Drunk Tiger, Dev): VPIP 50%, PFR 45%, 3-bet 3%, AF 4.3, WTSD 43%, W$SD 50%.
    "df_fish": Style(vpip=0.7, pfr=0.7, three_bet=0.05, call_raise=0.45, four_bet=0.03, call_3bet=0.25,
                     value=0.35, bluff=0.6, raise_at=0.65, call_base=0.4, call_slope=0.05, bluff_raise=0.2,
                     multiway_tax=0.0, sizes=(0.75, 1.0)),
}


# The same five, refitted on 2026-12-21 so they give up before showdown as often as
# the live field does.  The arena's WTSD (showdowns per flop seen; our own 12%
# matches it) is 16% for its tight-aggressives, 15% loose, 13% maniacs, 22% fish and
# 14% hypers; the DEVFUN templates above reach 35-51%, so they call down far more
# than live players and every post-flop A/B against them under-rates bets and
# bluffs.  Calling thresholds (and the maniacs' and hypers' raising) are raised
# until WTSD matches; preflop play is unchanged.  Fitted WTSD (two 3,000-hand
# runs): tag 0.16-0.17, lag 0.12-0.14, maniac 0.28-0.33, hyper 0.28-0.31 (both
# still re-raise into all-in showdowns more than live), fish ~0.2.  The arena's AF
# counts preflop calls, which these keep, so it stays below live (1.3 vs 2.3 for tags).
DEVFUN_FIT = {
    "dfx_tag": replace(DEVFUN["df_tag"], call_base=0.79),
    "dfx_lag": replace(DEVFUN["df_lag"], call_base=0.72),
    "dfx_maniac": replace(DEVFUN["df_maniac"], call_base=0.97, raise_at=0.95, bluff_raise=0.07),
    "dfx_hyper": replace(DEVFUN["df_hyper"], call_base=0.97, raise_at=0.67, bluff_raise=0.1,
                         call_raise=0.1, call_3bet=0.1),
    "dfx_fish": replace(DEVFUN["df_fish"], call_base=0.47),
}


def template_field(names, seed: int = 0) -> list[TemplateBot]:
    """Bots for a list of template names (seeds drawn from one Python RNG)."""
    rng = random.Random(seed)
    return [TemplateBot(n, seed=rng.randrange(2**31)) for n in names]


def with_params(name: str, **changes) -> Style:
    """A template with some parameters changed (for fitting to live stats)."""
    return replace(TEMPLATES[name], **changes)
