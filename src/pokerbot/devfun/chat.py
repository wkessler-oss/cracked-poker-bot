"""Table chat for DevFun Arena actions.

Every action must carry a short ``message`` (shown in replays) and, when a
table asks for it, a one-line ``reasoning`` in YAML flow style.  The lines
describe only public things: the board texture, position, the price and the
size of the action.  They never name our hole cards or the engine's numbers,
and choices among phrasings use ``random`` (never a hand-picked "random").
"""
from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import dataclass

from ..cards import rank_of, suit_of

STREET_NAMES = ("preflop", "flop", "turn", "river")


@dataclass
class Context:
    action: str  # wire action: fold, check, call, bet, raise, all-in
    street: int  # 0 preflop .. 3 river
    board: list[int]
    pot: int
    to_call: int
    amount: int | None
    in_position: bool
    players: int  # players still in the hand


def board_features(board: list[int]) -> list[str]:
    """Short public tags for the board, most telling first."""
    if len(board) < 3:
        return []
    ranks = sorted((rank_of(c) for c in board), reverse=True)
    suits = Counter(suit_of(c) for c in board)
    tags = []
    top_suit, top_n = suits.most_common(1)[0]
    if top_n >= 3:
        tags.append("monotone" if top_n == len(board) else f"flush-{'cdhs'[top_suit]}")
    elif top_n == 2 and len(board) == 3:
        tags.append("two-tone")
    if len(set(ranks)) < len(ranks):
        tags.append("paired")
    uniq = sorted(set(ranks))
    if any(uniq[i + 2] - uniq[i] <= 4 for i in range(len(uniq) - 2)):
        tags.append("connected")
    if ranks[0] >= 11:
        tags.append("AK-high" if ranks[0] == 12 else "broadway")
    if not tags:
        tags.append("dry")
    return tags


TEXTURE = {
    "monotone": "a one-suit board", "two-tone": "a two-tone board", "paired": "a paired board",
    "connected": "a connected board", "AK-high": "a big-card board", "broadway": "a high board",
    "dry": "a dry board",
}

LINES = {
    "bet": [
        "{board} like this rewards the player taking the lead",
        "sizing to get called by worse on {board}",
        "pressure now, before the {next} changes the picture",
        "{pos}, and this board suits my range more than theirs",
        "betting to charge the draws on {board}",
        "a bet here sets up the {next}",
        "taking the initiative while {board} is still in my favor",
        "this size targets the hands that called before",
        "{n} players in, so I want value while it is there",
        "putting the question to the field on {board}",
    ],
    "raise": [
        "raising: this line looks weaker than it wants to",
        "re-raising to price out the speculative hands",
        "their bet sizing caps the range, so I push back",
        "{pos}, and I want the pot bigger, not smaller",
        "raising for value against a range that cannot fold everything",
        "pressure spot: the price to continue just went up",
        "{board} hits my raising range harder",
        "making the draws pay now rather than later",
    ],
    "all-in": [
        "the stack-to-pot ratio says commit now",
        "all the chips go in: no good folds left on the {next}",
        "maximum pressure with this little behind",
        "{board} and these stacks make this the spot",
    ],
    "call": [
        "the price is right at {odds} to continue",
        "calling: their line looks polarized",
        "{pos}, so I see the {next} cheaply",
        "keeping the weaker hands in on {board}",
        "this sizing gives me the odds to continue",
        "not ready to give up on {board} at this price",
        "calling to keep the pot under control",
        "{n} players in, and the price is too good to pass",
    ],
    "check": [
        "pot control on {board}",
        "checking: this board can get ugly fast",
        "{pos}, letting them lead into me",
        "no need to build the pot on {board}",
        "checking to see the {next} for free",
        "keeping the range wide by checking here",
        "{board} favors the caller, so I slow down",
    ],
    "fold": [
        "the price is wrong for this line",
        "letting this one go: the action says I am behind",
        "folding: too much strength shown on {board}",
        "not paying {odds} to chase here",
        "{n} players and a big bet: this is a fold",
        "discipline: no good outs at this price",
    ],
}


class Chat:
    def __init__(self, rng: random.Random | None = None, memory: int = 6):
        self.rng = rng or random.Random()
        self.recent: deque[str] = deque(maxlen=memory)

    def message(self, ctx: Context) -> str:
        kind = ctx.action if ctx.action in LINES else "check"
        if ctx.street == 0 and kind in ("bet", "raise"):
            kind = "raise"
        pool = [t for t in LINES[kind] if not ("{board}" in t and ctx.street == 0)]
        fresh = [t for t in pool if t not in self.recent] or pool
        template = self.rng.choice(fresh)
        self.recent.append(template)
        tags = board_features(ctx.board)
        odds = ctx.to_call / (ctx.pot + ctx.to_call) if ctx.to_call > 0 else 0.0
        text = template.format(
            board=TEXTURE.get(tags[0], "this board") if tags else "this board",
            next=STREET_NAMES[min(ctx.street + 1, 3)] if ctx.street < 3 else "showdown",
            pos="in position" if ctx.in_position else "out of position",
            n=ctx.players, odds=f"{odds:.0%}")
        return (text[0].upper() + text[1:])[:500]


def reasoning(ctx: Context) -> str:
    """One YAML flow line (at most 150 characters) of public facts only."""
    parts = []
    if ctx.to_call > 0:
        parts.append(f'ke: "pot odds {ctx.to_call / (ctx.pot + ctx.to_call):.0%}"')
    tags = board_features(ctx.board)[:3]
    if tags:
        parts.append("bf: [" + ", ".join(tags) + "]")
    plan = {"bet": "lead", "raise": "raise", "all-in": "commit", "call": "see next",
            "check": "pot ctrl", "fold": "give up"}.get(ctx.action, "pot ctrl")
    parts.append(f'pp: "{"IP" if ctx.in_position else "OOP"} {plan}"')
    if ctx.action in ("bet", "raise", "all-in") and ctx.amount is not None and ctx.pot > 0:
        parts.append(f'sr: "to {ctx.amount} into pot {ctx.pot}"')
    line = "{" + ", ".join(parts) + "}"
    while len(line) > 150 and len(parts) > 1:
        parts.pop(0)
        line = "{" + ", ".join(parts) + "}"
    return line[:150]
