"""What one hand says about each player: stat opportunities and successes.

Input is a hand record (``openpoker/records.py``, or ``record_from_state``
for hands played locally):

    players: [{"seat", "name", "stack", "position"}]
    actions: [{"street", "seat", "action", "added", "to", "pot_before",
               "to_call", "frac", "raise_index"}]   (in order)
    board, shown {seat: [cards]}, net {seat: chips}, replica_ok

Output, per player name: ``counts[(stat, street)] = [opportunities,
successes]``, an action line like ``P:R2.5,C|F:B0.66|T:X|R:F``, the bet and
raise sizes as pot fractions, and showdown entries (cards, line).

Stat definitions (street 0 preflop ... 3 river; ``-1`` for whole-hand stats):

    vpip, pfr            every hand dealt; money in voluntarily / any preflop raise
    open_limp, open_raise   first in (nobody entered before); limp / raise
    three_bet            facing exactly one raise preflop; re-raise
    fold_to_three_bet    opened, then faced a re-raise; fold
    fold_to_steal        in a blind facing an unopposed CO/BTN/SB open; fold
    pf_<spot>_call, pf_<spot>_raise   every preflop decision with chips to call, by
                         spot: unopened (no one in), limped, raised (one raise),
                         reraised (two or more); call / raise
    cbet                 last aggressor of the previous street, first chance to bet; bet
    fold_to_cbet         facing that bet; fold
    aggression           any post-flop decision; bet or raise
    wtsd                 saw the flop; reached showdown
    wsd                  reached showdown; won chips
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

STEAL_POSITIONS = {"CO", "BTN", "SB"}
BLINDS = {"SB", "BB"}
SIZE_BUCKETS = (0.4, 0.6, 0.85, 1.15, 1.7)  # pot-fraction bucket edges; last bucket is > 1.7
STREET_LETTER = "PFTR"
PF_SPOTS = ("unopened", "limped", "raised", "reraised")  # preflop spots for pf_<spot>_call/raise


def size_bucket(frac: float | None, all_in: bool = False) -> str:
    if all_in:
        return "allin"
    if frac is None:
        return "unknown"
    for edge in SIZE_BUCKETS:
        if frac < edge:
            return f"<{edge}"
    return f">{SIZE_BUCKETS[-1]}"


@dataclass
class PlayerHand:
    name: str
    seat: int
    position: str | None
    counts: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    line: list = field(default_factory=lambda: [[] for _ in range(4)])
    sizes: list = field(default_factory=list)  # (street, bucket)
    net: int | None = None
    shown: list | None = None
    showdown: bool = False

    def count(self, stat: str, street: int, success: bool) -> None:
        c = self.counts[(stat, street)]
        c[0] += 1
        c[1] += int(bool(success))

    def line_str(self) -> str:
        return "|".join(f"{STREET_LETTER[s]}:{','.join(a)}" for s, a in enumerate(self.line) if a)


def _letter(a: dict) -> str:
    kind = a.get("action")
    if kind == "fold":
        return "F"
    if kind == "check":
        return "X"
    if kind == "call":
        return "C"
    if "frac" not in a:  # an all-in that only called
        return "C" if (a.get("to_call") or 0) > 0 else "X"
    letter = "B" if a.get("raise_index", 0) == 0 else "R"
    return f"{letter}{a['frac']:.2g}" + ("A" if kind == "all_in" else "")


def hand_features(record: dict) -> dict[str, PlayerHand]:
    """Per-player features of one hand (skips hands whose replica broke)."""
    if not record.get("replica_ok", True):
        return {}
    players = {p["seat"]: PlayerHand(p["name"], p["seat"], p.get("position")) for p in record["players"]
               if p.get("name")}
    pos = {p["seat"]: p.get("position") for p in record["players"]}
    acts = [a for a in record["actions"] if a.get("street") is not None and a.get("seat") in players]
    folded: set[int] = set()

    for ph in players.values():
        ph.net = record.get("net", {}).get(ph.seat)
        ph.shown = record.get("shown", {}).get(ph.seat)

    # ---- preflop
    pre = [a for a in acts if a["street"] == 0]
    entered = False  # someone called or raised voluntarily before this action
    opener, open_first_in = None, False
    vpip, pfr = set(), set()
    seen_first: set[int] = set()
    for a in pre:
        p = players[a["seat"]]
        kind, ri = a["action"], a.get("raise_index", 0)
        raised = "frac" in a
        called = kind == "call" or (kind == "all_in" and not raised)
        if raised or (called and (a.get("to_call") or 0) > 0):
            vpip.add(p.seat)
        if raised:
            pfr.add(p.seat)
        if (a.get("to_call") or 0) > 0:
            spot = PF_SPOTS[min(ri, 2) + 1] if ri else ("limped" if entered else "unopened")
            p.count(f"pf_{spot}_call", 0, called)
            p.count(f"pf_{spot}_raise", 0, raised)
        if a["seat"] not in seen_first:
            seen_first.add(a["seat"])
            if not entered and pos.get(a["seat"]) != "BB":
                p.count("open_limp", 0, called)
                p.count("open_raise", 0, raised)
        if ri == 1:
            p.count("three_bet", 0, raised)
            if (opener is not None and open_first_in and pos.get(opener) in STEAL_POSITIONS
                    and pos.get(a["seat"]) in BLINDS
                    and a["seat"] != opener and not _callers_after_open(pre, a)):
                p.count("fold_to_steal", 0, kind == "fold")
        if ri == 2 and a["seat"] == opener:
            p.count("fold_to_three_bet", 0, kind == "fold")
        if raised and ri == 0:
            opener, open_first_in = a["seat"], not entered
        if raised or called and (a.get("to_call") or 0) > 0:
            entered = True
        if kind == "fold":
            folded.add(a["seat"])
        p.line[0].append(_letter(a))
    for ph in players.values():
        ph.count("vpip", 0, ph.seat in vpip)
        ph.count("pfr", 0, ph.seat in pfr)

    # ---- post-flop
    aggressor = _last_aggressor(pre)
    saw_flop = {s for s in players if s not in folded} if any(a["street"] >= 1 for a in acts) or \
        len(record.get("board", [])) >= 3 else set()
    for street in (1, 2, 3):
        st = [a for a in acts if a["street"] == street]
        cbet_open = aggressor is not None and aggressor not in folded
        cbettor = None
        for a in st:
            p = players[a["seat"]]
            kind, ri = a["action"], a.get("raise_index", 0)
            raised = "frac" in a
            p.count("aggression", street, raised)
            if raised:
                p.sizes.append((street, size_bucket(a.get("frac"), kind == "all_in")))
            if a["seat"] == aggressor and ri == 0 and cbet_open:
                p.count("cbet", street, raised)
                if raised:
                    cbettor = a["seat"]
                cbet_open = False
            elif cbettor is not None and ri == 1 and a["seat"] != cbettor:
                p.count("fold_to_cbet", street, kind == "fold")
            if ri == 0 and raised and a["seat"] != aggressor:
                cbet_open = False  # someone bet first (a donk bet): no c-bet chance
            if kind == "fold":
                folded.add(a["seat"])
            p.line[street].append(_letter(a))
        aggressor = _last_aggressor(st) if any("frac" in a for a in st) else None

    # ---- showdown
    remaining = {s for s in players if s not in folded}
    went = len(remaining) >= 2
    for s in saw_flop:
        players[s].count("wtsd", -1, went and s in remaining)
    if went:
        for s in remaining:
            players[s].showdown = True
            players[s].count("wsd", -1, (players[s].net or 0) > 0)
    for a in pre:  # preflop raise sizes too
        if "frac" in a:
            players[a["seat"]].sizes.append((0, size_bucket(a.get("frac"), a["action"] == "all_in")))
    return {p.name: p for p in players.values()}


def _last_aggressor(actions: list[dict]) -> int | None:
    seat = None
    for a in actions:
        if "frac" in a:
            seat = a["seat"]
    return seat


def _callers_after_open(pre: list[dict], at: dict) -> bool:
    """Whether someone called the open before the action ``at``."""
    opened = False
    for a in pre:
        if a is at:
            return False
        if "frac" in a and a.get("raise_index", 0) == 0:
            opened = True
        elif opened and a["action"] == "call":
            return True
    return False


def record_from_state(state, names: list[str], hand_id: str) -> dict:
    """A finished local ``TableState`` hand as a hand record (dense seats as
    seat numbers; the engine's button is seat 0), for feeding the store
    from arena play."""
    from ..game import ActionType
    from ..openpoker.records import POSITIONS
    from ..multiway.table import TableState

    n = state.n
    pos = POSITIONS.get(n, [None] * n)
    replay = TableState.new_hand(state.config, state.stacks, state.button, state.hole, state.board)
    order = (lambda d: (d - state.button) % n)  # position index relative to the button
    players = [{"seat": d, "name": names[d], "stack": state.stacks[d], "position": pos[order(d)]}
               for d in range(n)]
    actions = []
    for street, hist in enumerate(state.history):
        raises = 0
        for seat, a in hist:
            pot, to_call, top = replay.pot, replay.to_call(seat), replay.max_bet()
            rem = replay.remaining(seat)
            replay.apply(a)
            added = rem - replay.remaining(seat)
            all_in = replay.remaining(seat) == 0 and added > 0
            if a.kind == ActionType.FOLD:
                kind = "fold"
            elif a.kind == ActionType.CALL:
                kind = "all_in" if all_in else ("call" if to_call > 0 else "check")
            else:
                kind = "all_in" if all_in else "raise"
            rec = {"street": street, "seat": seat, "name": names[seat], "action": kind, "added": added,
                   "pot_before": pot, "to_call": to_call, "raise_index": raises}
            if a.kind == ActionType.RAISE:
                rec["to"] = a.amount
                rec["frac"] = round((a.amount - top) / max(pot + to_call, 1), 4)
                raises += 1
            actions.append(rec)
    pay = state.payoffs()
    went = len(state.in_hand()) >= 2
    from ..cards import card_to_str
    return {"hand_id": hand_id, "players": players, "actions": actions,
            "board": [card_to_str(c) for c in state.board[: len(state.visible_board())]],
            "shown": {d: [card_to_str(c) for c in state.hole[d]] for d in state.in_hand()} if went else {},
            "net": {d: pay[d] for d in range(n)}, "replica_ok": True}
