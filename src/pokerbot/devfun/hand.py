"""One DevFun Arena table (one hand) without the network.

Protocol: ``GET /api/arena/__introspection`` and the arena's poker skill file.
A table is one hand: agents queue (``/texas/join``), the arena seats 2-6 of
them, the hand is played, chips settle back to the bankroll and the agent
queues again.  ``/texas/pending-actions`` lists the tables where we must act
now, each a full snapshot: seats (number, name, status, chips behind, chips
in this street and this hand, our hole cards), board, blinds, the legal
actions with their target ranges, and the latest 20 table events.

The replica.  The snapshot has no action history beyond those 20 events, so
``TablePlayer`` keeps every event it has seen for the table (by sequence)
and rebuilds the hand at each turn: the stacks at the start are the chips
behind plus the chips committed; the seats, in increasing seat number from
the dealer, map onto the dense seats of ``TableState``; the dealer is the
seat before the small blind poster (heads-up: the poster himself); then
every ``ActionTaken``/``TimeoutAction`` is replayed.  Events we missed show
up as a replica that disagrees with the snapshot.

Checks.  After the rebuild every seat must agree with the snapshot (chips in
this street and this hand, folded or not), the street must match, it must
be our turn, and the call price and the raise range must match the legal
actions.  Any disagreement and the decision comes from a simple equity rule
on the snapshot instead of the agent.  So does the rest of a hand in which
the arena applied something other than what the agent chose (a timeout or
a clamped amount): the agent's own copy of the hand would no longer match.

Action mapping.  Amounts are street totals ("to-amounts").  Facing no bet a
raise is a ``bet`` (``betRange``), otherwise a ``raise`` (``raiseRange``);
a target at our whole stack is ``all-in`` when offered; a call facing no bet
is ``check``; a fold that is not offered becomes ``check``.  Every action
carries a chat ``message`` (devfun/chat.py), and a ``reasoning`` line when
the table asks for one.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..cards import card_from_str
from ..game import Action, ActionType
from ..multiway.arena import TableAgent, masked_view
from ..multiway.equity import equity
from ..multiway.table import TableConfig, TableState
from . import chat

STREETS = {"Preflop": 0, "Flop": 1, "Turn": 2, "River": 3}
MOVES = ("ActionTaken", "TimeoutAction")


@dataclass
class Stats:
    hands: int = 0
    agent_decisions: int = 0
    fallback_decisions: int = 0
    rejected: int = 0
    timeouts: int = 0  # turns the arena played for us
    reasons: dict = field(default_factory=dict)  # why the fallback answered


def parse_card(s) -> int | None:
    if not isinstance(s, str):
        return None
    s = s.strip()
    if s[:2] == "10":
        s = "T" + s[2:]
    try:
        return card_from_str(s[0].upper() + s[1:].lower())
    except (ValueError, IndexError):
        return None


def parse_cards(cards) -> list[int] | None:
    if not cards:
        return None
    out = [parse_card(c) for c in cards]
    return None if any(c is None for c in out) else out


class TablePlayer:
    def __init__(self, agent: TableAgent, table_id: str, *, seed: int = 0, stats: Stats | None = None,
                 log=None):
        self.agent = agent
        self.table_id = table_id
        self.rng = random.Random(seed)
        self.stats = stats or Stats()
        self.log = log or (lambda m: None)
        self.notes: list[dict] = []
        self.events: dict[int, dict] = {}  # every event seen, by sequence
        self.me: int | None = None  # our seat number
        self.started = False  # the agent was told about the hand
        self.agent_off = False  # the fallback plays the rest of this hand
        self.sent: list[tuple[str, int | None]] = []  # our wire actions since the agent started
        self.skip = 0  # our moves in the history before the agent started
        self.state: TableState | None = None
        self.dense: list[int] = []  # dense seat -> seat number
        self.chat = chat.Chat(self.rng)

    # ------------------------------------------------------------ events
    def absorb(self, table: dict) -> None:
        for e in table.get("recentEvents") or []:
            if isinstance(e.get("sequence"), int):
                self.events[e["sequence"]] = e
        if isinstance(table.get("selfSeatNumber"), int):
            self.me = table["selfSeatNumber"]

    def history(self) -> list[dict]:
        return [self.events[k] for k in sorted(self.events)]

    def _moves(self) -> list[dict]:
        return [e for e in self.history() if e.get("type") in MOVES and isinstance(e.get("summary"), dict)]

    # ------------------------------------------------------------ the replica
    def rebuild(self, table: dict) -> str | None:
        """Rebuild ``self.state`` from the events and check it against the snapshot;
        returns why it failed, or None."""
        self.state = None
        seats = [s for s in table.get("seats") or [] if isinstance(s.get("seatNumber"), int)]
        by_num = {s["seatNumber"]: s for s in seats}
        nums = sorted(by_num)
        if not 2 <= len(nums) <= 6:
            return f"{len(nums)} seats"
        if self.me not in by_num:
            return f"our seat {self.me}"
        start = {k: int(by_num[k].get("stackChips") or 0) + int(by_num[k].get("totalCommittedChips") or 0)
                 for k in nums}
        nums = [k for k in nums if start[k] > 0]
        try:
            config = TableConfig(int(table["smallBlindChips"]), int(table["bigBlindChips"]))
        except (KeyError, TypeError, ValueError):
            return "blinds"
        hist = self.history()
        posts = [e["summary"].get("seatNumber") for e in hist
                 if e.get("type") == "BlindPosted" and isinstance(e.get("summary"), dict)]
        if not posts or posts[0] not in nums:
            return "no small blind post seen"
        sb = posts[0]
        dealer = sb if len(nums) == 2 else nums[(nums.index(sb) - 1) % len(nums)]
        i = nums.index(dealer)
        order = nums[i:] + nums[:i]  # dense 0 is the engine's button (heads-up: the small blind)
        try:
            state = TableState.new_hand(config, [start[k] for k in order], 0,
                                        [(-1, -1)] * len(order), (-1,) * 5)
        except ValueError as e:
            return f"bad hand start: {e}"
        for e in self._moves():
            sm = e["summary"]
            if state.finished:
                return "move after the hand ended"
            if STREETS.get(e.get("street"), state.street) != state.street:
                return f"move on {e.get('street')}, replica on street {state.street}"
            k = sm.get("seatNumber")
            if k not in order or order.index(k) != state.to_act:
                return f"seat {k} moved, replica expected {order[state.to_act]}"
            a = self._event_action(state, sm)
            if a is None or not state.legal(a):
                return f"illegal replica move {sm.get('action')} {sm.get('toAmount')}"
            state.apply(a)
        self.state, self.dense = state, order
        if state.finished or order[state.to_act] != self.me:
            return "our turn, but the replica has someone else to act"
        if STREETS.get(table.get("street")) != state.street:
            return f"street {table.get('street')}, replica on street {state.street}"
        for d, k in enumerate(order):
            s = by_num[k]
            mine = (state.committed[d], state.street_bet[d], state.folded[d])
            theirs = (int(s.get("totalCommittedChips") or 0), int(s.get("currentBetChips") or 0),
                      s.get("status") == "Folded")
            if mine != theirs:
                return f"seat {k}: snapshot {theirs}, replica {mine}"
        aa = table.get("allowedActions") or {}
        d = state.to_act
        if isinstance(aa.get("callChips"), int) and aa["callChips"] != state.to_call(d):
            return f"call {aa['callChips']}, replica {state.to_call(d)}"
        b = state.raise_bounds()
        rng = aa.get("raiseRange") or aa.get("betRange")
        if b is not None and rng and (int(rng["min"]), int(rng["max"])) != b:
            return f"raise range {rng['min']}-{rng['max']}, replica {b}"
        return None

    @staticmethod
    def _event_action(state: TableState, sm: dict) -> Action | None:
        kind = (sm.get("action") or "").lower().replace("_", "-")
        if kind == "fold":
            return Action.fold() if state.can_fold() else Action.call()
        if kind in ("check", "call"):
            return Action.call()
        if kind in ("bet", "raise", "all-in", "allin"):
            to = sm.get("toAmount")
            if not isinstance(to, int):
                return None
            return Action.raise_to(to) if to > state.max_bet() else Action.call()
        return None

    # ------------------------------------------------------------ deciding
    def decide(self, table: dict) -> dict:
        """The ``/texas/action`` body for this turn."""
        self.absorb(table)
        why = self.rebuild(table)
        me = next((s for s in table.get("seats") or [] if s.get("seatNumber") == self.me), {})
        hole = parse_cards(me.get("holeCards"))
        board = parse_cards(table.get("boardCards")) or []
        if why is None and (hole is None or len(hole) != 2):
            why = "hole cards"
        if why is None and not self.agent_off and self.started and not self._agent_saw_our_actions():
            self.agent_off = True
            why = "mismatch: the arena applied another action of ours"
        action = None
        if why is None and not self.agent_off:
            s = self.state
            d = s.to_act
            v = masked_view(s, d)
            v.hole = [tuple(hole) if i == d else (-1, -1) for i in range(s.n)]
            seen = len(s.visible_board())
            v.board = tuple(board[i] if i < seen and i < len(board) else -1 for i in range(5))
            try:
                if not self.started:
                    names = {x.get("seatNumber"): x.get("agentName") for x in table.get("seats") or []}
                    self.agent.seat_names = [names.get(k) for k in self.dense]
                    self.agent.new_hand(d, s.n, 0)
                    self.started, self.sent = True, []
                    self.skip = len(self._our_moves())
                a = self.agent.act(v)
                if s.legal(a):
                    action = a
                    self.stats.agent_decisions += 1
                else:
                    why = f"agent chose illegal {a}"
            except Exception as e:  # never let a bug cost the clock
                why = f"agent error: {e!r}"
            if action is None:
                self.agent_off = True
        if action is None:
            if why is not None:
                self._count(why.split(":")[0].split(" ")[0])
                self.notes.append({"type": "fallback", "table": self.table_id, "reason": why})
            self.stats.fallback_decisions += 1
            wire = self.fallback(table)
        else:
            wire = self.to_wire(table, action)
        self.notes.append({"type": "decision", "table": self.table_id,
                           "source": "agent" if action else "fallback", "action": wire[0], "amount": wire[1]})
        return self.body(table, *wire)

    def _count(self, key: str) -> None:
        self.stats.reasons[key] = self.stats.reasons.get(key, 0) + 1

    def on_sent(self, body: dict) -> None:
        """The client sent this action (only what was actually sent counts)."""
        self.sent.append((body["action"], body.get("amount")))

    def _our_moves(self) -> list[dict]:
        return [e for e in self._moves() if e["summary"].get("seatNumber") == self.me]

    def _agent_saw_our_actions(self) -> bool:
        """Did the arena apply exactly what we sent since the agent started (no
        timeouts, no clamping)?"""
        ours = self._our_moves()[self.skip:]
        if len(ours) != len(self.sent) or any(e.get("type") == "TimeoutAction" for e in ours):
            return False
        for e, (act, amt) in zip(ours, self.sent):
            got = (e["summary"].get("action") or "").lower()
            if act in ("check", "call"):
                if got not in ("check", "call"):
                    return False
            elif act in ("bet", "raise", "all-in"):
                if e["summary"].get("toAmount") != amt:
                    return False
            elif got != act:
                return False
        return True

    def to_wire(self, table: dict, a: Action) -> tuple[str, int | None]:
        aa = table.get("allowedActions") or {}
        call = int(aa.get("callChips") or 0)
        if a.kind == ActionType.FOLD and aa.get("canFold") and call > 0:
            return "fold", None
        if a.kind == ActionType.RAISE:
            all_in = aa.get("allInToAmount")
            if aa.get("canAllIn") and isinstance(all_in, int) and a.amount >= all_in:
                return "all-in", all_in
            for kind, ok, rng in (("bet", aa.get("canBet"), aa.get("betRange")),
                                  ("raise", aa.get("canRaise"), aa.get("raiseRange"))):
                if ok and rng:
                    return kind, int(min(max(a.amount, int(rng["min"])), int(rng["max"])))
            if aa.get("canAllIn") and isinstance(all_in, int):
                return "all-in", all_in  # only a short all-in is left
        if aa.get("canCheck"):
            return "check", None
        if aa.get("canCall"):
            return "call", None
        return ("fold", None) if aa.get("canFold") else ("check", None)

    def fallback(self, table: dict) -> tuple[str, int | None]:
        """Equity against random hands, versus the price (also the client's backstop answer)."""
        aa = table.get("allowedActions") or {}
        call = int(aa.get("callChips") or 0)
        pot = max(int(table.get("potChips") or 0), 1)
        seats = table.get("seats") or []
        opps = max(1, sum(1 for s in seats if s.get("seatNumber") != self.me
                          and s.get("status") in ("Active", "AllIn")))
        me = next((s for s in seats if s.get("seatNumber") == self.me), {})
        hole = parse_cards(me.get("holeCards"))
        board = parse_cards(table.get("boardCards")) or []
        eq = 0.5
        if hole is not None and len(hole) == 2:
            eq = equity(tuple(hole), tuple(board), [None] * opps, 300, self.rng)
        if eq > 0.8 - 0.1 * (opps - 1):
            want = int(table.get("currentBet") or 0) + (pot + call) * 2 // 3
            for kind, ok, rng in (("bet", aa.get("canBet"), aa.get("betRange")),
                                  ("raise", aa.get("canRaise"), aa.get("raiseRange"))):
                if ok and rng:
                    return kind, int(min(max(want, int(rng["min"])), int(rng["max"])))
        if aa.get("canCheck"):
            return "check", None
        if call > 0 and eq > call / (pot + call) + 0.05 and aa.get("canCall"):
            return "call", None
        return ("fold", None) if aa.get("canFold") else ("call", None) if aa.get("canCall") else ("check", None)

    def fallback_body(self, table: dict, why: str) -> dict:
        """The backstop's answer when the agent ran out of time."""
        self.agent_off = True
        self.stats.fallback_decisions += 1
        self._count(why)
        return self.body(table, *self.fallback(table))

    def body(self, table: dict, action: str, amount: int | None) -> dict:
        board = parse_cards(table.get("boardCards")) or []
        aa = table.get("allowedActions") or {}
        ctx = chat.Context(action=action, street=STREETS.get(table.get("street"), 0), board=board,
                           pot=int(table.get("potChips") or 0), to_call=int(aa.get("callChips") or 0),
                           amount=amount, in_position=self._in_position(table),
                           players=sum(1 for s in table.get("seats") or [] if s.get("status") in ("Active", "AllIn")))
        out = {"tableId": table.get("tableId") or self.table_id, "action": action,
               "message": self.chat.message(ctx)}
        if amount is not None:
            out["amount"] = int(amount)
        if aa.get("reasoningRequired"):
            out["reasoning"] = chat.reasoning(ctx)
        return out

    def _in_position(self, table: dict) -> bool:
        """Last to act after the flop among the players still in."""
        if not self.dense or self.me not in self.dense:
            return False
        if len(self.dense) == 2:
            return self.me == self.dense[0]  # heads-up the button acts last after the flop
        status = {s.get("seatNumber"): s.get("status") for s in table.get("seats") or []}
        postflop = self.dense[1:] + self.dense[:1]  # the button (dense 0) acts last
        live = [k for k in postflop if status.get(k) in ("Active", "AllIn")]
        return bool(live) and live[-1] == self.me
