"""One Chipzen match without the network.

``MatchPlayer.handle(msg)`` consumes one match-socket frame (a decoded JSON
dict) and returns ``(frames to send now, a turn to decide or None)``;
``MatchPlayer.decide(turn)`` asks the table agent for an action (the slow
part: the client runs it in a worker thread) and returns the ``turn_action``
frame.  Protocol: chipzen-sdk ``docs/protocol/POKER-GAME-STATE-PROTOCOL.md``
(Layer 2) inside ``TRANSPORT-PROTOCOL.md`` (Layer 1).

The replica.  Every ``turn_request`` carries the whole hand so far
(``action_history``, board, our cards and the stacks after it), so the
replica is rebuilt from that frame alone at each turn: the stacks at the
start of the hand are the current stacks plus everything each seat put in.
That needs no memory of earlier frames, so a reconnect or a restart in the
middle of a hand loses nothing.  ``round_start`` stacks, when we saw them,
are only a cross-check.  Seats with chips are mapped, starting at the dealer
and in increasing seat number (the protocol's clockwise), onto the dense
seats of ``TableState``; heads-up the dealer posts the small blind, as in
the engine.  The blinds come from each hand's posts, never from
``game_config`` alone: they rise during a match.

Checks.  After the rebuild, the replica must have us to act, with the
server's pot, our stack, the amount to call and the raise range.  Any
disagreement (or an action the engine finds illegal, or antes, which the
engine does not model) and the decision comes from a simple equity rule
straight from ``valid_actions`` instead of the agent.  So does the rest of a
hand in which the server applied something other than what the agent chose
(a timeout or a clamped raise): the agent's own copy of the hand would no
longer match.

Action mapping.  ``raise`` amounts are street raise-to totals, clamped to
``[min(min_raise, max_raise), max_raise]`` (an all-in is a raise to
``max_raise``); a call facing no bet is sent as ``check``; a fold that is not
offered becomes ``check``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..cards import card_from_str
from ..game import Action, ActionType
from ..multiway.arena import TableAgent, masked_view
from ..multiway.equity import equity
from ..multiway.table import TableConfig, TableState

PHASES = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
POSTS = ("post_small_blind", "post_big_blind", "post_ante")


@dataclass
class Turn:
    request_id: str
    seat: int
    valid_actions: list[str]
    state: dict
    timeout_ms: int | None = None


@dataclass
class Stats:
    hands: int = 0
    agent_decisions: int = 0
    fallback_decisions: int = 0
    rejected: int = 0
    timeouts: int = 0  # turns the server played for us
    reasons: dict = field(default_factory=dict)  # why the fallback answered


class MatchPlayer:
    def __init__(self, agent: TableAgent, match_id: str, *, seed: int = 0, log=None):
        self.agent = agent
        self.match_id = match_id
        self.rng = random.Random(seed)
        self.log = log or (lambda m: None)
        self.stats = Stats()
        self.notes: list[dict] = []
        self.my_seat: int | None = None
        self.names: dict[int, str] = {}
        self.config = TableConfig(5, 10)
        self.ante = 0
        self.turn_timeout_ms: int | None = None
        self.hand: int | None = None  # hand_number the agent was told about
        self.round_start: dict | None = None  # state of the latest round_start
        self.agent_off = False  # the fallback plays the rest of this hand
        self.sent: list[tuple[str, int]] = []  # our wire actions since the agent joined the hand
        self.skip = 0  # our actions in the history before the agent joined the hand
        self.state: TableState | None = None  # replica at the last turn
        self.dense: list[int] = []
        self.end: dict | None = None

    # ------------------------------------------------------------ incoming
    def handle(self, msg: dict) -> tuple[list[dict], Turn | None]:
        t = msg.get("type")
        if t == "ping":
            return [{"type": "pong", "match_id": self.match_id}], None
        handler = getattr(self, f"_on_{t}", None)
        if handler is None:
            return [], None  # forward compatibility: ignore unknown frames
        out = handler(msg)
        return out if out is not None else ([], None)

    def _on_match_start(self, msg):
        self.my_seat = msg.get("your_seat")
        for s in msg.get("seats", []):
            self.names[s.get("seat")] = s.get("display_name")
            if s.get("is_self") and self.my_seat is None:
                self.my_seat = s.get("seat")
        g = msg.get("game_config") or {}
        self.config = TableConfig(int(g.get("small_blind", 5)), int(g.get("big_blind", 10)))
        self.ante = int(g.get("ante") or 0)
        self.turn_timeout_ms = msg.get("turn_timeout_ms")

    def _on_round_start(self, msg):
        self.round_start = msg.get("state") or {}
        self.stats.hands += 1

    def _on_turn_request(self, msg):
        st = msg.get("state") or {}
        if msg.get("seat") is not None and self.my_seat is None:
            self.my_seat = msg["seat"]
        return [], Turn(msg.get("request_id"), msg.get("seat", self.my_seat),
                        list(msg.get("valid_actions") or []), st,
                        msg.get("timeout_ms") or msg.get("turn_duration_ms") or self.turn_timeout_ms)

    def _on_action_rejected(self, msg):
        """Retry the same request with an action that is surely legal."""
        self.stats.rejected += 1
        self.agent_off = True
        self.notes.append({"type": "action_rejected", "reason": msg.get("reason"), "hand": self.hand})
        valid = msg.get("valid_actions") or ["check", "fold"]
        act = "check" if "check" in valid else ("call" if "call" in valid else "fold")
        if self.sent:
            self.sent.pop()  # the rejected action was not applied
        return [self._frame(msg.get("request_id"), act, None)], None

    def _on_action_timeout(self, msg):
        self.stats.timeouts += 1
        self.agent_off = True
        self.notes.append({"type": "action_timeout", "hand": self.hand})

    def _on_match_end(self, msg):
        self.end = msg

    # ------------------------------------------------------------ the replica
    def rebuild(self, turn: Turn) -> str | None:
        """Rebuild ``self.state`` from the turn's state; returns why it failed, or None."""
        st = turn.state
        self.state = None
        if self.ante:
            return "antes"
        hist = st.get("action_history") or []
        me = turn.seat
        n = len(st.get("opponent_stacks") or []) + 1
        if me is None or not 0 <= me < n:
            return f"seat {me}"
        current = list(st["opponent_stacks"])
        current.insert(me, st.get("your_stack", 0))
        put_in, street_bet, phase = [0] * n, [0] * n, "preflop"
        for e in hist:
            s, kind, amt = e.get("seat"), e.get("action"), int(e.get("amount") or 0)
            if not isinstance(s, int) or not 0 <= s < n:
                return f"history seat {s}"
            if e.get("phase") != phase:
                phase, street_bet = e.get("phase"), [0] * n
            add = amt - street_bet[s] if kind == "raise" else (amt if kind in POSTS or kind == "call" else 0)
            put_in[s] += add
            street_bet[s] += add
        start = [c + p for c, p in zip(current, put_in)]
        rs = self.round_start
        if rs and rs.get("hand_number") == st.get("hand_number") and rs.get("stacks"):
            if list(rs["stacks"]) != start:
                return f"start stacks {start}, round_start {rs['stacks']}"
        seats = [s for s in range(n) if start[s] > 0]
        self.config = self._blinds(hist, start)
        dealer = self._dealer(st, hist, seats)
        if dealer not in seats:
            return f"dealer {dealer}"
        i = seats.index(dealer)
        order = seats[i:] + seats[:i]  # dense 0 is the engine's button (heads-up: the small blind)
        try:
            state = TableState.new_hand(self.config, [start[s] for s in order], 0,
                                        [(-1, -1)] * len(order), (-1,) * 5)
        except ValueError as e:
            return f"bad hand start: {e}"
        for e in hist:
            kind = e.get("action")
            if kind in POSTS:
                continue
            if PHASES.get(e.get("phase"), -1) != state.street or state.finished:
                return f"{kind} on {e.get('phase')}, replica on street {state.street}"
            d = order.index(e["seat"]) if e["seat"] in order else -1
            if d != state.to_act:
                return f"seat {e['seat']} acted, replica expected {order[state.to_act]}"
            if kind == "fold":
                a = Action.fold() if state.can_fold() else Action.call()
            elif kind in ("check", "call"):
                a = Action.call()
            elif kind == "raise":
                a = Action.raise_to(int(e.get("amount") or 0))
            else:
                return f"unknown action {kind}"
            if not state.legal(a):
                return f"illegal replica action {a} from {e}"
            state.apply(a)
        self.state, self.dense = state, order
        if state.finished or order[state.to_act] != me:
            return "our turn, but the replica has someone else to act"
        if PHASES.get(st.get("phase")) != state.street:
            return f"phase {st.get('phase')}, replica on street {state.street}"
        d = state.to_act
        for name, mine in (("pot", state.pot), ("your_stack", state.remaining(d))):
            if isinstance(st.get(name), int) and st[name] != mine:
                return f"{name} {st[name]}, replica {mine}"
        if isinstance(st.get("to_call"), int):  # the server does not cap to_call at our stack (seen live)
            theirs = min(st["to_call"], state.remaining(d))
            if theirs != state.to_call(d):
                return f"to_call {st['to_call']}, replica {state.to_call(d)}"
        b = state.raise_bounds()
        if "raise" in turn.valid_actions and b is not None:
            lo = min(st.get("min_raise", b[0]), st.get("max_raise", b[1]))
            if (lo, st.get("max_raise", b[1])) != b:
                return f"raise range {lo}-{st.get('max_raise')}, replica {b}"
        return None

    def _blinds(self, hist: list[dict], start: list[int]) -> TableConfig:
        """This hand's blinds, from its posts: Chipzen raises the blinds during a match
        (every 20 hands, seen live), so ``game_config`` only has the first level.  A
        post that put the poster all-in says nothing about the level; then the other
        post (blinds are 1:2) or the last level seen decides."""
        sb = next((e for e in hist if e.get("action") == "post_small_blind"), None)
        bb = next((e for e in hist if e.get("action") == "post_big_blind"), None)
        sb_ok = sb is not None and int(sb["amount"]) < start[sb["seat"]]
        bb_ok = bb is not None and int(bb["amount"]) < start[bb["seat"]]
        if sb_ok and bb_ok:
            return TableConfig(int(sb["amount"]), int(bb["amount"]))
        if bb_ok:
            return TableConfig(int(bb["amount"]) // 2, int(bb["amount"]))
        if sb_ok:
            return TableConfig(int(sb["amount"]), 2 * int(sb["amount"]))
        return self.config

    def _dealer(self, st: dict, hist: list[dict], seats: list[int]) -> int | None:
        rs = self.round_start
        if rs and rs.get("hand_number") == st.get("hand_number") and rs.get("dealer_seat") is not None:
            return rs["dealer_seat"]
        sb = next((e["seat"] for e in hist if e.get("action") == "post_small_blind"), None)
        if sb is None or sb not in seats:
            return None
        if len(seats) == 2:
            return sb  # heads-up the dealer posts the small blind
        return seats[(seats.index(sb) - 1) % len(seats)]

    # ------------------------------------------------------------ deciding
    def decide(self, turn: Turn) -> dict:
        st = turn.state
        hand = st.get("hand_number")
        self.new_turn(hand)
        why = self.rebuild(turn)
        hole = self._cards(st.get("your_hole_cards"))
        board = self._cards(st.get("board")) or []
        if why is None and (hole is None or len(hole) != 2):
            why = "hole cards"
        started = getattr(self.agent, "_cz_hand", None) == (self.match_id, hand)
        if why is None and not self.agent_off and started and not self._agent_saw_our_actions(st):
            self.agent_off = True
            why = "mismatch: the server applied another action of ours"
        action = None
        if why is None and not self.agent_off:
            s = self.state
            d = s.to_act
            v = masked_view(s, d)
            v.hole = [tuple(hole) if i == d else (-1, -1) for i in range(s.n)]
            seen = len(s.visible_board())
            v.board = tuple(board[i] if i < seen and i < len(board) else -1 for i in range(5))
            try:
                if not started:  # a fresh agent syncs from the whole history, ours included
                    self.agent.seat_names = [self.names.get(x) for x in self.dense]
                    self.agent.new_hand(d, s.n, 0)
                    self.agent._cz_hand = (self.match_id, hand)
                    self.skip, self.sent = len(self._ours(st)), []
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
                key = why.split(":")[0].split(" ")[0]
                self.stats.reasons[key] = self.stats.reasons.get(key, 0) + 1
                self.notes.append({"type": "fallback", "hand": hand, "reason": why})
            self.stats.fallback_decisions += 1
            wire = self.fallback(turn)
        else:
            wire = self._to_wire(turn, action)
        self.notes.append({"type": "decision", "hand": hand, "source": "agent" if action else "fallback",
                           "action": wire[0], "amount": wire[1]})
        return self._frame(turn.request_id, *wire)

    def on_sent(self, frame: dict) -> None:
        """The client sent this ``turn_action`` (only the frame actually sent counts)."""
        if frame.get("type") == "turn_action":
            self.sent.append((frame["action"], int(frame["params"].get("amount", 0))))

    def new_turn(self, hand) -> None:
        if hand != self.hand:
            self.hand, self.agent_off, self.sent, self.skip = hand, False, [], 0

    def _ours(self, st: dict) -> list[dict]:
        return [e for e in st.get("action_history") or [] if e.get("seat") == self.my_seat
                and e.get("action") not in POSTS]

    def _agent_saw_our_actions(self, st: dict) -> bool:
        """Did the server apply exactly what we sent since the agent joined the hand
        (no timeouts, no clamping)?"""
        ours = self._ours(st)[self.skip:]
        if len(ours) != len(self.sent) or any(e.get("is_timeout") for e in ours):
            return False
        for e, (act, amt) in zip(ours, self.sent):
            if act == "raise":
                if e.get("action") != "raise" or int(e.get("amount") or 0) != amt:
                    return False
            elif act in ("check", "call"):
                if e.get("action") not in ("check", "call"):
                    return False
            elif e.get("action") != act:
                return False
        return True

    def _to_wire(self, turn: Turn, a: Action) -> tuple[str, int | None]:
        valid, st = turn.valid_actions, turn.state
        to_call = int(st.get("to_call") or 0)
        if a.kind == ActionType.FOLD and to_call > 0 and "fold" in valid:
            return "fold", None
        if a.kind == ActionType.RAISE and "raise" in valid:
            hi = int(st.get("max_raise", a.amount))
            lo = min(int(st.get("min_raise", a.amount)), hi)
            return "raise", int(min(max(a.amount, lo), hi))
        if to_call == 0 and "check" in valid:
            return "check", None
        if "call" in valid:
            return "call", None
        return ("check", None) if "check" in valid else ("fold", None)

    def fallback(self, turn: Turn) -> tuple[str, int | None]:
        """Equity against random hands, versus the price (also the client's backstop answer)."""
        valid, st = turn.valid_actions, turn.state
        to_call = min(int(st.get("to_call") or 0), int(st.get("your_stack") or 0))  # uncapped on the wire
        pot = max(int(st.get("pot") or 0), 1)
        opps = max(1, sum(1 for x in st.get("opponent_stacks") or [] if x > 0))
        hole = self._cards(st.get("your_hole_cards"))
        board = self._cards(st.get("board")) or []
        eq = 0.5
        if hole is not None and len(hole) == 2:
            eq = equity(tuple(hole), tuple(board), [None] * opps, 300, self.rng)
        if eq > 0.8 - 0.1 * (opps - 1) and "raise" in valid:
            hi = int(st.get("max_raise") or 0)
            lo = min(int(st.get("min_raise") or 0), hi)
            want = (pot + to_call) * 2 // 3 + to_call
            return "raise", int(min(max(lo, want), hi))
        if to_call == 0:
            return ("check", None) if "check" in valid else (valid[0] if valid else "check", None)
        if eq > to_call / (pot + to_call) + 0.05 and "call" in valid:
            return "call", None
        return ("fold", None) if "fold" in valid else ("check", None)

    def fallback_frame(self, turn: Turn, why: str) -> dict:
        """The backstop's answer when the agent ran out of time."""
        self.agent_off = True
        self.stats.fallback_decisions += 1
        self.stats.reasons[why] = self.stats.reasons.get(why, 0) + 1
        return self._frame(turn.request_id, *self.fallback(turn))

    def _frame(self, request_id, action: str, amount: int | None) -> dict:
        return {"type": "turn_action", "match_id": self.match_id, "request_id": request_id,
                "action": action, "params": {"amount": int(amount)} if action == "raise" else {}}

    @staticmethod
    def _cards(cards) -> list[int] | None:
        if not cards:
            return None
        try:
            return [card_from_str(c) for c in cards]
        except ValueError:
            return None
