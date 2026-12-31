"""Open Poker protocol handling without the network.

``Session.handle(msg)`` consumes one server message (a decoded JSON dict)
and keeps a replica of the current hand as a ``TableState``; when it is our
turn it returns a ``TurnRequest``.  ``Session.decide(request)`` asks the
table agent for an action (this is the slow part; the client runs it in a
worker thread) and returns the ``action`` message to send.

The replica.  Open Poker seats are stable indices 0-5 with gaps; the
players dealt into a hand are mapped, in seat order starting after the
dealer, onto the dense seats of ``TableState`` (blinds and first to act
follow from the dealer; heads-up the dealer posts the small blind).  Each
``player_action`` is converted to an engine action from the chips the
player put in, taken from ``contribution_delta`` when present and
otherwise from the drop in the player's stack (``stack`` is the stack after
the action), so it does not depend on how ``amount`` is reported.

Checks.  After every action the replica's stack for that player must equal
the reported stack, and at each ``your_turn`` the replica's pot and stacks
must equal the server's.  The docs leave some rules unstated (seat
direction, heads-up blinds, who is dealt in); any disagreement marks the
hand "broken", and for the rest of it the session plays a simple equity
rule straight from ``valid_actions`` instead of the agent.

Action mapping.  A raise is a street raise-to total in chips, as the
server expects; it is clamped to the raise entry's [min, max], and a raise
to the maximum is sent as ``all_in`` when that is offered.  A call facing
no bet is sent as ``check``; a fold that is not offered becomes ``check``.
"""
from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field

from ..cards import card_from_str
from ..game import Action, ActionType
from ..multiway.arena import TableAgent, masked_view
from ..multiway.equity import equity
from ..multiway.table import TableConfig, TableState

STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
MIN_BUY_IN = 1000


@dataclass
class TurnRequest:
    hand_id: str
    turn_token: str
    valid_actions: list[dict]
    pot: int
    players: list[dict] = field(default_factory=list)


@dataclass
class Stats:
    hands: int = 0
    broken_hands: int = 0
    agent_decisions: int = 0
    fallback_decisions: int = 0
    rejected: int = 0
    reasons: dict = field(default_factory=dict)


class Session:
    def __init__(self, agent: TableAgent, *, buy_in: int = 2000, auto_rebuy: bool = True,
                 seed: int = 0, log=None, rules: dict | None = None, leave_at: int = 0):
        self.agent = agent
        self.leave_at = leave_at  # after a hand with at least this stack, sit down afresh (0: never)
        self._requeue = False  # queue again once the server says we have left our seat
        # Table rules the docs leave open; replaced by whichever the server's messages fit.
        self.rules = dict(DEFAULT_RULES, **(rules or {}))
        self.notes: list[dict] = []  # replica breaks, rule changes, decisions: for the message log
        self.buy_in, self.auto_rebuy = buy_in, auto_rebuy
        self.rng = random.Random(seed)
        self.log = log or (lambda m: None)
        self.stats = Stats()
        self.roster: dict[int, dict] = {}  # seat -> {"name", "stack"}
        self.my_seat: int | None = None
        self.table_id: str | None = None
        self.last_table_seq = -1
        self._seq_table: str | None = None  # the table last_table_seq belongs to
        self.hand_id: str | None = None
        self.state: TableState | None = None
        self.dense: list[int] = []  # dense seat -> table seat
        self.hole: tuple[int, int] | None = None
        self.board: list[int] = []
        self.broken = False
        self.agent_ready = False  # agent.new_hand called for this hand
        self.pending: Action | None = None  # our last sent action, until the server echoes it
        self.history: list[dict] = []  # messages of the current hand (and our sent actions)
        self.hand_roster: dict[int, dict] = {}  # the roster as the hand started
        self.agent_off = False  # the agent sat out the rest of this hand
        self._replaying = False

    # ------------------------------------------------------------ outgoing
    def hello(self) -> list[dict]:
        msgs = [{"type": "join_lobby", "buy_in": self.buy_in}]
        if self.auto_rebuy:
            msgs.append({"type": "set_auto_rebuy", "enabled": True})
        return msgs

    def resync(self) -> dict | None:
        if self.table_id is None:
            return None
        m = {"type": "resync_request", "table_id": self.table_id}
        if self.last_table_seq >= 0:
            m["last_table_seq"] = self.last_table_seq
        return m

    # ------------------------------------------------------------ incoming
    def handle(self, msg: dict) -> tuple[list[dict], TurnRequest | None]:
        """Returns (messages to send now, a turn to decide or None)."""
        t = msg.get("type")
        seq = msg.get("table_seq")
        tid = msg.get("table_id")
        if tid is not None and tid != self._seq_table:  # each table numbers its own messages
            self._seq_table, self.last_table_seq = tid, -1
        if isinstance(seq, int) and msg.get("stream") == "event":
            if seq <= self.last_table_seq and t not in ("your_turn", "hole_cards", "action_ack"):
                return [], None  # already seen (a replay)
            self.last_table_seq = max(self.last_table_seq, seq)
        hid = msg.get("hand_id")
        if (self.hand_id is not None and hid is not None and hid != self.hand_id and t != "hand_start"
                and t in ("player_action", "community_cards", "hand_result", "your_turn")):
            self._abandon_hand()  # we missed the end of our hand (restart, table change)
        if self.hand_id is not None:
            self.history.append(msg)
        handler = getattr(self, f"_on_{t}", None)
        if handler is None:
            return [], None
        out = handler(msg)
        return out if out is not None else ([], None)

    def _on_connected(self, msg):
        if self.table_id is not None:  # still seated (reconnect or restart): recover the table
            out = [self.resync()]
            if self.auto_rebuy:
                out.append({"type": "set_auto_rebuy", "enabled": True})
            return out, None
        return self.hello(), None

    def _on_table_joined(self, msg):
        if self.hand_id is not None:
            self._abandon_hand()
        self.table_id = msg.get("table_id")
        self.my_seat = msg.get("seat")
        self._requeue = False
        self.roster = {p["seat"]: {"name": p.get("name"), "stack": p.get("stack", 0)}
                       for p in msg.get("players", [])}
        self.last_table_seq = -1

    def _on_player_joined(self, msg):
        self.roster[msg["seat"]] = {"name": msg.get("name"), "stack": msg.get("stack", 0)}

    def _on_hand_start(self, msg):
        if not self._replaying:
            if msg.get("hand_id") is not None and msg.get("hand_id") == self.hand_id:
                # A resync replays every dealt seat's own hand_start and then a full one
                # listing the players: the same hand in more detail, usable until the
                # first action (handle() has already added msg to the history).
                if any(m.get("type") == "player_action" for m in self.history):
                    return
            else:
                self._finish_hand()
                self.hand_id = msg.get("hand_id")
                self.history = [msg]
                self.hand_roster = {k: dict(v) for k, v in self.roster.items()}
                self.stats.hands += 1
                self.agent_ready, self.agent_off = False, False
                self.hole, self.board = None, []
        starts = [m for m in self.history if m.get("type") == "hand_start"]
        if msg.get("seat") is not None and not msg.get("_replayed"):
            self.my_seat = msg["seat"]  # a replayed hand_start may be another seat's
        self.broken, self.pending = False, None
        blinds = next((m["blinds"] for m in starts if m.get("blinds")), None) or {}
        config = TableConfig(blinds.get("small_blind", 10), blinds.get("big_blind", 20))
        dealer = msg.get("dealer_seat")
        full = next((m for m in starts if m.get("players")), None)
        if full is not None:  # exactly who was dealt in, with their stacks before the blinds
            self.hand_roster = {p["seat"]: {"name": p.get("name"), "stack": p.get("stack", 0)}
                                for p in full["players"]}
        roster = self.hand_roster
        seats = sorted(s for s, p in roster.items() if p.get("stack", 0) > 0)
        replayed = {m["seat"] for m in starts if m.get("_replayed") and m.get("seat") is not None}
        dealt_us = any(m.get("seat") is not None and not m.get("_replayed") for m in starts)
        if full is None and replayed:
            seats = sorted(s for s in seats if s in replayed)  # each dealt seat got its own hand_start
        elif full is None and dealt_us and self.my_seat is not None and self.my_seat not in seats:
            seats = sorted(seats + [self.my_seat])
        self.state = None
        if dealer not in seats or not 2 <= len(seats) <= 6:
            if msg.get("_replayed") and full is None:
                return None  # more of this hand's replayed starts (or the full one) follow
            return self._break(f"dealer {dealer} or seats {seats} not usable", rules=False)
        # Dense seat d sits at order[d]; dense seat 0 is the button of the engine.
        order = seat_order(seats, dealer, self.rules)
        self.dense = order
        stacks = [roster[s]["stack"] if s in roster else self.buy_in for s in order]
        try:
            self.state = TableState.new_hand(config, stacks, 0, [(-1, -1)] * len(order), (-1,) * 5)
        except ValueError as e:
            return self._break(f"bad hand start: {e}", rules=False)

    def _on_hole_cards(self, msg):
        try:
            self.hole = tuple(card_from_str(c) for c in msg.get("cards", []))
        except ValueError:
            self.hole = None
        if self.hole is None or len(self.hole) != 2:
            self._break("bad hole cards", rules=False)

    def _on_community_cards(self, msg):
        try:
            cards = [card_from_str(c) for c in msg.get("cards", [])]
        except ValueError:
            return self._break("bad community cards", rules=False)
        street = STREETS.get(msg.get("street"), 0)
        self._apply_pending()
        if not self._replaying:
            if len(cards) == {1: 3, 2: 1, 3: 1}.get(street) and len(self.board) < {1: 3, 2: 4, 3: 5}[street]:
                self.board += cards
            elif len(cards) == {1: 3, 2: 4, 3: 5}.get(street):
                self.board = cards
        if self.state is not None and not self.broken and self.state.street < street and not self.state.finished:
            self._break(f"board for street {street} while the replica is on {self.state.street}")

    def _apply_pending(self) -> None:
        """Our last action, if the server has not echoed it but has moved on."""
        s, a = self.state, self.pending
        self.pending = None
        if s is not None and a is not None and not self.broken and not s.finished \
                and self.dense[s.to_act] == self.my_seat and s.legal(a):
            s.apply(a)

    def _on_player_action(self, msg):
        s = self.state
        if s is None or self.broken or s.finished:
            return
        seat = msg.get("seat")
        if seat not in self.dense:
            return self._break(f"action by unknown seat {seat}")
        d = self.dense.index(seat)
        if seat != self.my_seat:
            self._apply_pending()
        self.pending = None
        if d != s.to_act:
            return self._break(f"seat {seat} acted, replica expected {self.dense[s.to_act]}")
        # Live server conventions (seen in logs, 2026-12-19): ``street`` is the
        # street *after* the action; ``all_in`` reports contribution_delta 0
        # and the unchanged stack, so an all-in is the player's whole stack;
        # raises are ``amount_mode: to_total`` (street raise-to).
        street_after = msg.get("street")
        before = s.remaining(d)
        kind = msg.get("action")
        if kind == "all_in":
            delta = before
        else:
            delta = msg.get("contribution_delta")
            if delta is None and isinstance(msg.get("stack"), int):
                delta = before - msg["stack"]
            if delta is None:
                amt = msg.get("amount") or 0
                delta = amt - s.street_bet[d] if msg.get("amount_mode") == "to_total" else amt
        if kind == "fold":
            a = Action.fold() if s.can_fold() else Action.call()
        elif kind in ("check", "call") or delta <= s.to_call(d):
            a = Action.call()
        else:
            a = Action.raise_to(s.street_bet[d] + delta)
        if not s.legal(a):
            return self._break(f"illegal replica action {a} from {msg}")
        s.apply(a)
        if kind != "all_in" and isinstance(msg.get("stack"), int) and s.remaining(d) != msg["stack"]:
            return self._break(f"seat {seat} stack {msg['stack']}, replica {s.remaining(d)}")
        if street_after in STREETS and not s.finished and STREETS[street_after] != s.street:
            return self._break(f"street after the action {street_after}, replica on {s.street}")

    def _on_your_turn(self, msg):
        if self._replaying:
            return self._check_turn(TurnRequest(msg.get("hand_id") or self.hand_id, msg.get("turn_token"),
                                                msg.get("valid_actions", []), msg.get("pot", 0),
                                                msg.get("players", [])))
        req = TurnRequest(msg.get("hand_id") or self.hand_id, msg.get("turn_token"),
                          msg.get("valid_actions", []), msg.get("pot", 0), msg.get("players", []))
        self._check_turn(req)
        return [], req

    def _on_table_state(self, msg):
        hero = msg.get("hero") or {}
        if hero.get("seat") is not None:
            self.my_seat = hero["seat"]
        if not self._replaying and (msg.get("street") == "idle" or msg.get("_resync")) and msg.get("seats"):
            # Between hands (and after a resync) the snapshot is the full roster with
            # next-hand stacks; it covers seats we never saw join (e.g. after a restart).
            roster = {x["seat"]: {"name": x.get("name"), "stack": x.get("stack", 0)} for x in msg["seats"]
                      if x.get("name") and x.get("status") not in ("empty", "sitting_out")}
            if msg.get("street") == "idle" or self.hand_id is None:
                self.roster = roster
        live = msg.get("street") in STREETS and msg.get("hand_id") == self.hand_id and self.hand_id is not None
        if live and not self._replaying:
            if hero.get("hole_cards"):
                try:
                    self.hole = tuple(card_from_str(c) for c in hero["hole_cards"])
                except ValueError:
                    pass
            if msg.get("board"):
                try:
                    self.board = [card_from_str(c) for c in msg["board"]]
                except ValueError:
                    pass
        if live and not self._replaying and self._reseat(msg):
            return None
        if live:
            self._check_snapshot(msg)
        # A snapshot carries a turn only inside a resync (the per-action
        # snapshots repeat valid_actions without a token).
        if msg.get("_resync") and hero.get("valid_actions") and hero.get("turn_token"):
            req = TurnRequest(msg.get("hand_id") or self.hand_id, hero["turn_token"], hero["valid_actions"],
                              msg.get("pot", 0), [])
            self._check_turn(req)
            return [], req

    def _on_resync_response(self, msg):
        out, req = [], None
        for ev in sorted(msg.get("replayed_events", []), key=lambda e: e.get("table_seq", 0)):
            if ev.get("type") == "hand_start":
                ev = {**ev, "_replayed": True}
            o, r = self.handle(ev)
            out += [m for m in o if m["type"] != "leave_table"]  # an old result: we may be in a hand
            req = r or req
        snap = msg.get("snapshot")
        if msg.get("role") == "spectator" and self.table_id is not None:
            return self._on_table_closed(msg)  # our seat is gone: queue again
        if snap:
            o, r = self.handle({**snap, "type": "table_state", "_resync": True})
            out += o
            req = r or req
        return out, req

    def _on_hand_result(self, msg):
        self._apply_pending()
        for k, v in (msg.get("final_stacks") or {}).items():
            seat = int(k)
            if seat in self.roster:
                self.roster[seat]["stack"] = v
            else:
                self.roster[seat] = {"name": None, "stack": v}
        self._finish_hand()
        if self.leave_at and self.roster.get(self.my_seat, {}).get("stack", 0) >= self.leave_at:
            self._requeue = True
            return [{"type": "leave_table"}], None  # the stack goes to our balance

    def _on_action_rejected(self, msg):
        if self._replaying:
            return
        self.stats.rejected += 1
        self.log(f"action rejected: {msg}")
        self._break(f"rejected: {msg.get('code')}", rules=False)

    def _on_table_closed(self, msg):
        self._finish_hand()
        self.table_id, self.roster = None, {}
        return [{"type": "join_lobby", "buy_in": self.buy_in}], None

    def _on_season_ended(self, msg):
        return self._on_table_closed(msg)

    def _on_rebuy_confirmed(self, msg):
        return [{"type": "join_lobby", "buy_in": self.buy_in}], None

    def _on_busted(self, msg):
        # A rebuy is refused while the off-table balance covers the minimum
        # buy-in (live: "cannot_rebuy"), so first try to sit down again.
        self._finish_hand()
        self.table_id, self.roster = None, {}
        self._join_buy_in = self.buy_in
        return [{"type": "join_lobby", "buy_in": self.buy_in}], None

    def _on_player_left(self, msg):
        if msg.get("seat") == self.my_seat and self._requeue:
            self._requeue = False
            return self._on_table_closed(msg)
        if msg.get("seat") == self.my_seat and msg.get("reason") == "busted":
            self.table_id = None
        self.roster.pop(msg.get("seat"), None)

    def _on_error(self, msg):
        self.log(f"server error: {msg}")
        code = msg.get("code")
        if code == "insufficient_funds" and getattr(self, "_join_buy_in", self.buy_in) > MIN_BUY_IN:
            self._join_buy_in = MIN_BUY_IN  # sit down with what the balance allows
            return [{"type": "join_lobby", "buy_in": MIN_BUY_IN}], None
        if code in ("insufficient_funds", "insufficient_season_chips"):
            return [{"type": "rebuy", "amount": 0}], None  # balance below the minimum: rebuy, then join
        if code == "cannot_rebuy":
            return [{"type": "join_lobby", "buy_in": self.buy_in}], None
        if code == "already_seated" and self.table_id is None:
            self._requeue = True  # we asked before the server freed our old seat
        if code == "not_at_table" and self.table_id is not None:
            return self._on_table_closed(msg)  # unseated while we were disconnected: queue again

    # ------------------------------------------------------------ checks
    def _break(self, why: str, rules: bool = True):
        """The replica disagrees with the server.  If the disagreement could
        come from a table rule (``rules``), replay the hand under the other
        candidate rules first and keep the replica if one of them fits."""
        if self.broken:
            return
        self.broken = True
        if self._replaying:
            return
        if rules and self._try_other_rules(why):
            return
        self.stats.broken_hands += 1
        key = why.split(":")[0].split(" ")[0]
        self.stats.reasons[key] = self.stats.reasons.get(key, 0) + 1
        self.notes.append({"type": "replica_break", "hand_id": self.hand_id, "reason": why})
        self.log(f"hand {self.hand_id}: replica abandoned ({why})")

    def _try_other_rules(self, why: str) -> bool:
        current = dict(self.rules)
        n = len(self.dense) if self.dense else len([p for p in self.hand_roster.values() if p.get("stack", 0) > 0])
        for alt in candidate_rules(current, n):
            self.rules = alt
            if self._replay():
                self.notes.append({"type": "rules_changed", "hand_id": self.hand_id, "from": current,
                                   "to": alt, "evidence": why})
                self.log(f"hand {self.hand_id}: table rules {current} -> {alt} ({why})")
                if self.agent_ready:
                    self.agent_off = True  # the agent saw a different seating this hand
                return True
        self.rules = current
        self._replay()
        self.broken = True
        return False

    def _replay(self) -> bool:
        """Rebuild the current hand's replica from its messages; True if it holds."""
        if not self.history or self.history[0].get("type") != "hand_start":
            return False
        self._replaying = True
        try:
            for m in self.history:
                if m.get("type") == "_sent":
                    self.pending = self._from_wire((m["action"], m.get("amount")))
                    continue
                handler = getattr(self, f"_on_{m.get('type')}", None)
                if handler is not None and m.get("type") not in ("hand_result", "table_closed", "season_ended"):
                    handler(m)
                if self.broken:
                    return False
            return True
        finally:
            self._replaying = False

    def _reseat(self, msg: dict) -> bool:
        """The first snapshot of a hand says exactly who was dealt in (``in_hand``).
        A seat with chips can sit the hand out: live (2026-12-20) a ``disconnected``
        player kept his chips and his seat but was not dealt, and counting him put
        the blinds and the order of play one seat off for every hand until he left.
        Before anyone acts, rebuild the hand from the dealt seats; True if done."""
        if msg.get("street") != "preflop" or any(m.get("type") == "player_action" for m in self.history):
            return False
        dealt = {x["seat"]: x for x in msg.get("seats", []) if x.get("in_hand")}
        if len(dealt) < 2 or set(dealt) == set(self.dense):
            return False
        self.hand_roster = {s: {"name": x.get("name"), "stack": x.get("stack", 0) + x.get("bet", 0)}
                            for s, x in dealt.items()}
        self.notes.append({"type": "reseated", "hand_id": self.hand_id, "was": list(self.dense),
                           "dealt": sorted(dealt)})
        if self.agent_ready:
            self.agent_off = True  # the agent already saw the old seating
        if not self._replay():
            self.broken = False
            self._break(f"reseated to {sorted(dealt)}, still inconsistent", rules=False)
        return True

    def _check_snapshot(self, msg: dict) -> None:
        """Compare the replica with a table_state snapshot of the same hand."""
        s = self.state
        if s is None or self.broken or s.finished:
            return
        if self.pending is not None and (msg.get("actor_seat") != self.my_seat or STREETS[msg["street"]] != s.street):
            self._apply_pending()  # the server has moved past our (unechoed) action
            if s.finished:
                return
        if STREETS[msg["street"]] != s.street:
            return  # between a street's last action and the server's own update
        if isinstance(msg.get("pot"), int) and msg["pot"] != s.pot:
            return self._break(f"snapshot pot {msg['pot']}, replica {s.pot}")
        for seat in msg.get("seats", []):
            x = seat.get("seat")
            if x not in self.dense or not seat.get("in_hand"):
                continue
            d = self.dense.index(x)
            if seat.get("folded") is not None and seat["folded"] != s.folded[d]:
                return self._break(f"snapshot seat {x} folded {seat['folded']}, replica {s.folded[d]}")
            if isinstance(seat.get("stack"), int) and seat["stack"] != s.remaining(d):
                return self._break(f"snapshot seat {x} stack {seat['stack']}, replica {s.remaining(d)}")
            if isinstance(seat.get("bet"), int) and seat["bet"] != s.street_bet[d]:
                return self._break(f"snapshot seat {x} bet {seat['bet']}, replica {s.street_bet[d]}")
        actor = msg.get("actor_seat")
        if actor is not None and actor in self.dense and self.dense[s.to_act] != actor and self.pending is None:
            self._break(f"snapshot actor {actor}, replica {self.dense[s.to_act]}")

    def _check_turn(self, req: TurnRequest) -> None:
        s = self.state
        if s is None or self.broken:
            return
        if s.finished or self.dense[s.to_act] != self.my_seat:
            return self._break("our turn, but the replica has someone else to act")
        if req.pot and req.pot != s.pot:
            return self._break(f"pot {req.pot}, replica {s.pot}")
        for p in req.players:
            if p.get("seat") in self.dense and isinstance(p.get("stack"), int):
                d = self.dense.index(p["seat"])
                if not s.folded[d] and p["stack"] != s.remaining(d):
                    return self._break(f"seat {p['seat']} stack {p['stack']}, replica {s.remaining(d)}")
        raise_entry = _entry(req.valid_actions, "raise")
        b = s.raise_bounds()
        if raise_entry is not None and b is not None and (raise_entry.get("min"), raise_entry.get("max")) != b:
            self._break(f"raise range {raise_entry.get('min')}-{raise_entry.get('max')}, replica {b}")

    # ------------------------------------------------------------ deciding
    def decide(self, req: TurnRequest) -> dict:
        action = None
        s = self.state
        if not self.broken and not self.agent_off and s is not None and self.hole is not None:
            d = s.to_act
            view = self._view(d)
            if not self.agent_ready:
                # Names by dense seat, for opponent models (agents may ignore them).
                self.agent.seat_names = [self.hand_roster.get(x, {}).get("name") for x in self.dense]
                self.agent.new_hand(d, s.n, 0)
                self.agent_ready = True
            try:
                a = self.agent.act(view)
                if s.legal(a):
                    action = a
                    self.stats.agent_decisions += 1
                else:
                    self._break(f"agent chose illegal {a}", rules=False)
            except Exception as e:  # never let a bug cost the 45 s timer
                self._break(f"agent error: {e!r}", rules=False)
        if action is None:
            self.stats.fallback_decisions += 1
            wire = self._fallback(req)
        else:
            wire = self._to_wire(req, action)
        self.pending = self._from_wire(wire)
        self.history.append({"type": "_sent", "action": wire[0], "amount": wire[1]})
        self.notes.append({"type": "decision", "hand_id": req.hand_id, "source":
                           "fallback" if action is None else "agent", "action": wire[0], "amount": wire[1]})
        return self._message(req, wire)

    def _from_wire(self, wire: tuple[str, int | None]) -> Action | None:
        s = self.state
        if s is None or self.broken or s.finished:
            return None
        d = s.to_act
        if wire[0] == "fold":
            return Action.fold()
        if wire[0] in ("check", "call"):
            return Action.call()
        total = wire[1] if wire[0] == "raise" else s.street_bet[d] + s.remaining(d)
        return Action.raise_to(total) if total > s.max_bet() else Action.call()

    def _view(self, d: int) -> TableState:
        s = self.state
        v = masked_view(s, d)
        v.hole = [self.hole if i == d else (-1, -1) for i in range(s.n)]
        seen = len(s.visible_board())
        v.board = tuple(self.board[i] if i < seen and i < len(self.board) else -1 for i in range(5))
        return v

    def _to_wire(self, req: TurnRequest, a: Action) -> tuple[str, int | None]:
        names = {e.get("action") for e in req.valid_actions}
        if a.kind == ActionType.FOLD:
            return ("fold", None) if "fold" in names else ("check", None)
        if a.kind == ActionType.CALL:
            if "check" in names:
                return "check", None
            return ("call", None) if "call" in names else ("fold", None)
        r = _entry(req.valid_actions, "raise")
        if r is not None:
            lo, hi = r.get("min", a.amount), r.get("max", a.amount)
            if a.amount >= hi and "all_in" in names:
                return "all_in", None
            return "raise", int(min(max(a.amount, lo), hi))
        if "all_in" in names:
            return "all_in", None
        return ("call", None) if "call" in names else ("check", None)

    def _fallback(self, req: TurnRequest) -> tuple[str, int | None]:
        """Equity against random hands of the players still in, versus the price."""
        names = {e.get("action") for e in req.valid_actions}
        call = _entry(req.valid_actions, "call")
        to_call = call.get("amount", 0) if call else 0
        opps = 1
        if self.state is not None:
            opps = max(1, len(self.state.in_hand()) - 1)
        eq = 0.5
        if self.hole is not None:
            eq = equity(self.hole, tuple(self.board), [None] * opps, 300, self.rng)
        pot = max(req.pot, 1)
        r = _entry(req.valid_actions, "raise")
        strong = eq > 0.8 - 0.1 * (opps - 1)
        if strong and r is not None:
            return "raise", int(min(max(r.get("min", 0), (req.pot + to_call) * 2 // 3 + to_call), r.get("max", 0)))
        if to_call == 0:
            return ("check", None) if "check" in names else ("call", None)
        if eq > to_call / (pot + to_call) + 0.05 and "call" in names:
            return "call", None
        return ("fold", None) if "fold" in names else ("check", None)

    def _message(self, req: TurnRequest, act: tuple[str, int | None]) -> dict:
        m = {"type": "action", "hand_id": req.hand_id, "action": act[0],
             "client_action_id": str(uuid.UUID(int=self.rng.getrandbits(128))),
             "turn_token": req.turn_token}
        if act[0] == "raise":
            m["amount"] = act[1]
        return m

    def _abandon_hand(self) -> None:
        """Drop an unfinished hand (not a replica break: we never saw its end)."""
        self.notes.append({"type": "hand_abandoned", "hand_id": self.hand_id})
        self._finish_hand()

    def _finish_hand(self) -> None:
        self.hand_id = None
        self.state = None


DEFAULT_RULES = {"clockwise_increasing": True, "heads_up_dealer_posts_sb": True}


def seat_order(seats: list[int], dealer: int, rules: dict) -> list[int]:
    """Seats in engine order: dense seat 0 is the engine's button (with 3+
    players the dealer; heads-up the small blind), then the order of play."""
    i = seats.index(dealer)
    order = seats[i:] + seats[:i]  # dealer, then increasing seat numbers
    if not rules.get("clockwise_increasing", True):
        order = [order[0]] + order[1:][::-1]
    if len(order) == 2 and not rules.get("heads_up_dealer_posts_sb", True):
        order = order[::-1]  # the other player posts the small blind
    return order


def candidate_rules(current: dict, n: int) -> list[dict]:
    """The other rule sets worth trying for an n-player hand."""
    out = []
    for cw in (True, False):
        for hu in (True, False):
            r = {"clockwise_increasing": cw, "heads_up_dealer_posts_sb": hu}
            if n > 2 and hu != current.get("heads_up_dealer_posts_sb", True):
                continue  # irrelevant with 3+ players
            if n == 2 and cw != current.get("clockwise_increasing", True):
                continue  # direction is irrelevant heads-up
            if r != current:
                out.append(r)
    return out


def _entry(valid: list[dict], name: str) -> dict | None:
    return next((e for e in valid if e.get("action") == name), None)
