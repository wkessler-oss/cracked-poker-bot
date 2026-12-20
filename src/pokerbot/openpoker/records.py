"""Per-hand records from Open Poker message logs.

``HandRecorder`` is a ``Session`` that never decides: it is fed the logged
messages (received, plus our own sent actions) and, from the same replica
the live bot keeps, writes one record per hand:

    {"hand_id", "table_id", "dealer", "hero_seat", "hero_cards", "board",
     "players": [{"seat", "name", "stack", "position"}],
     "actions": [{"street", "seat", "name", "action", "added", "to", "pot_before",
                  "to_call", "frac", "raise_index"}],
     "shown": {seat: [cards]}, "net": {seat: chips}, "replica_ok": bool}

``frac`` is a bet or raise size as a fraction of the pot after calling
(raise increment / (pot before + amount to call)); ``raise_index`` counts
the bets and raises before this action on the street (0 = facing no bet).
Because records come from the same code as live play, the replica-break
rate of a replayed log is the live one (minus breaks caused by our agent).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..cards import card_to_str
from ..game import ActionType
from ..multiway.arena import TableAgent
from .session import Session

POSITIONS = {2: ["BTN", "BB"], 3: ["BTN", "SB", "BB"], 4: ["BTN", "SB", "BB", "CO"],
             5: ["BTN", "SB", "BB", "UTG", "CO"], 6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"]}


class _NoAgent(TableAgent):
    def act(self, view):
        raise RuntimeError("the recorder does not decide")


@dataclass
class LogSummary:
    hands: int = 0
    broken: int = 0
    reasons: dict = field(default_factory=dict)
    rule_changes: list = field(default_factory=list)
    amount_matches: dict = field(default_factory=lambda: {"added": 0, "street_total": 0, "other": 0})
    season: list = field(default_factory=list)
    incomplete: int = 0  # hands whose end we never saw (restarts)


class HandRecorder(Session):
    def __init__(self, rules: dict | None = None):
        super().__init__(_NoAgent(), rules=rules)
        self.records: list[dict] = []
        self.summary = LogSummary()
        self.cur: dict | None = None
        self._raises = 0
        self._street = 0

    # The recorder mirrors our sent actions so the replica can apply them if
    # the server does not echo them.
    def sent(self, msg: dict) -> None:
        if msg.get("type") == "action" and self.hand_id is not None:
            wire = (msg.get("action"), msg.get("amount"))
            self.pending = self._from_wire(wire)
            self.history.append({"type": "_sent", "action": wire[0], "amount": wire[1]})

    def _on_hand_start(self, msg):
        # A resync replays several hand_starts for one hand (see Session): the
        # record is rebuilt from the latest until the first action, counted once.
        same = (not self._replaying and self.cur is not None and msg.get("hand_id") is not None
                and msg.get("hand_id") == self.cur["hand_id"])
        if same and self.cur["actions"]:
            return super()._on_hand_start(msg)
        if not self._replaying and not same:
            self._close()
        super()._on_hand_start(msg)
        if self._replaying:
            return
        if not same:
            self.summary.hands += 1
        dense = self.dense if self.state is not None else []
        n = len(dense)
        pos = POSITIONS.get(n, [])
        self.cur = {"hand_id": self.hand_id, "table_id": self.table_id, "dealer": msg.get("dealer_seat"),
                    "hero_seat": self.my_seat if self.my_seat in dense else None,  # None: not dealt in
                    "hero_cards": None, "board": [],
                    "players": [{"seat": s, "name": self.hand_roster.get(s, {}).get("name"),
                                 "stack": self.hand_roster.get(s, {}).get("stack"),
                                 "position": pos[d] if d < len(pos) else None}
                                for d, s in enumerate(dense)],
                    "actions": [], "shown": {}, "net": {}, "replica_ok": True}
        self._raises, self._street = 0, 0

    def _reseat(self, msg) -> bool:
        done = super()._reseat(msg)
        if done and self.cur is not None and not self.cur["actions"]:
            dense = self.dense if self.state is not None else []
            pos = POSITIONS.get(len(dense), [])
            self.cur["hero_seat"] = self.my_seat if self.my_seat in dense else None
            self.cur["players"] = [{"seat": s, "name": self.hand_roster.get(s, {}).get("name"),
                                    "stack": self.hand_roster.get(s, {}).get("stack"),
                                    "position": pos[d] if d < len(pos) else None} for d, s in enumerate(dense)]
        return done

    def _on_hole_cards(self, msg):
        super()._on_hole_cards(msg)
        if self.cur is not None and self.hole:
            self.cur["hero_cards"] = [card_to_str(c) for c in self.hole]

    def _on_community_cards(self, msg):
        super()._on_community_cards(msg)
        if self.cur is not None and not self._replaying:
            self.cur["board"] = [card_to_str(c) for c in self.board]

    def _on_player_action(self, msg):
        s = self.state
        before = None
        if s is not None and not self.broken and not s.finished and msg.get("seat") in self.dense:
            d = self.dense.index(msg["seat"])
            if s.street != self._street:
                self._street, self._raises = s.street, 0
            before = (s.pot, s.to_call(d), s.max_bet(), s.street_bet[d], s.remaining(d), s.street, len(s.history[s.street]))
        super()._on_player_action(msg)
        if self._replaying or self.cur is None:
            return
        # The server labels an action with the street *after* it; the replica knows the real one.
        rec = {"street": before[5] if before is not None else None, "seat": msg.get("seat"), "name": msg.get("name"),
               "action": msg.get("action"), "amount": msg.get("amount"), "stack": msg.get("stack"),
               "pot": msg.get("pot")}
        if before is not None and not self.broken:
            pot, to_call, top, sb, rem, street, k = before
            last = self.state.history[street][k] if len(self.state.history[street]) > k else None
            added = rem - self.state.remaining(self.dense.index(msg["seat"]))
            rec.update(added=added, pot_before=pot, to_call=to_call, raise_index=self._raises)
            if last is not None and last[1].kind == ActionType.RAISE:
                rec["to"] = last[1].amount
                rec["frac"] = round((last[1].amount - top) / max(pot + to_call, 1), 4)
                self._raises += 1
            amt = msg.get("amount")
            if isinstance(amt, int) and msg.get("action") not in ("fold", "check"):
                if sb > 0:  # with nothing in yet, chips added and street total coincide
                    key = "added" if amt == added else "street_total" if amt == sb + added else "other"
                    self.summary.amount_matches[key] += 1
        self.cur["actions"].append(rec)

    def _on_hand_result(self, msg):
        if self.cur is not None and not self._replaying:
            start = {p["seat"]: p["stack"] for p in self.cur["players"]}
            for k, v in (msg.get("final_stacks") or {}).items():
                if int(k) in start and isinstance(start[int(k)], int):
                    self.cur["net"][int(k)] = v - start[int(k)]
            self.cur["shown"] = {int(k): v for k, v in (msg.get("shown_cards") or {}).items()}
            self.cur["replica_ok"] = not self.broken
            if any(n.get("type") == "rules_changed" for n in self.notes):
                pos = POSITIONS.get(len(self.dense), [])
                order = {s: d for d, s in enumerate(self.dense)}
                for p in self.cur["players"]:
                    d = order.get(p["seat"])
                    p["position"] = pos[d] if d is not None and d < len(pos) else None
                self.cur["rules_changed"] = True
        super()._on_hand_result(msg)
        self._close()

    def _break(self, why, rules=True):
        was = self.broken
        super()._break(why, rules)
        if self.broken and not was and not self._replaying:
            self.summary.broken += 1
            key = why.split(":")[0].split(" ")[0]
            self.summary.reasons[key] = self.summary.reasons.get(key, 0) + 1

    def _abandon_hand(self) -> None:
        if self.cur is not None:
            self.cur["replica_ok"] = False  # incomplete: keep the raw record, not the stats
            self.cur["incomplete"] = True
            self.summary.incomplete += 1
        super()._abandon_hand()
        self._close()

    def _close(self) -> None:
        if self.cur is not None:
            if self.broken:
                self.cur["replica_ok"] = False
            self.records.append(self.cur)
            self.cur = None
        for n in self.notes:
            if n.get("type") == "rules_changed":
                self.summary.rule_changes.append(n)
        self.notes.clear()


def parse_log(lines, rules: dict | None = None) -> HandRecorder:
    """Replay a JSON-lines message log ({"dir": "in"|"out"|"note", "msg": ...})."""
    rec = HandRecorder(rules)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        msg = entry.get("msg", {})
        if entry.get("dir") == "in":
            rec.handle(msg)
        elif entry.get("dir") == "out":
            rec.sent(msg)
        elif entry.get("dir") == "note" and msg.get("type") == "season_me":
            rec.summary.season.append(msg.get("data"))
    rec._close()
    return rec
