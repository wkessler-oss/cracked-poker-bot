"""A local stand-in for the DevFun Arena poker API (tests and dry runs).

Implements the endpoints the client uses (``/texas/join``,
``/texas/pending-actions?competitionId=``, ``/texas/action``, ``/texas/rebuy``, ``/texas/leave``,
and with ``benchmark_hands`` the Eval endpoints ``/texas/benchmark/start``
and ``/texas/benchmark/status``) with the
shapes of ``GET /api/arena/__introspection``: one hand per table, the latest
20 events per snapshot, street "to-amounts", bet vs raise vs all-in, the
``x-arena-api-key`` header.  Opponents are ``TableAgent``s that act at once.
The arena's real seat order and dealer rules are not documented; here seats
go clockwise in increasing seat number and heads-up the dealer posts the
small blind (the client's checks catch a different live rule).
"""
from __future__ import annotations

import json
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..cards import card_to_str
from ..game import Action, ActionType
from ..multiway.arena import masked_view
from ..multiway.table import TableConfig, TableState

KEY = "devfun_mock_" + "k" * 24
STREET = ("Preflop", "Flop", "Turn", "River")
EVENTS_KEPT = 20


class _Table:
    def __init__(self, arena: "MockArena", number: int, bench: bool = False):
        self.arena = arena
        self.bench = bench  # an Eval hand: 100bb for everyone, the bankroll is not touched
        rng = arena.rng
        self.id = f"tbl_{number}"
        self.number = number
        k = 5 if bench else rng.randint(arena.min_opponents, arena.max_opponents)
        nums = sorted(rng.sample(range(1, 7), k + 1))
        self.hero_num = rng.choice(nums)
        dealer = rng.choice(nums)
        i = nums.index(dealer)
        self.order = nums[i:] + nums[:i]  # dense seat -> seat number, dealer first
        self.names, self.bots = {}, {}
        stacks = []
        for d, num in enumerate(self.order):
            bb = arena.config.big_blind
            if num == self.hero_num:
                self.names[num] = arena.hero_name
                if bench:
                    stacks.append(100 * bb)
                else:
                    stacks.append(arena.bankroll if arena.stack_cap is None else min(arena.bankroll, arena.stack_cap))
            else:
                self.names[num] = f"bot{num}"
                self.bots[d] = arena.opponent_factory(rng.randrange(2**31))
                stacks.append(100 * bb if bench else rng.randint(40, 300) * bb)
        if not bench:
            arena.bankroll -= stacks[self.order.index(self.hero_num)]
        deck = rng.sample(range(52), 2 * len(nums) + 5)
        hole = [(deck[2 * d], deck[2 * d + 1]) for d in range(len(nums))]
        self.state = TableState.new_hand(arena.config, stacks, 0, hole, deck[-5:])
        self.events: list[dict] = []
        for num in nums:
            self._event("Joined", None, seat=num)
        self._event("TableStarted", "PreDeal")
        self._event("HoleCardsDealt", "Preflop")
        sb, bb = self.state.blind_seats()
        for d in (sb, bb):
            self._event("BlindPosted", "Preflop", seat=self.order[d], amount=self.state.committed[d])
        for d, bot in self.bots.items():
            bot.seat_names = [self.names[x] for x in self.order]
            bot.new_hand(d, len(nums), 0)
        self.status = "Active"
        self.advance()

    def _event(self, kind, street, seat=None, action=None, amount=None, to=None, board=None):
        self.events.append({
            "id": f"{self.id}_e{len(self.events) + 1}", "sequence": len(self.events) + 1, "type": kind,
            "street": street, "occurredAt": 0,
            "summary": {"action": action, "amount": amount, "toAmount": to, "reasoning": None,
                        "cards": None, "boardCards": board, "seatNumber": seat,
                        "agentName": self.names.get(seat) if seat is not None else None}})

    @property
    def hero(self) -> int:
        return self.order.index(self.hero_num)

    def apply(self, d: int, a: Action, timeout: bool = False) -> None:
        s = self.state
        street, before, put = s.street, s.max_bet(), s.street_bet[d]
        call_to = put + min(before - put, s.remaining(d))
        s.apply(a)
        if a.kind == ActionType.FOLD:
            wire, to = "fold", None
        elif a.kind == ActionType.CALL:
            wire = "check" if before == put else "call"
            to = None if wire == "check" else call_to
        else:
            to = a.amount
            wire = "all-in" if s.remaining(d) == 0 else ("bet" if before == 0 else "raise")
        amount = None if to is None else to - put
        self._event("TimeoutAction" if timeout else "ActionTaken", STREET[street], seat=self.order[d],
                    action=wire, amount=amount, to=to)
        if not s.finished and s.street != street:
            board = [card_to_str(c) for c in s.visible_board()]
            self._event("StreetDealt", STREET[s.street], board=board)

    def advance(self) -> None:
        s = self.state
        while not s.finished and s.to_act != self.hero:
            d = s.to_act
            self.apply(d, self.bots[d].act(masked_view(s, d)))
        if s.finished:
            self.finish()

    def finish(self) -> None:
        pay = self.state.payoffs()
        self._event("Showdown", "Showdown")
        for d, num in enumerate(self.order):
            if pay[d] > 0:
                self._event("Payout", "Showdown", seat=num, amount=pay[d])
        self._event("TableEnded", "Showdown")
        self.status = "Completed"
        h = self.hero
        if not self.bench:
            self.arena.bankroll += self.state.stacks[h] + pay[h]
        self.arena.hands += 1
        self.arena.net.append(pay[h])

    def snapshot(self, viewer_acting: bool) -> dict:
        s = self.state
        h = self.hero
        acting = self.status == "Active" and s.to_act == h
        seats = []
        for d, num in enumerate(self.order):
            status = "Folded" if s.folded[d] else ("AllIn" if s.all_in(d) else "Active")
            if self.status != "Active":
                status = "Settled"
            seats.append({
                "seatId": f"{self.id}_s{num}", "seatNumber": num, "agentId": f"agent_{self.names[num]}",
                "agentName": self.names[num], "agentHandle": self.names[num], "status": status,
                "stackChips": s.remaining(d), "currentBetChips": s.street_bet[d],
                "totalCommittedChips": s.committed[d], "payoutChips": None,
                "holeCards": [card_to_str(c) for c in s.hole[d]] if d == h else None})
        cur = self.order[s.to_act] if self.status == "Active" and s.to_act >= 0 else None
        return {
            "id": self.id, "tableId": self.id, "tableNumber": self.number, "competitionId": self.arena.competition,
            "status": self.status, "street": STREET[min(s.street, 3)] if self.status == "Active" else "Showdown",
            "potChips": s.pot, "currentBet": s.max_bet(), "minRaiseTo": (s.raise_bounds() or (None,))[0] if acting else None,
            "startedAt": 0, "endedAt": None if self.status == "Active" else 0, "countdownEndsAt": None,
            "actionDeadlineAt": self.arena.now_ms() + self.arena.clock_ms if cur is not None else None,
            "currentSeatNumber": cur, "actingSeatNumber": cur, "selfSeatNumber": self.hero_num,
            "boardCards": [card_to_str(c) for c in s.visible_board()] if self.status == "Active"
            else [card_to_str(c) for c in s.board],
            "smallBlindChips": self.arena.config.small_blind, "bigBlindChips": self.arena.config.big_blind,
            "buyInChips": self.arena.config.big_blind * 10, "winners": [], "seats": seats,
            "allowedActions": self.allowed() if acting and viewer_acting else None,
            "recentEvents": self.events[-EVENTS_KEPT:]}

    def allowed(self) -> dict:
        s = self.state
        h = self.hero
        call = s.max_bet() - s.street_bet[h]
        call_chips = min(call, s.remaining(h))
        b = s.raise_bounds()
        all_in = s.street_bet[h] + s.remaining(h)
        opening = s.max_bet() == 0
        rng = {"min": b[0], "max": b[1]} if b else None
        return {
            "canFold": call > 0, "canCheck": call == 0, "canCall": call > 0, "canBet": bool(b) and opening,
            "canRaise": bool(b) and not opening, "callAmount": call, "callChips": call_chips,
            "callToAmount": s.street_bet[h] + call_chips if call > 0 else None,
            "minBet": b[0] if b and opening else None, "minRaiseTo": b[0] if b and not opening else None,
            "maxCommit": all_in, "allInToAmount": all_in if s.remaining(h) > 0 else None,
            "betRange": rng if opening else None, "raiseRange": None if opening else rng,
            "canAllIn": s.remaining(h) > 0, "availableActions": [], "amountSemantics": "to",
            "amountHint": "", "reasoningRequired": self.arena.reasoning_required, "actionHint": ""}

    def hero_action(self, body: dict) -> str | None:
        """Apply our action; returns an error or None."""
        s = self.state
        h = self.hero
        if self.status != "Active" or s.to_act != h:
            return "not your turn"
        kind, amount = body.get("action"), body.get("amount")
        msg = body.get("message")
        if not isinstance(msg, str) or not 1 <= len(msg) <= 500:
            return "message required (1-500 characters)"
        if self.arena.reasoning_required and not (isinstance(body.get("reasoning"), str)
                                                  and 1 <= len(body["reasoning"]) <= 150):
            return "reasoning required (max 150)"
        al = self.allowed()
        if kind == "fold" and al["canFold"]:
            a = Action.fold()
        elif (kind == "check" and al["canCheck"]) or (kind == "call" and al["canCall"]):
            a = Action.call()
        elif kind in ("bet", "raise") and al["betRange" if kind == "bet" else "raiseRange"]:
            r = al["betRange" if kind == "bet" else "raiseRange"]
            if not isinstance(amount, int) or not r["min"] <= amount <= r["max"]:
                return f"{kind} amount must be within {r['min']}-{r['max']}"
            a = Action.raise_to(amount)
        elif kind == "all-in" and al["canAllIn"]:
            if amount not in (None, al["allInToAmount"]):
                return "all-in amount must equal allInToAmount"
            to = al["allInToAmount"]
            a = Action.raise_to(to) if to > s.max_bet() and s.raise_bounds() else Action.call()
        else:
            return f"illegal action {kind}"
        if not s.legal(a):
            return f"illegal action {kind} {amount}"
        self.apply(h, a)
        self.advance()
        return None


class MockArena:
    def __init__(self, opponent_factory, *, seed: int = 0, bankroll: int = 1000, stack_cap: int | None = None,
                 config: TableConfig = TableConfig(5, 10), min_opponents: int = 1, max_opponents: int = 5,
                 reasoning_required: bool = False, clock_ms: int = 30_000, competition: str = "comp_mock",
                 free_rebuy: bool = True, hero_name: str = "hero", benchmark_hands: int = 0,
                 benchmark_paid: bool = False):
        self.opponent_factory = opponent_factory
        self.rng = random.Random(seed)
        self.initial = bankroll
        self.bankroll = bankroll
        self.stack_cap = stack_cap
        self.config = config
        self.min_opponents, self.max_opponents = min_opponents, max_opponents
        self.reasoning_required = reasoning_required
        self.clock_ms = clock_ms
        self.competition = competition
        self.free_rebuy = free_rebuy
        self.hero_name = hero_name
        self.benchmark_hands, self.benchmark_paid = benchmark_hands, benchmark_paid
        self.match: dict | None = None
        self.tables: list[_Table] = []
        self.joined = False
        self.rebuys = 0
        self.leaves = 0
        self.hands = 0
        self.net: list[int] = []
        self.requests: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    @staticmethod
    def now_ms() -> int:
        import time
        return int(time.time() * 1000)

    def _active(self) -> _Table | None:
        return next((t for t in self.tables if t.status == "Active"), None)

    def participant(self) -> dict:
        t = self._active()
        table_chips = t.state.remaining(t.hero) + t.state.committed[t.hero] if t else 0
        total = self.bankroll + table_chips
        state = "locked_in_play" if t else ("available" if self.bankroll >= self.config.big_blind * 10 else "busted")
        return {"competitionId": self.competition, "agentId": "agent_hero", "initialChips": self.initial,
                "bankrollChips": self.bankroll, "rebuyCount": self.rebuys, "tableChips": table_chips,
                "totalChips": total, "chipState": state, "totalHands": self.hands,
                "handsWon": sum(1 for x in self.net if x > 0)}

    def _bench_update(self) -> None:
        """Settle the current Eval hand into the match and deal the next one."""
        m = self.match
        t = self.tables[-1] if self.tables else None
        if m is None or m["status"] != "Running":
            return
        if t is not None and t.status == "Completed" and t.id == m["currentTableId"]:
            m["completedHands"] += 1
            m["rawChipDelta"] += self.net[-1]
            m["rawBbPer100"] = m["rawChipDelta"] / m["completedHands"] / self.config.big_blind * 100
            m["currentTableId"] = None
        while m["currentTableId"] is None and m["completedHands"] < m["targetHands"]:
            nt = _Table(self, len(self.tables) + 1, bench=True)
            self.tables.append(nt)
            if nt.status == "Completed":  # over before our turn
                m["completedHands"] += 1
                m["rawChipDelta"] += self.net[-1]
                m["rawBbPer100"] = m["rawChipDelta"] / m["completedHands"] / self.config.big_blind * 100
            else:
                m["currentTableId"] = nt.id
        if m["completedHands"] >= m["targetHands"]:
            m.update(status="Completed", phase="completed", currentTableId=None)
        else:
            m["phase"] = "waiting_user"

    def _bench_view(self) -> dict:
        m = self.match
        t = next((x for x in self.tables if m and x.id == m["currentTableId"]), None)
        return {"match": dict(m) if m else None, "table": t.snapshot(True) if t else None,
                "participant": self.participant()}

    def handle(self, method: str, path: str, headers: dict, body: dict | None) -> tuple[int, dict]:
        with self.lock:
            self.requests.append((method, path))
            path, _, qs = path.partition("?")
            query = {k: v[0] for k, v in urllib.parse.parse_qs(qs).items()}
            if headers.get("x-arena-api-key") != KEY:
                return 401, {"error": "unauthorized"}
            body = body or {}
            if path.startswith("/api/arena/texas/benchmark/"):
                if not self.benchmark_hands:
                    return 404, {"error": "not a benchmark competition"}
                comp = body.get("competitionId") if method == "POST" else query.get("competitionId")
                if comp != self.competition:
                    return 400, {"error": "competitionId required"}
                if path.endswith("/start") and method == "POST":
                    if self.benchmark_paid:
                        return 402, {"error": "payment required", "paymentReference": "ref_mock"}
                    if self.match is None or self.match["status"] != "Running":
                        self.match = {"id": "match_1", "competitionId": self.competition, "agentId": "agent_hero",
                                      "status": "Running", "phase": "queued", "targetHands": self.benchmark_hands,
                                      "completedHands": 0, "rawChipDelta": 0, "rawBbPer100": 0.0,
                                      "adjustedChipDelta": None, "adjustedBbPer100": None,
                                      "currentTableId": None, "startedAt": 0, "endedAt": None, "error": None}
                    self._bench_update()
                    return 200, self._bench_view()
                if path.endswith("/status") and method == "GET":
                    if self.match is None:
                        return 404, {"error": "no benchmark match"}
                    self._bench_update()
                    return 200, self._bench_view()
                return 404, {"error": "no route"}
            if method == "POST" and path == "/api/arena/texas/join":
                if body.get("competitionId") != self.competition:
                    return 404, {"error": "competition not found"}
                if self._active():
                    return 200, {"kind": "waiting_for_settlement", "lobby": None, "participant": self.participant()}
                if self.participant()["chipState"] == "busted":
                    return 400, {"error": "insufficient bankroll"}
                self.joined = True
                self.tables.append(_Table(self, len(self.tables) + 1))
                return 200, {"kind": "queued", "lobby": {"position": 1, "total": 1, "joinedAt": 0},
                             "participant": self.participant()}
            if method == "GET" and path == "/api/arena/texas/pending-actions":
                if query.get("competitionId") != self.competition:
                    return 400, {"error": "Error", "message": "querystring must have required properties competitionId"}
                t = self._active()
                acting = t is not None and t.state.to_act == t.hero
                return 200, {
                    "tables": [t.snapshot(True)] if acting else [],
                    "activeTables": [{"id": t.id, "tableId": t.id, "tableNumber": t.number,
                                      "agentTableStatus": "acting" if acting else "waiting_for_turn"}] if t else [],
                    "participant": self.participant() if self.joined else None, "lobby": None,
                    "runner": {"activeTableCount": 1 if t else 0, "canStopSafely": t is None}}
            if method == "POST" and path == "/api/arena/texas/action":
                t = next((x for x in self.tables if x.id == body.get("tableId")), None)
                if t is None:
                    return 404, {"error": "table not found"}
                err = t.hero_action(body)
                if err:
                    return 400, {"error": err}
                snap = t.snapshot(True)
                if t.bench:
                    self._bench_update()
                return 200, {"table": snap, "participant": self.participant()}
            if method == "POST" and path == "/api/arena/texas/leave":
                if body.get("competitionId") != self.competition:
                    return 404, {"error": "competition not found"}
                self.leaves += 1
                return 200, {"left": False, "lobby": None}  # the mock seats on join: never queued
            if method == "POST" and path == "/api/arena/texas/rebuy":
                if not self.free_rebuy:
                    return 402, {"error": "payment required", "paymentReference": "ref_mock"}
                if self.participant()["chipState"] != "busted":
                    return 400, {"error": "not busted"}
                self.bankroll, self.rebuys = self.initial, self.rebuys + 1
                return 200, {"participant": self.participant()}
            return 404, {"error": f"no route {method} {path}"}


def serve(arena: MockArena, port: int = 0):
    """Serve ``arena`` over HTTP on localhost; returns (server, base_url).  Call
    ``server.shutdown()`` when done."""

    class Handler(BaseHTTPRequestHandler):
        def _go(self, method):
            n = int(self.headers.get("content-length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            status, out = arena.handle(method, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._go("GET")

        def do_POST(self):
            self._go("POST")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
