"""A local stand-in for the Open Poker server, for tests and dry runs.

It seats one remote client (over a WebSocket, or any async send/recv pair)
at a six-seat table with local ``TableAgent``s in some of the other seats,
deals hands with the table engine and speaks the documented message types:
connected, lobby_joined, table_joined, hand_start, hole_cards, your_turn,
action_ack, action_rejected, player_action, community_cards, hand_result.
Where the docs leave a rule open the mock picks one (seats clockwise in
increasing order; heads-up the dealer posts the small blind; player_action
``amount`` is the chips the action added) and options let a test vary the
reporting (``echo_own``, ``send_delta``).

This is not the real server; it only checks that the client follows the
protocol as documented and keeps a correct replica of the hand.
"""
from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field

from ..cards import card_to_str
from ..game import Action, ActionType
from ..multiway.arena import TableAgent, masked_view
from ..multiway.table import TableConfig, TableState
from .session import DEFAULT_RULES, seat_order

STREET_NAMES = ("preflop", "flop", "turn", "river")


@dataclass
class MockResult:
    hands: int = 0
    remote_actions: int = 0
    rejected: int = 0
    timeouts: int = 0
    remote_net: int = 0  # chips won by the remote client
    chips_ok: bool = True
    remote_stacks: list = field(default_factory=list)  # the remote client's stack at each hand's start
    banked: list = field(default_factory=list)  # its stack each time it left the table
    log: list = field(default_factory=list)


class MockTable:
    def __init__(self, field_agents: dict[int, TableAgent], remote_seat: int, *, seed: int = 0,
                 buy_in: int = 2000, config: TableConfig = TableConfig(10, 20),
                 echo_own: bool = True, send_delta: bool = True, action_timeout: float = 45.0,
                 field_stacks: dict[int, int] | None = None, rules: dict | None = None,
                 amount_mode: str = "to_total", snapshots: bool = True):
        self.agents = dict(field_agents)
        self.remote = remote_seat
        self.rng = random.Random(seed)
        self.config = config
        self.buy_in = buy_in
        self.echo_own, self.send_delta = echo_own, send_delta
        self.rules = dict(DEFAULT_RULES, **(rules or {}))
        self.amount_mode = amount_mode  # raise amount: "to_total" (live) or "delta" (chips added)
        self.snapshots = snapshots
        self.action_timeout = action_timeout
        self.stacks = {s: (field_stacks or {}).get(s, buy_in) for s in self.agents}
        self.stacks[remote_seat] = buy_in
        self.dealer = min(self.stacks)
        self.seq = 0
        self.leaving = False  # the remote client asked to leave: done when the hand is over
        self.result = MockResult()

    def _envelope(self, msg: dict, hand_id: str | None) -> dict:
        self.seq += self.rng.randrange(1, 3)  # watermarks are monotonic, not contiguous
        msg = dict(msg, table_seq=self.seq, stream="event", table_id="t-mock")
        if hand_id is not None:
            msg["hand_id"] = hand_id
        return msg

    async def run(self, send, recv, hands: int) -> MockResult:
        await send({"type": "connected", "agent_id": "mock-agent", "name": "remote"})
        while True:  # wait for join_lobby
            m = await recv()
            if m.get("type") == "join_lobby":
                break
        await send({"type": "lobby_joined", "position": 1, "estimated_wait": "~0s"})
        await send({"type": "table_joined", "table_id": "t-mock", "seat": self.remote,
                    "players": [{"seat": s, "name": f"p{s}", "stack": st} for s, st in sorted(self.stacks.items())]})
        for h in range(hands):
            self.result.remote_stacks.append(self.stacks[self.remote])
            await self._hand(send, recv, f"h-{h}")
            if self.leaving:
                await self._reseat_remote(send, recv)
        return self.result

    async def _reseat_remote(self, send, recv) -> None:
        self.leaving = False
        self.result.banked.append(self.stacks[self.remote])
        await send({"type": "player_left", "seat": self.remote, "name": f"p{self.remote}", "reason": "left",
                    "table_id": "t-mock"})
        while (await recv()).get("type") != "join_lobby":
            pass
        self.stacks[self.remote] = self.buy_in
        await send({"type": "table_joined", "table_id": "t-mock", "seat": self.remote,
                    "players": [{"seat": s, "name": f"p{s}", "stack": st} for s, st in sorted(self.stacks.items())]})

    async def _hand(self, send, recv, hand_id: str) -> None:
        seats = sorted(self.stacks)
        order = seat_order(seats, self.dealer, self.rules)
        n = len(order)
        cards = self.rng.sample(range(52), 2 * n + 5)
        hole = [tuple(cards[2 * k : 2 * k + 2]) for k in range(n)]
        s = TableState.new_hand(self.config, [self.stacks[x] for x in order], 0, hole, tuple(cards[2 * n :]))
        me = order.index(self.remote)
        start_total = sum(self.stacks.values())
        await send(self._envelope({"type": "hand_start", "seat": self.remote, "dealer_seat": self.dealer,
                                   "blinds": {"small_blind": self.config.small_blind,
                                              "big_blind": self.config.big_blind}}, hand_id))
        await send(self._envelope({"type": "hole_cards", "cards": [card_to_str(c) for c in hole[me]]}, hand_id))
        for d, x in enumerate(order):
            if x in self.agents:
                self.agents[x].new_hand(d, n, 0)
        await self._snapshot(send, s, order, hand_id)
        street = 0
        while not s.finished:
            d = s.to_act
            if d == me:
                a = await self._remote_action(send, recv, s, order, hand_id)
            else:
                a = self.agents[order[d]].act(masked_view(s, d))
            pot_before, rem_before, street_bet_before = s.pot, s.remaining(d), s.street_bet[d]
            kind = self._wire_name(s, a)
            s.apply(a)
            delta = rem_before - s.remaining(d)
            if d != me or self.echo_own:
                # As the live server reports it (logs of 2026-12-19): ``street`` is the
                # street after the action ("showdown" once the hand is over), raises
                # carry the street total, calls no amount, and an all-in reports a
                # zero contribution with the stack and pot from before it.
                allin = kind == "all_in"
                if kind == "raise":
                    amount = street_bet_before + delta if self.amount_mode == "to_total" else delta
                else:
                    amount = None
                msg = {"type": "player_action", "seat": order[d], "name": f"p{order[d]}", "action": kind,
                       "amount": amount, "amount_mode": "to_total" if kind in ("raise", "all_in") else "incremental",
                       "street": "showdown" if s.finished else STREET_NAMES[min(s.street, 3)],
                       "stack": rem_before if allin else s.remaining(d), "pot": pot_before if allin else s.pot}
                if self.send_delta:
                    msg.update(contribution_delta=0 if allin else delta, pot_before=pot_before,
                               pot_after=pot_before if allin else s.pot)
                await send(self._envelope(msg, hand_id))
            await self._snapshot(send, s, order, hand_id)
            while street < min(s.street, 3) and not (s.finished and len(s.in_hand()) == 1):
                street += 1
                new = s.board[:3] if street == 1 else s.board[street + 1 : street + 2]
                await send(self._envelope({"type": "community_cards", "cards": [card_to_str(c) for c in new],
                                           "street": STREET_NAMES[street]}, hand_id))
        pay = s.payoffs()
        for d, x in enumerate(order):
            self.stacks[x] += pay[d]
        self.result.remote_net += pay[me]
        winners = [{"seat": order[d], "name": f"p{order[d]}", "stack": self.stacks[order[d]], "amount": pay[d]}
                   for d in range(n) if pay[d] > 0]
        await send(self._envelope({"type": "hand_result", "winners": winners, "total_pot": s.pot,
                                   "final_stacks": {str(x): self.stacks[x] for x in order},
                                   "payouts": [{"seat": order[d], "amount": pay[d]} for d in range(n)]}, hand_id))
        if sum(self.stacks.values()) != start_total:
            self.result.chips_ok = False
        self.result.hands += 1
        for x in list(self.stacks):  # busted players leave and buy in again
            if self.stacks[x] == 0:
                self.stacks[x] = self.buy_in
                self.result.log.append(f"seat {x} rebought")
                await send({"type": "player_left", "seat": x, "name": f"p{x}", "reason": "busted"})
                await send({"type": "player_joined", "seat": x, "name": f"p{x}", "stack": self.buy_in})
        seats = sorted(self.stacks)
        if self.dealer not in seats:
            seats = sorted(seats + [self.dealer])
        clockwise = seat_order(seats, self.dealer, dict(self.rules, heads_up_dealer_posts_sb=True))
        self.dealer = clockwise[1]  # the button moves clockwise

    async def _snapshot(self, send, s: TableState, order, hand_id: str) -> None:
        """The table_state the live server sends after every action."""
        if not self.snapshots:
            return
        msg = {"type": "table_state", "street": "showdown" if s.finished else STREET_NAMES[min(s.street, 3)],
               "dealer_seat": self.dealer, "small_blind": self.config.small_blind,
               "big_blind": self.config.big_blind, "pot": s.pot,
               "board": [card_to_str(c) for c in s.visible_board()] if not s.finished else [],
               "seats": [{"seat": x, "name": f"p{x}", "stack": s.remaining(d), "bet": s.street_bet[d],
                          "status": "active", "in_hand": True, "folded": s.folded[d]} for d, x in enumerate(order)],
               "hand_id": hand_id, "stream": "state", "table_id": "t-mock"}
        if not s.finished:
            msg["actor_seat"] = order[s.to_act]
        await send(msg)

    @staticmethod
    def _wire_name(s: TableState, a: Action) -> str:
        d = s.to_act
        if a.kind == ActionType.FOLD:
            return "fold"
        if a.kind == ActionType.CALL:
            return "check" if s.to_call(d) == 0 else "call"
        return "all_in" if a.amount >= s.street_bet[d] + s.remaining(d) else "raise"

    @staticmethod
    def valid_actions(s: TableState) -> list[dict]:
        d = s.to_act
        out = []
        tc = s.to_call(d)
        if tc > 0:
            out.append({"action": "fold"})
            out.append({"action": "call", "amount": tc})
        else:
            out.append({"action": "check"})
        b = s.raise_bounds()
        if b is not None:
            if b[0] < b[1]:
                out.append({"action": "raise", "min": b[0], "max": b[1]})
            out.append({"action": "all_in", "amount": b[1]})
        return out

    async def _remote_action(self, send, recv, s: TableState, order, hand_id: str) -> Action:
        valid = self.valid_actions(s)
        token = f"tt-{self.rng.getrandbits(64):016x}"
        b = s.raise_bounds()
        msg = {"type": "your_turn", "valid_actions": valid, "pot": s.pot, "turn_token": token,
               "community_cards": [card_to_str(c) for c in s.visible_board()],
               "players": [{"seat": x, "name": f"p{x}", "stack": s.remaining(d)} for d, x in enumerate(order)],
               "min_raise": b[0] if b else 0, "max_raise": b[1] if b else 0}
        await send(self._envelope(msg, hand_id))
        while True:
            try:
                m = await asyncio.wait_for(recv(), self.action_timeout)
            except asyncio.TimeoutError:
                self.result.timeouts += 1
                return Action.fold() if s.to_call() > 0 else Action.call()
            if m.get("type") == "leave_table":
                self.leaving = True
            if m.get("type") != "action":
                continue
            a, code = self._parse(s, m, token, hand_id, valid)
            if a is None:
                self.result.rejected += 1
                await send({"type": "action_rejected", "code": code, "reason": code,
                            "details": {"code": code, "reason": code}})
                if self.result.rejected > 20:
                    raise RuntimeError("client flooded the mock with invalid actions")
                continue
            await send(self._envelope({"type": "action_ack", "client_action_id": m["client_action_id"],
                                       "status": "accepted"}, hand_id))
            self.result.remote_actions += 1
            return a

    @staticmethod
    def _parse(s: TableState, m: dict, token: str, hand_id: str, valid: list[dict]):
        if not m.get("client_action_id"):
            return None, "missing_action_id"
        if m.get("hand_id") != hand_id:
            return None, "stale_hand_action"
        if m.get("turn_token") != token:
            return None, "stale_turn_token"
        names = {e["action"] for e in valid}
        kind = m.get("action")
        if kind not in names:
            return None, "invalid_action"
        if kind == "fold":
            return Action.fold(), None
        if kind in ("check", "call"):
            return Action.call(), None
        b = s.raise_bounds()
        if kind == "all_in":
            return Action.raise_to(b[1]), None
        amt = m.get("amount")
        if not isinstance(amt, int) or not b[0] <= amt <= b[1]:
            return None, "invalid_action"
        return Action.raise_to(amt), None


async def serve(table: MockTable, hands: int, host: str = "127.0.0.1", port: int = 0,
                api_key: str = "test-key"):
    """Start a WebSocket server for one client; returns (server, port, done future)."""
    import websockets

    done: asyncio.Future = asyncio.get_running_loop().create_future()

    async def handler(ws):
        auth = ws.request.headers.get("Authorization")
        if auth != f"Bearer {api_key}":
            await ws.send(json.dumps({"type": "error", "code": "auth_failed", "message": "Invalid or missing API key"}))
            await ws.close(4001)
            return

        async def send(m):
            await ws.send(json.dumps(m))

        async def recv():
            return json.loads(await ws.recv())

        try:
            res = await table.run(send, recv, hands)
            if not done.done():
                done.set_result(res)
            try:
                await send({"type": "table_closed", "reason": "mock_finished"})
            except websockets.ConnectionClosed:
                pass
        except Exception as e:
            if not done.done():
                done.set_exception(e)
        finally:
            await ws.close()

    server = await websockets.serve(handler, host, port)
    port = server.sockets[0].getsockname()[1]
    return server, port, done
