"""A local stand-in for Chipzen's external-API endpoints, for tests and dry runs.

It speaks the documented wire format (chipzen-sdk ``EXTERNAL-API-BOT-PROTOCOL.md``
and the poker Layer 2 spec): a lobby socket at ``/ws/external/bot/{bot_id}``
that authenticates with a ``cz_extbot_`` token, sends ``hello`` and then one
``matched`` per match; and a match socket at
``/ws/external/match/{match_id}/{participant_id}`` that takes the token in
``Sec-WebSocket-Protocol``, runs the Layer 1 handshake and plays a heads-up
elimination match against a local ``TableAgent`` on the ring engine.

``drop_at_turn`` closes the match socket once, at that turn request, to
exercise the client's re-dial; the turn is sent again on the new socket, as
the real executor does.  Nothing here touches the network beyond localhost.
"""
from __future__ import annotations

import asyncio
import json
import random
import uuid
from dataclasses import dataclass, field

from ..cards import card_to_str
from ..game import Action, ActionType
from ..multiway.arena import TableAgent, masked_view
from ..multiway.table import TableConfig, TableState

PHASE_NAMES = ("preflop", "flop", "turn", "river")
TOKEN = "cz_extbot_" + "m" * 32  # the mock's token (not a secret)


@dataclass
class MockResult:
    matches: list[dict] = field(default_factory=list)  # each match_end frame
    remote_net: int = 0  # chips the remote bot won over all matches
    hands: int = 0
    rejected: int = 0
    timeouts: int = 0
    redials: int = 0


class MockChipzen:
    def __init__(self, opponent: TableAgent, *, matches: int = 1, starting_stack: int = 10_000,
                 blinds: tuple[int, int] = (50, 100), level_hands: int = 20, seed: int = 0, hand_cap: int = 200,
                 turn_timeout_ms: int = 5000, drop_at_turn: int | None = None, bot_id: str = "bot-1"):
        self.opponent = opponent
        self.n_matches, self.stack, self.blinds = matches, starting_stack, blinds
        self.level_hands = level_hands  # blinds rise every this many hands (0: never)
        self.rng = random.Random(seed)
        self.hand_cap, self.turn_timeout_ms = hand_cap, turn_timeout_ms
        self.drop_at_turn = drop_at_turn
        self.bot_id = bot_id
        self.result = MockResult()
        self.sockets: dict[str, asyncio.Queue] = {}  # match id -> queue of new match sockets
        self.done = asyncio.Event()

    def level(self, hand: int) -> TableConfig:
        """Blinds for a hand: Chipzen raises them every 20 hands (seen live: 50/100,
        75/150, 100/200, 150/300, ...); later levels here continue the same steps."""
        steps = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
        k = 0 if not self.level_hands else min((hand - 1) // self.level_hands, len(steps) - 1)
        sb, bb = self.blinds
        return TableConfig(int(sb * steps[k]), int(bb * steps[k]))

    # ------------------------------------------------------------ routing
    async def handler(self, ws) -> None:
        path = ws.request.path
        parts = path.strip("/").split("/")
        if parts[:3] == ["ws", "external", "bot"] and len(parts) == 4:
            await self._lobby(ws, parts[3])
        elif parts[:3] == ["ws", "external", "match"] and len(parts) == 5:
            await self._match_socket(ws, parts[3])
        else:
            await ws.close(4002, "unknown path")

    async def _lobby(self, ws, bot_id: str) -> None:
        first = json.loads(await ws.recv())
        if first.get("type") != "authenticate" or first.get("token") != TOKEN or bot_id != self.bot_id:
            await ws.close(4001, "auth failed")
            return
        await ws.send(json.dumps({"type": "hello", "match_id": bot_id, "seq": 1, "endpoint": "lobby",
                                  "supported_versions": ["1.0"], "selected_version": "1.0"}))
        await ws.send(json.dumps({"type": "ping"}))
        pong = json.loads(await ws.recv())
        if pong.get("type") == "hello":  # the optional client hello
            pong = json.loads(await ws.recv())
        if pong.get("type") != "pong":
            await ws.close(4000, "heartbeat failed")
            return
        for _ in range(self.n_matches):
            mid, pid = str(uuid.UUID(int=self.rng.getrandbits(128))), "p_" + uuid.UUID(
                int=self.rng.getrandbits(128)).hex[:12]
            self.sockets[mid] = asyncio.Queue()
            await ws.send(json.dumps({"type": "matched", "match_id": mid, "participant_id": pid,
                                      "gateway_ws_url": f"/ws/external/match/{mid}/{pid}", "rated": False}))
            await self._play(mid)
        self.done.set()
        await ws.wait_closed()

    async def _match_socket(self, ws, mid: str) -> None:
        if mid not in self.sockets or ws.request.headers.get("Sec-WebSocket-Protocol", "").split(", ") != [
                "chipzen-bot-token", TOKEN]:
            await ws.close(4001, "auth failed")
            return
        first = json.loads(await ws.recv())
        if first.get("type") != "authenticate":
            await ws.close(4001, "expected authenticate")
            return
        await ws.send(json.dumps({"type": "hello", "match_id": mid, "seq": 1, "supported_versions": ["1.0"],
                                  "selected_version": "1.0", "game_type": "poker",
                                  "capabilities": ["reconnect"]}))
        hello = json.loads(await asyncio.wait_for(ws.recv(), 5))
        if hello.get("type") != "hello":
            await ws.close(4007, "handshake_timeout")
            return
        closed = asyncio.Event()
        await self.sockets[mid].put((ws, closed))
        await closed.wait()

    # ------------------------------------------------------------ one match
    async def _play(self, mid: str) -> None:
        m = _Match(self, mid)
        await m.run()


class _Match:
    def __init__(self, server: MockChipzen, mid: str):
        self.srv, self.mid = server, mid
        self.me = server.rng.randrange(2)  # the remote bot's seat
        self.ws = None
        self.closed: asyncio.Event | None = None
        self.turns = 0
        self.dropped = False

    async def _socket(self):
        if self.ws is None:
            self.ws, self.closed = await asyncio.wait_for(self.srv.sockets[self.mid].get(), 30)
        return self.ws

    async def send(self, frame: dict) -> None:
        frame = {"match_id": self.mid, **frame}
        try:
            await (await self._socket()).send(json.dumps(frame))
        except Exception:
            self._lost()

    def _lost(self) -> None:
        if self.closed is not None:
            self.closed.set()
        self.ws, self.closed = None, None

    async def ask(self, frame: dict, resend: bool = True) -> dict:
        """Send a turn request (unless ``resend`` is off: after an ``action_rejected``
        the server only waits) and return the bot's answer; re-sent after a re-dial."""
        if resend:
            self.turns += 1
        while True:
            ws = await self._socket()
            if resend and self.srv.drop_at_turn == self.turns and not self.dropped:
                self.dropped = True
                self.srv.result.redials += 1
                await ws.close()
                self._lost()
                continue
            try:
                if resend:
                    await ws.send(json.dumps({"match_id": self.mid, **frame}))
                resend = True  # after a re-dial the request is sent again
                while True:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), frame["timeout_ms"] / 1000 + 5))
                    if msg.get("type") == "turn_action" and msg.get("request_id") == frame["request_id"]:
                        return msg
            except asyncio.TimeoutError:
                return {"action": "timeout"}
            except Exception:
                self._lost()

    async def run(self) -> None:
        srv = self.srv
        rng = srv.rng
        sb, bb = srv.blinds
        stacks = [srv.stack, srv.stack]
        names = {self.me: "remote", 1 - self.me: getattr(srv.opponent, "name", "house")}
        await self.send({"type": "match_start", "seats": [
            {"seat": s, "display_name": names[s], "participant_id": f"p{s}", "is_self": s == self.me}
            for s in (0, 1)], "game_config": {"variant": "nlhe", "starting_stack": srv.stack, "small_blind": sb,
                                              "big_blind": bb, "ante": 0, "num_players": 2},
            "turn_timeout_ms": srv.turn_timeout_ms, "your_seat": self.me})
        dealer = rng.randrange(2)
        hand = 0
        while min(stacks) > 0 and hand < srv.hand_cap:
            hand += 1
            await self._hand(hand, dealer, stacks, srv.level(hand))
            dealer = 1 - dealer
        srv.result.hands += hand
        srv.result.remote_net += stacks[self.me] - srv.stack
        order = sorted((0, 1), key=lambda s: -stacks[s])
        end = {"type": "match_end", "reason": "complete", "mode": "elimination", "total_hands_played": hand,
               "terminal_status": "completed",
               "results": [{"seat": s, "name": names[s], "net_chips": stacks[s] - srv.stack,
                            "final_stack": stacks[s]} for s in (0, 1)],
               "finishing_order": [{"place": i + 1, "seat": s, "name": names[s]} for i, s in enumerate(order)]}
        srv.result.matches.append(end)
        await self.send(end)
        if self.ws is not None:
            await self.ws.close()
        self._lost()

    async def _hand(self, hand: int, dealer: int, stacks: list[int], config: TableConfig) -> None:
        rng = self.srv.rng
        order = [dealer, 1 - dealer]  # dense 0 = the dealer = the small blind
        deck = list(range(52))
        rng.shuffle(deck)
        hole = {order[0]: (deck[0], deck[1]), order[1]: (deck[2], deck[3])}
        board = tuple(deck[4:9])
        s = TableState.new_hand(config, [stacks[x] for x in order], 0, [hole[x] for x in order], board)
        hist = [{"seat": order[0], "action": "post_small_blind", "amount": s.street_bet[0], "phase": "preflop",
                 "is_timeout": False},
                {"seat": order[1], "action": "post_big_blind", "amount": s.street_bet[1], "phase": "preflop",
                 "is_timeout": False}]
        mine = [card_to_str(c) for c in hole[self.me]]
        await self.send({"type": "round_start", "round_number": hand, "state": {
            "hand_number": hand, "dealer_seat": dealer, "your_hole_cards": mine, "pot": s.pot,
            "post_blind_stacks": [stacks[x] - s.committed[order.index(x)] for x in (0, 1)],
            "stacks": list(stacks)}})
        opp_dense = order.index(1 - self.me)
        self.srv.opponent.new_hand(opp_dense, 2, 0)
        street = 0
        while not s.finished:
            d = s.to_act
            seat = order[d]
            if seat == self.me:
                a, timed_out = await self._remote_action(s, order, hand, hist, mine)
            else:
                a, timed_out = self.srv.opponent.act(masked_view(s, d)), False
            amount = {ActionType.FOLD: 0, ActionType.CALL: s.to_call(d)}.get(a.kind, a.amount)
            name = "fold" if a.kind == ActionType.FOLD else (
                "raise" if a.kind == ActionType.RAISE else ("call" if s.to_call(d) > 0 else "check"))
            if name == "check":
                amount = 0
            phase = PHASE_NAMES[s.street]
            s.apply(a)
            hist.append({"seat": seat, "action": name, "amount": amount, "phase": phase, "is_timeout": timed_out})
            await self.send({"type": "turn_result", "seat": seat, "details": {
                "action": name, "amount": amount, "pot": s.pot, "is_timeout": timed_out,
                "stacks": [stacks[x] - s.committed[order.index(x)] for x in (0, 1)]}})
            while street < s.street and not (s.finished and len(s.in_hand()) == 1):
                street += 1
                await self.send({"type": "phase_change", "state": {
                    "phase": PHASE_NAMES[street], "board": [card_to_str(c) for c in board[:(0, 3, 4, 5)[street]]]}})
        won = s.payoffs()
        for i, x in enumerate(order):
            stacks[x] += won[i]
        show = [] if len(s.in_hand()) == 1 else [
            {"seat": order[i], "hole_cards": [card_to_str(c) for c in hole[order[i]]], "hand_rank": "",
             "best_hand": []} for i in s.in_hand()]
        winners = [order[i] for i in range(2) if won[i] > 0] or [order[i] for i in s.in_hand()]
        await self.send({"type": "round_result", "result": {
            "hand_number": hand, "winner_seats": winners, "pot": s.pot, "showdown": show,
            "payouts": [{"seat": order[i], "amount": won[i] + s.committed[i]} for i in range(2)
                        if won[i] + s.committed[i] > 0],
            "action_history": hist, "stacks": list(stacks)}})

    async def _remote_action(self, s: TableState, order, hand, hist, mine) -> tuple[Action, bool]:
        d = s.to_act
        to_call = s.to_call(d)
        b = s.raise_bounds()
        valid = (["fold", "call"] if to_call > 0 else ["check"]) + (["raise"] if b is not None else [])
        hi = s.street_bet[d] + s.remaining(d)
        req = {"type": "turn_request", "seat": order[d], "request_id": f"req_{hand}_{len(hist)}",
               "timeout_ms": self.srv.turn_timeout_ms, "valid_actions": valid, "state": {
                   "hand_number": hand, "phase": PHASE_NAMES[s.street],
                   "board": [card_to_str(c) for c in s.visible_board()], "your_hole_cards": mine,
                   "pot": s.pot, "your_stack": s.remaining(d),
                   "opponent_stacks": [s.remaining(1 - d)], "to_call": s.max_bet() - s.street_bet[d],
                   "min_raise": s.max_bet() + max(s.last_raise_inc, s.config.big_blind),
                   "max_raise": hi, "action_history": list(hist)}}
        resend = True
        for _ in range(5):
            msg = await self.ask(req, resend)
            resend = False
            kind = msg.get("action")
            if kind == "timeout":
                self.srv.result.timeouts += 1
                return (Action.call() if to_call == 0 else Action.fold()), True
            if kind not in valid:
                self.srv.result.rejected += 1
                await self.send({"type": "action_rejected", "request_id": req["request_id"],
                                 "reason": f"{kind} is not legal", "valid_actions": valid, "remaining_ms": 4000})
                continue
            if kind == "fold":
                return Action.fold(), False
            if kind in ("check", "call"):
                return Action.call(), False
            amt = int((msg.get("params") or {}).get("amount", 0))
            return Action.raise_to(min(max(amt, b[0]), b[1])), False
        return (Action.call() if to_call == 0 else Action.fold()), True


async def serve(server: MockChipzen, host: str = "127.0.0.1"):
    """Start the mock; returns (websockets server, base URL)."""
    import websockets

    ws_server = await websockets.serve(server.handler, host, 0,
                                       select_subprotocol=lambda conn, offered: (
                                           "chipzen-bot-token" if "chipzen-bot-token" in offered else None))
    port = ws_server.sockets[0].getsockname()[1]
    return ws_server, f"ws://{host}:{port}"
