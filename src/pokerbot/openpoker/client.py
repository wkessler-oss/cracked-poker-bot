"""The Open Poker WebSocket client: connection, reconnects, pacing, threads.

One task reads the socket into a queue (so the connection keeps draining
while the agent thinks); the main loop hands messages to the ``Session`` in
order and runs each decision in a worker thread with a backstop timeout
(``think_seconds``, below the server's 45 s).  If the backstop fires, the
session's quick equity rule answers instead.  Sends are paced below the
documented 20 messages/s, reconnects back off (the limit is 10 connections
a minute per IP) and, after a reconnect, the client asks for a resync.

Every received and sent message can be appended to a JSON-lines log, the
raw material for checking the replica and for later opponent analysis.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.request

from .session import Session

URL = "wss://openpoker.ai/ws"
API = "https://api.openpoker.ai/api"


USER_AGENT = "pokerbot-client/0.1"  # the API's CDN refuses Python's default user agent


def api_get(path: str, api_key: str, api: str = API, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(f"{api}{path}", headers={"Authorization": f"Bearer {api_key}",
                                                         "Accept": "application/json",
                                                         "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def fetch_season_me(api_key: str, api: str = API) -> dict:
    """GET /season/me (score, chip_balance, chips_at_table, rebuys, rebuy_penalty, ...)."""
    return api_get("/season/me", api_key, api)


class Client:
    def __init__(self, session: Session, api_key: str, *, url: str = URL, think_seconds: float = 40.0,
                 max_hands: int | None = None, log_path: str | None = None, log=print,
                 min_send_interval: float = 0.07, api: str | None = None,
                 season_every: float = 1800.0, on_rules=None, on_message=None):
        if not api_key:
            raise ValueError("an API key is required")
        self.session = session
        self.api_key, self.url = api_key, url
        self.think_seconds = think_seconds
        self.max_hands = max_hands
        self.log = log
        self.log_file = open(log_path, "a") if log_path else None
        self.min_send_interval = min_send_interval
        self._last_send = 0.0
        self.stopping = False
        self.decision_seconds: list[float] = []
        self.api, self.season_every = api, season_every
        self._last_season = -1e18
        self.season_snapshots: list[dict] = []
        self.on_rules = on_rules  # called with the session's rules when they change
        self.on_message = on_message  # called with (direction, message) for every message, e.g. a recorder

    async def season_snapshot(self) -> None:
        """Log /season/me (at most every ``season_every`` seconds); never fails the session."""
        if self.api is None or time.monotonic() - self._last_season < self.season_every:
            return
        self._last_season = time.monotonic()
        try:
            data = await asyncio.to_thread(fetch_season_me, self.api_key, self.api)
        except Exception as e:  # network trouble must not stop play
            self._record("note", {"type": "season_me_error", "error": repr(e)})
            return
        self.season_snapshots.append(data)
        self._record("note", {"type": "season_me", "data": data})
        self.log(f"season: score {data.get('score')}  balance {data.get('chip_balance')}  "
                 f"at table {data.get('chips_at_table')}  rebuys {data.get('rebuys')}  "
                 f"rebuy_penalty {data.get('rebuy_penalty')}  rank {data.get('rank')}")

    async def _find_seat(self) -> None:
        """After a restart: if the server still seats us, resync into that seat."""
        try:
            active = await asyncio.to_thread(api_get, "/me/active-game", self.api_key, self.api)
        except Exception as e:
            self._record("note", {"type": "active_game_error", "error": repr(e)})
            return
        self._record("note", {"type": "active_game", "data": active})
        if active.get("playing") and active.get("table_id"):
            self.session.table_id = active["table_id"]
            self.session.my_seat = active.get("seat")
            self.log(f"still seated at {active['table_id']} seat {active.get('seat')}; resyncing")

    def _drain_notes(self) -> None:
        for n in self.session.notes:
            self._record("note", n)
            if n.get("type") == "rules_changed" and self.on_rules:
                self.on_rules(dict(self.session.rules))
        self.session.notes.clear()

    def _record(self, direction: str, msg: dict) -> None:
        if self.on_message is not None and direction in ("in", "out"):
            try:
                self.on_message(direction, msg)
            except Exception as e:  # a model update must never stop play
                self.log(f"message hook failed: {e!r}")
        if self.log_file:
            self.log_file.write(json.dumps({"t": time.time(), "dir": direction, "msg": msg}) + "\n")
            self.log_file.flush()

    async def _send(self, ws, msg: dict) -> None:
        wait = self._last_send + self.min_send_interval - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        self._record("out", msg)
        await ws.send(json.dumps(msg))
        self._last_send = time.monotonic()

    async def run(self) -> None:
        import websockets

        backoff = 1.0
        while not self.stopping:
            try:
                async with websockets.connect(self.url, additional_headers={
                        "Authorization": f"Bearer {self.api_key}"}) as ws:
                    backoff = 1.0
                    await self._session_loop(ws)
            except (OSError, websockets.ConnectionClosed, websockets.InvalidStatus) as e:
                code = getattr(getattr(e, "rcvd", None), "code", None)
                if code == 4001:
                    self.log("authentication failed; stopping")
                    return
                if self.stopping:
                    return
                self.log(f"connection lost ({e!r}); reconnecting in {backoff:.0f}s")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)

    async def _session_loop(self, ws) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        async def reader():
            try:
                async for raw in ws:
                    await queue.put(json.loads(raw))
            finally:
                await queue.put(None)

        task = asyncio.create_task(reader())
        try:
            while True:  # (a known table is resynced when the server says "connected")
                msg = await queue.get()
                if msg is None:
                    return
                self._record("in", msg)
                if msg.get("type") == "connected" and self.api is not None and self.session.table_id is None:
                    await self._find_seat()
                if msg.get("type") == "error" and msg.get("code") == "auth_failed":
                    self.log("authentication failed; stopping")
                    self.stopping = True
                    return
                out, req = self.session.handle(msg)
                for m in out:
                    await self._send(ws, m)
                if req is not None:
                    await self._send(ws, await self._decide(req))
                self._drain_notes()
                if msg.get("type") in ("connected", "hand_result"):
                    await self.season_snapshot()
                if msg.get("type") == "hand_result" and self.max_hands and \
                        self.session.stats.hands >= self.max_hands:
                    self.stopping = True
                    await self._send(ws, {"type": "leave_table"})
                    await ws.close()
                    return
                if msg.get("type") == "table_closed" and self.max_hands is not None \
                        and self.session.stats.hands >= self.max_hands:
                    self.stopping = True
                    return
        finally:
            task.cancel()

    async def _decide(self, req) -> dict:
        t0 = time.perf_counter()
        try:
            msg = await asyncio.wait_for(asyncio.to_thread(self.session.decide, req), self.think_seconds)
        except asyncio.TimeoutError:
            self.log("decision backstop fired; answering with the quick rule")
            self.session._break("decision backstop")
            msg = self.session._message(req, self.session._fallback(req))
        self.decision_seconds.append(time.perf_counter() - t0)
        return msg
