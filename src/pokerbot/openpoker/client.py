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

from .session import Session

URL = "wss://openpoker.ai/ws"


class Client:
    def __init__(self, session: Session, api_key: str, *, url: str = URL, think_seconds: float = 40.0,
                 max_hands: int | None = None, log_path: str | None = None, log=print,
                 min_send_interval: float = 0.07):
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

    def _record(self, direction: str, msg: dict) -> None:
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
            resync = self.session.resync()
            if resync is not None:
                await self._send(ws, resync)
            while True:
                msg = await queue.get()
                if msg is None:
                    return
                self._record("in", msg)
                if msg.get("type") == "error" and msg.get("code") == "auth_failed":
                    self.log("authentication failed; stopping")
                    self.stopping = True
                    return
                out, req = self.session.handle(msg)
                for m in out:
                    await self._send(ws, m)
                if req is not None:
                    await self._send(ws, await self._decide(req))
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
