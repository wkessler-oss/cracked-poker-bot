"""The Chipzen external-API client: lobby, match sockets, pacing, threads.

Two kinds of WebSocket (chipzen-sdk ``EXTERNAL-API-BOT-PROTOCOL.md``):

* the **lobby**, ``/ws/external/bot/{bot_id}``, held open the whole time: it
  authenticates with the ``cz_extbot_`` token, answers pings and delivers a
  ``matched`` frame for every match the platform routes to the bot (the
  rated queue, challenges, house-bot games, tournaments, season fixtures);
* one **match** socket per match, ``gateway_ws_url`` from ``matched``, with
  the token in ``Sec-WebSocket-Protocol`` (never in a URL or a log).  Its
  frames go to a ``MatchPlayer``; decisions run in a worker thread with a
  backstop a little under the turn clock, after which the quick equity rule
  answers.  A dropped match socket is re-dialled (the executor re-sends the
  pending turn); a restart gets the match back as a ``matched`` with
  ``resume: true``.

Optional, with the token's own HTTP rights: join the rated matchmaking queue
whenever the bot is idle (``queue``), or start unrated house-bot games
(``house_games``).  Refusals for the daily allowance or quotas are honoured:
the client waits for the reset the server names instead of retrying.

Every frame in and out can be appended to a JSON-lines log; the token is
replaced by ``<token>`` before anything is written.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from .match import MatchPlayer

BASE_URL = "wss://chipzen.ai"
USER_AGENT = "pokerbot-client/0.1"  # the edge refuses requests without one (and urllib's default)


class Refused(Exception):
    def __init__(self, status: int, code: str | None, message: str, wait: float | None):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message, self.wait = status, code, message, wait


def http_base(base_url: str) -> str:
    return base_url.replace("wss://", "https://").replace("ws://", "http://").rstrip("/")


def api_call(base_url: str, token: str, method: str, path: str, body: dict | None = None,
             timeout: float = 15.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{http_base(base_url)}/api/external-api{path}", data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT,
                                          "Accept": "application/json", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode() or "{}")
        except ValueError:
            err = {}
        raise Refused(e.code, err.get("error_code"), str(err.get("message", e.reason)),
                      refusal_wait(e.code, err, e.headers)) from None


def refusal_wait(status: int, err: dict, headers) -> float | None:
    """Seconds to wait before trying again, from a refusal; None if no wait is named."""
    code = err.get("error_code")
    if code == "CHALLENGE_QUOTA_EXCEEDED" and headers is not None:
        try:
            return float(headers.get("X-Chipzen-Quota-Reset-After"))
        except (TypeError, ValueError):
            pass
    m = re.search(r"resets at (\S+?);?$|resets at (\S+)", str(err.get("message", "")))
    if m:
        try:
            when = datetime.fromisoformat((m.group(1) or m.group(2)).rstrip(".;"))
            return max(60.0, (when - datetime.now(timezone.utc)).total_seconds())
        except ValueError:
            pass
    if code in ("CONCURRENT_MATCH_CAP", "TOKEN_AT_CONCURRENT_MATCH_CAP"):
        return 120.0
    return None


class Client:
    def __init__(self, token: str, bot_id: str, agent_factory, *, base_url: str = BASE_URL,
                 log_path: str | None = None, log=print, queue: bool = False, house_games: int = 0,
                 max_matches: int | None = None, search_cap: float = 4.0, backstop_margin: float = 1.2,
                 max_hours: float | None = None, seed: int = 0):
        if not token or not bot_id:
            raise ValueError("a cz_extbot_ token and the bot id are required")
        self.token, self.bot_id, self.base_url = token, bot_id, base_url.rstrip("/")
        self.agent_factory = agent_factory
        self.log = log
        self.log_file = open(log_path, "a") if log_path else None
        self.queue, self.house_games = queue, house_games
        self.max_matches, self.max_hours = max_matches, max_hours
        self.search_cap, self.backstop_margin = search_cap, backstop_margin
        self.seed = seed
        self.stopping = False
        self.started = time.monotonic()
        self.active: dict[str, asyncio.Task] = {}  # match id -> task
        self.players: dict[str, MatchPlayer] = {}
        self.results: list[dict] = []  # our row of each finished match, plus the match id
        self.decision_seconds: list[float] = []
        self.queued = False
        self.pause_until = 0.0  # monotonic time before which no queue/challenge request is made
        self.house_started = 0

    # ------------------------------------------------------------ logging
    def _record(self, direction: str, msg: dict) -> None:
        if self.log_file:
            line = json.dumps({"t": time.time(), "dir": direction, "msg": msg})
            self.log_file.write(line.replace(self.token, "<token>") + "\n")
            self.log_file.flush()

    async def _send(self, ws, msg: dict, shown: dict | None = None) -> None:
        self._record("out", shown or msg)
        await ws.send(json.dumps(msg))

    def _done(self) -> bool:
        if self.max_matches is not None and len(self.results) >= self.max_matches:
            return True
        return self.max_hours is not None and time.monotonic() - self.started > self.max_hours * 3600

    # ------------------------------------------------------------ lobby
    async def run(self) -> None:
        import websockets

        url = f"{self.base_url}/ws/external/bot/{self.bot_id}"
        backoff = 2.0
        while not self.stopping:
            try:
                async with websockets.connect(url, user_agent_header=USER_AGENT, max_size=2**24) as ws:
                    backoff = 2.0
                    await self._lobby(ws)
            except websockets.InvalidStatus as e:
                code = e.response.status_code
                if code in (401, 403):
                    self.log(f"lobby refused with HTTP {code} (bad token or bot id, or the user agent); stopping")
                    self.stopping = True
                    break
                self.log(f"lobby refused with HTTP {code}; retrying in {backoff:.0f}s")
            except websockets.ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd else None
                if code in (4001, 4002):
                    self.log(f"lobby closed {code} (auth failed or token revoked); stopping")
                    self.stopping = True
                    break
                if self.stopping:
                    break
                self.log(f"lobby closed ({code}); reconnecting in {backoff:.0f}s")
            except OSError as e:
                self.log(f"lobby connection failed ({e!r}); retrying in {backoff:.0f}s")
            if self.stopping:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 120.0)
        if self.active:  # let running matches finish
            await asyncio.gather(*self.active.values(), return_exceptions=True)
        if self.queued:
            await self._api_quiet("POST", "/matchmaking/leave")

    async def _lobby(self, ws) -> None:
        await self._send(ws, {"type": "authenticate", "token": self.token},
                         {"type": "authenticate", "token": "<token>"})
        ticker = None  # starts once the server's hello says we are registered as online
        try:
            async for raw in ws:
                msg = _loads(raw)
                t = msg.get("type")
                if t != "ping":
                    self._record("in", msg)
                if t == "ping":
                    await ws.send(json.dumps({"type": "pong"}))
                elif t == "hello":
                    self.log("lobby: connected")
                    if ticker is None:
                        ticker = asyncio.create_task(self._ticker(ws))
                    await self._send(ws, {"type": "hello", "client_name": "pokerbot", "client_version": "0.1",
                                          "capabilities": []})
                elif t == "matched":
                    mid = msg.get("match_id")
                    if mid and mid not in self.active:
                        self.queued = False
                        self.log(f"matched: {mid} rated={msg.get('rated')} resume={msg.get('resume', False)}")
                        self.active[mid] = asyncio.create_task(self._match(msg))
                        self.active[mid].add_done_callback(lambda _t, m=mid: self.active.pop(m, None))
                elif t == "evict":
                    self.log("lobby: evicted by a newer connection; stopping")
                    self.stopping = True
                    return
                if self.stopping:
                    return
        finally:
            if ticker is not None:
                ticker.cancel()

    async def _ticker(self, ws) -> None:
        """Between matches: stop when done, otherwise start the next game if asked to."""
        while not self.stopping:
            if self._done() and not self.active:
                self.log("done")
                self.stopping = True
                await ws.close()
                return
            if not self.active and not self._done() and time.monotonic() >= self.pause_until:
                if self.house_started < self.house_games:
                    await self._house_game()
                elif self.queue:
                    await self._queue_step()
            await asyncio.sleep(5 if not self.queued else 30)

    async def _api(self, method: str, path: str, body: dict | None = None) -> dict:
        self._record("out", {"type": "http", "method": method, "path": path, "body": body})
        res = await asyncio.to_thread(api_call, self.base_url, self.token, method, path, body)
        self._record("in", {"type": "http", "path": path, "response": res})
        return res

    async def _api_quiet(self, method: str, path: str) -> None:
        try:
            await self._api(method, path, None if method == "GET" else {})
        except Exception as e:
            self._record("note", {"type": "http_error", "path": path, "error": repr(e)})

    def _refused(self, e: Refused, what: str) -> None:
        self._record("in", {"type": "http_refused", "what": what, "status": e.status, "code": e.code,
                            "message": e.message})
        wait = e.wait if e.wait is not None else 300.0
        if e.code == "BOT_PAUSED" or e.status in (401, 403):
            self.log(f"{what} refused ({e}); not retrying")
            self.queue, self.house_games = False, 0
            return
        self.pause_until = time.monotonic() + wait
        self.log(f"{what} refused ({e}); next try in {wait / 60:.0f} min")

    async def _house_game(self) -> None:
        try:
            res = await self._api("POST", "/challenges/house-bot", {})
            self.house_started += 1
            self.log(f"house-bot game requested vs {res.get('opponent')} ({res.get('status')})")
            self.pause_until = time.monotonic() + 90  # dispatch can take a minute on a cold pool
        except Refused as e:
            self._refused(e, "house-bot game")
        except OSError as e:
            self.log(f"house-bot request failed ({e!r})")
            self.pause_until = time.monotonic() + 60

    async def _queue_step(self) -> None:
        try:
            if self.queued:
                st = await self._api("GET", "/matchmaking/status")
                if st.get("status") in ("queued", "matched"):
                    return
                self.queued = False
            if self.active:  # a match arrived while we waited on the status
                return
            res = await self._api("POST", "/matchmaking/join", {})
            self.queued = res.get("status") in ("queued", "matched")
            self.log(f"rated queue: {res.get('status')} position {res.get('position')}")
        except Refused as e:
            self.queued = False
            self._refused(e, "rated queue")
        except OSError as e:
            self.log(f"queue request failed ({e!r})")
            self.pause_until = time.monotonic() + 60

    # ------------------------------------------------------------ one match
    async def _match(self, matched: dict) -> None:
        import websockets

        mid = matched["match_id"]
        path = matched.get("gateway_ws_url") or ""
        url = path if path.startswith(("ws://", "wss://")) else f"{self.base_url}{path}"
        player = self.players.get(mid)
        if player is None:
            agent = self.agent_factory()
            player = MatchPlayer(agent, mid, seed=self.seed + len(self.players), log=self.log)
            self.players[mid] = player
        clock = matched.get("decision_timeout_ms")
        redials = 0
        while player.end is None:
            try:
                async with websockets.connect(url, user_agent_header=USER_AGENT, max_size=2**24,
                                              subprotocols=["chipzen-bot-token", self.token]) as ws:
                    await self._match_loop(ws, player, clock)
            except websockets.InvalidStatus as e:
                self.log(f"match {mid}: gateway refused (HTTP {e.response.status_code}); giving up")
                break
            except websockets.ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd else None
                if code in (4005, 4001, 4009, 4011):
                    self.log(f"match {mid}: closed {code}; giving up")
                    break
            except OSError as e:
                self.log(f"match {mid}: connection failed ({e!r})")
            if player.end is not None:
                break
            redials += 1
            if redials > 3:
                self.log(f"match {mid}: lost after 3 re-dials")
                break
            self.log(f"match {mid}: socket dropped; re-dialling ({redials}/3)")
            await asyncio.sleep(1.0)
        self._finish(mid, player)

    async def _match_loop(self, ws, player: MatchPlayer, clock: int | None) -> None:
        mid = player.match_id
        await self._send(ws, {"type": "authenticate", "match_id": mid, "token": ""})
        hello = _loads(await asyncio.wait_for(ws.recv(), 30))
        self._record("in", hello)
        await self._send(ws, {"type": "hello", "match_id": mid, "supported_versions": ["1.0"],
                              "client_name": "pokerbot", "client_version": "0.1"})
        busy: asyncio.Future | None = None  # a decision still running after its backstop
        async for raw in ws:
            msg = _loads(raw)
            if msg.get("type") != "ping":
                self._record("in", msg)
            out, turn = player.handle(msg)
            for m in out:
                await self._send(ws, m)
                player.on_sent(m)
            if turn is not None:
                frame, busy = await self._decide(player, turn, clock, busy)
                await self._send(ws, frame)
                player.on_sent(frame)
            self._drain(player)
            if player.end is not None:
                return

    async def _decide(self, player: MatchPlayer, turn, clock: int | None, busy):
        ms = turn.timeout_ms or clock or player.turn_timeout_ms or 5000
        budget = max(0.5, ms / 1000 - self.backstop_margin)
        agent = player.agent
        if hasattr(agent, "search_seconds"):
            agent.search_seconds = min(self.search_cap, max(0.5, 0.5 * budget))
            agent.time_margin = max(0.05, 0.05 * agent.search_seconds)
        t0 = time.perf_counter()
        if busy is not None and not busy.done():
            player.new_turn(turn.state.get("hand_number"))
            frame = player.fallback_frame(turn, "agent still busy")
        else:
            fut = asyncio.ensure_future(asyncio.to_thread(player.decide, turn))
            try:
                frame = await asyncio.wait_for(asyncio.shield(fut), budget)
                busy = None
            except asyncio.TimeoutError:
                self.log(f"match {player.match_id}: decision backstop fired; quick rule answers")
                frame = player.fallback_frame(turn, "backstop")
                busy = fut
        self.decision_seconds.append(time.perf_counter() - t0)
        return frame, busy

    def _drain(self, player: MatchPlayer) -> None:
        for n in player.notes:
            if n.get("type") != "decision":
                self._record("note", {**n, "match_id": player.match_id})
        player.notes.clear()

    def _finish(self, mid: str, player: MatchPlayer) -> None:
        end = player.end or {}
        me = player.my_seat
        row = next((r for r in end.get("results", []) if r.get("seat") == me), {})
        opp = next((r.get("name") for r in end.get("results", []) if r.get("seat") != me), None)
        place = next((f.get("place") for f in end.get("finishing_order", []) if f.get("seat") == me), None)
        st = player.stats
        res = {"match_id": mid, "opponent": opp, "place": place, "net_chips": row.get("net_chips"),
               "hands": end.get("total_hands_played", st.hands), "status": end.get("terminal_status"),
               "agent_decisions": st.agent_decisions, "fallback_decisions": st.fallback_decisions,
               "fallback_reasons": dict(st.reasons), "rejected": st.rejected, "timeouts": st.timeouts}
        self.results.append(res)
        self._record("note", {"type": "match_result", **res})
        verdict = {1: "won", 2: "lost"}.get(place, "ended")
        self.log(f"match {mid}: {verdict} vs {opp} in {res['hands']} hands ({row.get('net_chips')} chips); "
                 f"agent {st.agent_decisions}, fallback {st.fallback_decisions} {dict(st.reasons)}")
        self.players.pop(mid, None)


def _loads(raw) -> dict:
    if isinstance(raw, bytes):
        raw = raw.decode()
    try:
        msg = json.loads(raw)
    except ValueError:
        return {}
    return msg if isinstance(msg, dict) else {}
