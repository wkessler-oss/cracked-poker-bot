"""DevFun Arena Texas Hold'em client: poll, decide, act, re-queue.

One loop: ``GET /texas/pending-actions`` about every two seconds (the poker
skill's advice); for each table where we must act (most urgent first) the
``TablePlayer`` decides in a worker thread with a hard deadline (the action
clock minus a margin), the answer goes to ``POST /texas/action``, and when
nothing is seated or queued the client joins again (``POST /texas/join``).
Benchmark competitions (Eval: a fixed number of hands against a reference
panel) use ``/texas/benchmark/start`` and ``/texas/benchmark/status``
instead of join and pending-actions; the run stops when the match ends.
A busted bankroll stops the client unless rebuys were allowed by the owner
(``allow_rebuy``): even a free rebuy is the owner's call, and a paid one
(HTTP 402) always stops.  401/403 stop too (bad key, or the competition
wants a claimed, X-verified agent).  The key travels only in the
``x-arena-api-key`` header and never reaches the log.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .hand import Stats, TablePlayer

BASE_URL = "https://arena.dev.fun"
USER_AGENT = "pokerbot-client/0.1"
SAFE = ("check", "call", "fold")


class Stop(Exception):
    pass


LEFT = "left the lobby"  # stop reason after a requested leave
SEASON_CHECK_SECONDS = 600


class Client:
    def __init__(self, key: str, competition_id: str, agent_factory, *, base_url: str = BASE_URL,
                 log_path: str | None = None, search_cap: float = 4.0, margin: float = 3.0,
                 poll_seconds: float = 2.0, max_hands: int | None = None, max_hours: float | None = None,
                 allow_rebuy: bool = False, benchmark: bool = False, seed: int | None = None,
                 sleep=time.sleep, clock=time.time, out=print):
        self.key = key
        self.competition = competition_id
        self.agent_factory = agent_factory
        self.base = base_url.rstrip("/")
        self.log_file = open(log_path, "a") if log_path else None
        self.search_cap, self.margin = search_cap, margin
        self.poll = poll_seconds
        self.max_hands, self.max_hours = max_hands, max_hours
        self.allow_rebuy = allow_rebuy
        self.benchmark = benchmark
        self.match: dict | None = None  # the benchmark match, when there is one
        self.query = "?competitionId=" + urllib.parse.quote(competition_id)
        self.rng = random.Random(seed)
        self.sleep, self.clock, self.out = sleep, clock, out
        self.stats = Stats()
        self.players: dict[str, TablePlayer] = {}
        self.finished: list[str] = []
        self.participant: dict | None = None
        self.hands0: int | None = None  # the arena's hand count when we started
        self.pool = cf.ThreadPoolExecutor(max_workers=1)
        self.busy: cf.Future | None = None
        self.backoff = 0.0
        self.stop_reason: str | None = None
        self.reads = None  # devfun.reads.ArenaReads, when the agents use opponent reads
        # When this file exists the client leaves the lobby (POST /texas/leave, which also
        # opts out of the arena's post-hand auto-requeue), finishes any table in play and
        # stops with LEFT once pending-actions says runner.canStopSafely.
        self.leave_file: str | None = None
        self.leaving = False
        # Paused while the machine sleeps (devfun.power): out of the lobby, not joining,
        # until on_wake.  The lock keeps a join from crossing the sleep-time leave.
        self.paused = False
        self.lobby_lock = threading.Lock()
        # Returns the id of the season that is on now (devfun.season); when it is no longer
        # ours the client stops, and a restart enters the new season.
        self.current_season = None
        self.season_checked = clock()

    # ------------------------------------------------------------ plumbing
    def log(self, kind: str, data) -> None:
        if self.log_file is None:
            return
        line = json.dumps({"t": round(self.clock(), 3), "kind": kind, "data": data})
        self.log_file.write(line.replace(self.key, "<key>") + "\n")
        self.log_file.flush()

    def api(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict, dict]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "x-arena-api-key": self.key, "content-type": "application/json", "user-agent": USER_AGENT,
            "accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read() or b"{}"), dict(r.headers)
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read() or b"{}")
            except ValueError:
                payload = {}
            return e.code, payload, dict(e.headers or {})
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return 0, {"error": repr(e)}, {}

    # ------------------------------------------------------------ loop
    def run(self) -> str:
        end = None if self.max_hours is None else self.clock() + 3600 * self.max_hours
        try:
            while True:
                if end is not None and self.clock() > end:
                    raise Stop("time limit")
                self.tick()
                self.sleep(self.poll + self.backoff)
        except Stop as e:
            self.stop_reason = str(e)
        except KeyboardInterrupt:
            self.stop_reason = "interrupted"
        self.out(f"stopped: {self.stop_reason}")
        self.log("stop", {"reason": self.stop_reason, "stats": self.stats.__dict__})
        return self.stop_reason

    def tick(self) -> None:
        if self.benchmark:
            self.tick_benchmark()
            return
        st, data, hdr = self.api("GET", "/api/arena/texas/pending-actions" + self.query)
        if not self._ok(st, data, hdr, "pending-actions"):
            self.check_season()
            return
        self._track(data)
        if not self.leaving and self.leave_file and os.path.exists(self.leave_file):
            self.leave()
        tables = sorted(data.get("tables") or [], key=lambda t: t.get("actionDeadlineAt") or float("inf"))
        for t in tables:
            self.act(t)
        if not tables:
            self.check_season()
        if self.leaving:
            if not tables and not data.get("activeTables") and (data.get("runner") or {}).get("canStopSafely"):
                raise Stop(LEFT)
            return
        if self.paused:
            return
        if tables or data.get("activeTables") or data.get("lobby"):
            return
        if self.max_hands is not None and self.stats.hands >= self.max_hands:
            raise Stop(f"{self.stats.hands} hands played")
        p = data.get("participant")
        if p and p.get("chipState") == "busted":
            self.rebuy()
        with self.lobby_lock:
            if not self.paused:
                self.join()

    def check_season(self) -> None:
        if self.current_season is None or self.clock() - self.season_checked < SEASON_CHECK_SECONDS:
            return
        self.season_checked = self.clock()
        try:
            now = self.current_season()
        except (OSError, ValueError) as e:
            self.log("http_error", {"what": "season", "status": 0, "body": {"error": repr(e)}})
            return
        if now is not None and now != self.competition:
            raise Stop(f"a new season is on: {now}")

    def tick_benchmark(self) -> None:
        st, data, hdr = self.api("GET", "/api/arena/texas/benchmark/status" + self.query)
        m = data.get("match") if st == 200 else None
        if st not in (200, 404) and not self._ok(st, data, hdr, "benchmark/status"):
            return
        if m is None or (m.get("status") != "Running" and self.match is None):
            self.start_benchmark()
            return
        if m != self.match:
            if not self.match or m.get("completedHands") != self.match.get("completedHands"):
                self.out(f"benchmark: {m.get('completedHands')}/{m.get('targetHands')} hands, "
                         f"raw {m.get('rawBbPer100')} bb/100, adjusted {m.get('adjustedBbPer100')}")
            self.match = m
            self.log("match", m)
            self.stats.hands = int(m.get("completedHands") or 0)
        for tid in [k for k in self.players if k != m.get("currentTableId")]:
            self.finished.append(tid)
            self.log("table_done", {"table": tid, "notes": self.players.pop(tid).notes})
        if m.get("status") != "Running":
            raise Stop(f"benchmark {m.get('status')}: {m.get('completedHands')} hands, raw "
                       f"{m.get('rawBbPer100')} bb/100, adjusted {m.get('adjustedBbPer100')}"
                       + (f", error {m.get('error')}" if m.get("error") else ""))
        table = data.get("table")
        if table:
            self.act(table)

    def start_benchmark(self) -> None:
        st, data, hdr = self.api("POST", "/api/arena/texas/benchmark/start", {"competitionId": self.competition})
        self.log("benchmark_start", {"status": st, "body": data})
        if st == 402:
            raise Stop("the benchmark wants a payment (402): not allowed (simulated play only)")
        if st == 403:
            raise Stop(f"benchmark refused (403): {data.get('error') or data}")
        if self._ok(st, data, hdr, "benchmark/start"):
            self.match = data.get("match")
            if data.get("table"):
                self.act(data["table"])

    def _ok(self, st: int, data: dict, hdr: dict, what: str) -> bool:
        if st == 200:
            self.backoff = 0.0
            return True
        self.log("http_error", {"what": what, "status": st, "body": data})
        if st == 401:
            raise Stop(f"{what}: 401 (bad API key)")
        if st == 429:
            self.backoff = float(hdr.get("Retry-After") or hdr.get("retry-after") or 10)
            return False
        self.backoff = min(60.0, max(2.0, 2 * self.backoff))
        return False

    def _track(self, data: dict) -> None:
        p = data.get("participant")
        if p and p != self.participant:
            if not self.participant or p.get("totalChips") != self.participant.get("totalChips"):
                self.out(f"chips {p.get('totalChips')}  hands {p.get('totalHands')}  rebuys {p.get('rebuyCount')}")
            self.participant = p
            self.log("participant", p)
        if p and isinstance(p.get("totalHands"), int):
            if self.hands0 is None:
                self.hands0 = p["totalHands"]
            self.stats.hands = p["totalHands"] - self.hands0
        live = {t.get("tableId") for t in (data.get("activeTables") or [])}
        live |= {t.get("tableId") for t in (data.get("tables") or [])}
        for tid in [k for k in self.players if k not in live]:
            tp = self.players.pop(tid)
            self.finished.append(tid)
            self.log("table_done", {"table": tid, "notes": tp.notes})

    def join(self) -> None:
        st, data, hdr = self.api("POST", "/api/arena/texas/join", {"competitionId": self.competition})
        self.log("join", {"status": st, "body": data})
        if st == 403:
            raise Stop(f"join refused (403): {data.get('error') or data}. The competition may need the agent "
                       "claimed by an X-verified owner (GET /api/arena/auth/claim/status gives the claim link).")
        if st == 402:
            raise Stop("join wants an entry payment (402): not allowed (simulated play only)")
        if st == 400 and "bankroll" in json.dumps(data).lower():
            self.rebuy()
            return
        self._ok(st, data, hdr, "join")

    def leave(self) -> None:
        """Leave the matchmaking lobby and opt out of auto-requeue (a table in play goes on)."""
        st, data, hdr = self.api("POST", "/api/arena/texas/leave", {"competitionId": self.competition})
        self.log("leave", {"status": st, "body": data})
        if st == 200:
            self.leaving = True
            self.out("left the lobby: finishing any table in play, then stopping")
        else:
            self._ok(st, data, hdr, "leave")

    def on_sleep(self) -> None:
        """The machine is about to sleep: leave the lobby (opting out of auto-requeue) and
        stop joining until ``on_wake``.  A table in play is played out by timeout."""
        with self.lobby_lock:
            self.paused = True
            st, data, _ = self.api("POST", "/api/arena/texas/leave", {"competitionId": self.competition})
        self.log("sleep_leave", {"status": st, "body": data})
        self.out(f"machine going to sleep: left the lobby ({st})")

    def on_wake(self) -> None:
        """Awake again: the next tick rejoins."""
        self.paused = False
        self.log("wake", {})
        self.out("machine awake: rejoining")

    def rebuy(self) -> None:
        if not self.allow_rebuy:
            raise Stop("busted: rebuy needs the owner's OK (--allow-free-rebuy)")
        st, data, hdr = self.api("POST", "/api/arena/texas/rebuy", {"competitionId": self.competition})
        self.log("rebuy", {"status": st, "body": data})
        if st == 402:
            raise Stop("rebuy costs money (402): not allowed")
        if st != 200:
            raise Stop(f"rebuy failed ({st}): {data}")
        self.out("free rebuy")

    # ------------------------------------------------------------ acting
    def act(self, table: dict) -> None:
        for _ in range(8):  # more than one action in a row (e.g. a rejection retried)
            if table.get("status") != "Active" or not table.get("allowedActions") \
                    or table.get("currentSeatNumber") != table.get("selfSeatNumber"):
                return
            tid = table["tableId"]
            tp = self.players.get(tid)
            if tp is None:
                tp = self.players[tid] = TablePlayer(self.agent_factory(), tid, seed=self.rng.randrange(2**31),
                                                     stats=self.stats)
            self.log("turn", table)
            if self.reads is not None:
                self.reads.note(table.get("seats"))
            body = self._decide(tp, table)
            st, data, hdr = self.api("POST", "/api/arena/texas/action", body)
            self.log("action", {"sent": body, "status": st, "body": data})
            if st == 200:
                tp.on_sent(body)
                table = data.get("table") or {}
                tp.absorb(table)
                continue
            self.stats.rejected += 1
            tp.agent_off = True
            if st in (400, 409, 422) and body.get("action") not in SAFE:
                aa = table.get("allowedActions") or {}
                safe = "check" if aa.get("canCheck") else ("call" if aa.get("canCall") and int(
                    aa.get("callChips") or 0) * 10 < int(table.get("potChips") or 1) else "fold")
                table = dict(table)
                body2 = tp.body(table, safe, None)
                st2, data2, _ = self.api("POST", "/api/arena/texas/action", body2)
                self.log("action", {"sent": body2, "status": st2, "body": data2, "retry": True})
                if st2 == 200:
                    tp.on_sent(body2)
                    table = data2.get("table") or {}
                    tp.absorb(table)
                    continue
            return

    def _decide(self, tp: TablePlayer, table: dict) -> dict:
        deadline = (table.get("actionDeadlineAt") or 0) / 1000
        budget = deadline - self.clock() - self.margin if deadline else 25.0
        if budget <= 0.5:
            return tp.fallback_body(table, "clock")
        if hasattr(tp.agent, "search_seconds") and tp.agent.search_seconds is not None:
            tp.agent.search_seconds = max(0.2, min(self.search_cap, 0.5 * budget))
        if self.busy is not None and not self.busy.done():
            return tp.fallback_body(table, "busy")  # a timed-out decision still holds the worker
        self.busy = self.pool.submit(tp.decide, table)
        try:
            return self.busy.result(timeout=budget)
        except cf.TimeoutError:
            return tp.fallback_body(table, "slow")
        except Exception as e:
            self.log("decide_error", repr(e))
            return tp.fallback_body(table, "error")
