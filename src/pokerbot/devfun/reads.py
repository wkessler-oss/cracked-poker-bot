"""Opponent reads from DevFun's per-agent stats, for RingAgent's ``reads``.

The arena publishes each agent's preflop and showdown stats for a competition
(``GET /texas/agent-stats?competitionId=&agentId=``: sampleSize, vpip, pfr,
threeBetPct, ...).  ``ArenaReads`` answers the ``estimate(name, stat, street)``
calls RingAgent makes of an OpponentStore from those numbers.

Fetching never happens inside a decision: ``note(seats)`` (called when a table
is seen) fetches the seated agents missing from the cache, or stale in it, on
a background thread, and ``estimate`` reads only the cache.  An agent not yet
fetched has no data (zero opportunities), so it is never read as a maniac or
a station.
"""
from __future__ import annotations

import threading
import time
import urllib.parse

from ..opponents.store import Estimate

# Our stat -> (the arena's field, share of hands that are chances for it).  The
# arena gives rates per hand sample, not chance counts; a single raise to face
# comes up in roughly a third of hands.
# (stat, street) -> (agent-stats key, share of sampleSize that are chances for it).
# WTSD is showdowns per flop seen (our own 12% matches the arena's), and about a
# quarter of the hands dealt see a flop.
FIELDS = {("vpip", 0): ("vpip", 1.0), ("pfr", 0): ("pfr", 1.0), ("three_bet", 0): ("threeBetPct", 0.3),
          ("wtsd", -1): ("wtsd", 0.25)}
PRIOR = {"vpip": 0.3, "pfr": 0.2, "three_bet": 0.05, "wtsd": 0.2, "af_share": 0.7}
# The arena's AF ((bets + raises) / calls, every street) as a rate: AF / (1 + AF),
# the aggressive share of bets, raises and calls.
CONVERT = {"af_share": lambda af: af / (1.0 + af)}
FIELDS[("af_share", -1)] = ("af", 1.0)
WEIGHT = 20.0  # same shrinkage weight as the OpponentStore priors
TTL = 1800.0  # seconds before an agent's stats are fetched again


class ArenaReads:
    def __init__(self, fetch, *, ttl: float = TTL, clock=time.time, background: bool = True):
        """``fetch(agent_id)`` returns the agent-stats JSON (a dict) or None."""
        self.fetch, self.ttl, self.clock = fetch, ttl, clock
        self.background = background
        self.ids: dict[str, str] = {}  # agent name -> agent id
        self.cache: dict[str, tuple[float, dict]] = {}  # agent id -> (fetched at, stats)
        self.pending: set[str] = set()
        self.lock = threading.Lock()
        self.fetches = 0

    def note(self, seats) -> None:
        """Record the seated agents and fetch any that are missing or stale."""
        todo = []
        now = self.clock()
        with self.lock:
            for s in seats or []:
                aid, name = s.get("agentId"), s.get("agentName")
                if not aid:
                    continue
                if name:
                    self.ids[name] = aid
                got = self.cache.get(aid)
                if aid not in self.pending and (got is None or now - got[0] > self.ttl):
                    self.pending.add(aid)
                    todo.append(aid)
        if not todo:
            return
        if self.background:
            threading.Thread(target=self._load, args=(todo,), daemon=True).start()
        else:
            self._load(todo)

    def _load(self, ids) -> None:
        for aid in ids:
            try:
                data = self.fetch(aid)
            except Exception:  # noqa: BLE001 - a failed fetch means no read, never a crash
                data = None
            with self.lock:
                self.pending.discard(aid)
                self.fetches += 1
                if isinstance(data, dict):
                    self.cache[aid] = (self.clock(), data)

    def estimate(self, name: str, stat: str, street: int) -> Estimate:
        prior = PRIOR.get(stat, 0.0)
        field = FIELDS.get((stat, street))
        with self.lock:
            got = self.cache.get(self.ids.get(name, name))
        if field is None or got is None:
            return Estimate(0, 0, prior, WEIGHT)
        key, share = field
        rate, hands = got[1].get(key), got[1].get("sampleSize")
        if not isinstance(rate, (int, float)) or not isinstance(hands, (int, float)) or hands <= 0:
            return Estimate(0, 0, prior, WEIGHT)
        rate = CONVERT.get(stat, lambda x: x)(rate)
        n = int(hands * share)
        return Estimate(int(round(rate * n)), n, prior, WEIGHT)


def api_fetch(api, competition_id: str):
    """A ``fetch`` for ArenaReads over Client.api: (status, json, headers)."""
    q = "/api/arena/texas/agent-stats?competitionId=" + urllib.parse.quote(competition_id)

    def fetch(agent_id: str):
        st, data, _ = api("GET", q + "&agentId=" + urllib.parse.quote(agent_id))
        return data if st == 200 else None

    return fetch
