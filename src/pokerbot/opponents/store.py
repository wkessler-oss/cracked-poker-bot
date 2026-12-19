"""Persistent opponent models keyed by bot name (SQLite).

Every observed hand (not just the ones we play) updates per-name counts
(``features.py``).  Estimates shrink toward a population prior:

    estimate = (successes + k * m) / (opportunities + k)

where ``m`` is the pooled rate over all opponents (once there are at least
``MIN_POOL`` opportunities, else a default) and ``k`` is the prior's weight
in hands (default 20), so a 20-hand sample moves an estimate only halfway.

Tables:
    opponents(name, first_seen, last_seen, hands)
    hands(hand_id, ts, table_id, n_players, board, record)        raw records, for recomputing
    hand_players(hand_id, name, seat, position, stack, net, shown, line)
    stat_counts(name, stat, street, opportunities, successes)
    bet_sizes(name, street, bucket, count)
    showdowns(hand_id, name, cards, board, line)
    priors(stat, street, mean, weight)

Adding a hand is idempotent (keyed by hand_id).  ``exclude`` names (our own
bots) are never modelled.
"""
from __future__ import annotations

import json
import functools
import sqlite3
import threading
import time
from dataclasses import dataclass

from .features import hand_features


def _locked(method):
    """Serialize a store call: the live bot records hands on its network task
    while the agent reads estimates in a worker thread."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return wrapper

SCHEMA = """
CREATE TABLE IF NOT EXISTS opponents (name TEXT PRIMARY KEY, first_seen REAL, last_seen REAL, hands INTEGER);
CREATE TABLE IF NOT EXISTS hands (hand_id TEXT PRIMARY KEY, ts REAL, table_id TEXT, n_players INTEGER,
                                  board TEXT, record TEXT);
CREATE TABLE IF NOT EXISTS hand_players (hand_id TEXT, name TEXT, seat INTEGER, position TEXT, stack INTEGER,
                                         net INTEGER, shown TEXT, line TEXT, PRIMARY KEY (hand_id, name));
CREATE TABLE IF NOT EXISTS stat_counts (name TEXT, stat TEXT, street INTEGER, opportunities INTEGER,
                                        successes INTEGER, PRIMARY KEY (name, stat, street));
CREATE TABLE IF NOT EXISTS bet_sizes (name TEXT, street INTEGER, bucket TEXT, count INTEGER,
                                      PRIMARY KEY (name, street, bucket));
CREATE TABLE IF NOT EXISTS showdowns (hand_id TEXT, name TEXT, cards TEXT, board TEXT, line TEXT,
                                      PRIMARY KEY (hand_id, name));
CREATE TABLE IF NOT EXISTS priors (stat TEXT, street INTEGER, mean REAL, weight REAL, PRIMARY KEY (stat, street));
"""

# Rates to shrink toward before the population has enough data (rough
# six-max figures for a mixed, fairly loose field; replaced by pooled rates).
DEFAULT_PRIOR = {
    ("vpip", 0): 0.30, ("pfr", 0): 0.18, ("open_limp", 0): 0.08, ("open_raise", 0): 0.22,
    ("three_bet", 0): 0.08, ("fold_to_three_bet", 0): 0.50, ("fold_to_steal", 0): 0.60,
    ("cbet", 1): 0.55, ("cbet", 2): 0.45, ("cbet", 3): 0.40,
    ("fold_to_cbet", 1): 0.45, ("fold_to_cbet", 2): 0.45, ("fold_to_cbet", 3): 0.45,
    ("aggression", 1): 0.30, ("aggression", 2): 0.28, ("aggression", 3): 0.25,
    ("wtsd", -1): 0.30, ("wsd", -1): 0.50,
    ("pf_unopened_call", 0): 0.08, ("pf_unopened_raise", 0): 0.22,
    ("pf_limped_call", 0): 0.30, ("pf_limped_raise", 0): 0.10,
    ("pf_raised_call", 0): 0.15, ("pf_raised_raise", 0): 0.07,
    ("pf_reraised_call", 0): 0.30, ("pf_reraised_raise", 0): 0.12,
}
PRIOR_WEIGHT = 20.0
MIN_POOL = 200


@dataclass
class Estimate:
    successes: int
    opportunities: int
    prior: float
    weight: float

    @property
    def raw(self) -> float | None:
        return self.successes / self.opportunities if self.opportunities else None

    @property
    def value(self) -> float:
        return (self.successes + self.weight * self.prior) / (self.opportunities + self.weight)

    @property
    def confidence(self) -> float:
        """Share of the estimate that comes from this player's own data (0..1)."""
        return self.opportunities / (self.opportunities + self.weight)


class OpponentStore:
    def __init__(self, path: str = ":memory:", exclude: set[str] | None = None,
                 prior_weight: float = PRIOR_WEIGHT):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.executescript(SCHEMA)
        self.exclude = set(exclude or ())
        self.prior_weight = prior_weight
        self._priors: dict | None = None

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------ updates
    @_locked
    def add_hand(self, record: dict, ts: float | None = None) -> bool:
        """Add one hand record; False if it was already stored or unusable."""
        hid = record.get("hand_id")
        if hid is None:
            return False
        cur = self.db.cursor()
        if cur.execute("SELECT 1 FROM hands WHERE hand_id = ?", (hid,)).fetchone():
            return False
        feats = hand_features(record)
        ts = time.time() if ts is None else ts
        cur.execute("INSERT INTO hands VALUES (?, ?, ?, ?, ?, ?)",
                    (hid, ts, record.get("table_id"), len(record.get("players", [])),
                     " ".join(record.get("board", [])), json.dumps(record)))
        board = " ".join(record.get("board", []))
        for name, ph in feats.items():
            if name in self.exclude:
                continue
            cur.execute("INSERT INTO opponents VALUES (?, ?, ?, 1) ON CONFLICT(name) DO UPDATE SET "
                        "last_seen = excluded.last_seen, hands = hands + 1", (name, ts, ts))
            shown = " ".join(ph.shown) if ph.shown else None
            cur.execute("INSERT OR REPLACE INTO hand_players VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (hid, name, ph.seat, ph.position, None, ph.net, shown, ph.line_str()))
            for (stat, street), (n, k) in ph.counts.items():
                cur.execute("INSERT INTO stat_counts VALUES (?, ?, ?, ?, ?) ON CONFLICT(name, stat, street) "
                            "DO UPDATE SET opportunities = opportunities + excluded.opportunities, "
                            "successes = successes + excluded.successes", (name, stat, street, n, k))
            for street, bucket in ph.sizes:
                cur.execute("INSERT INTO bet_sizes VALUES (?, ?, ?, 1) ON CONFLICT(name, street, bucket) "
                            "DO UPDATE SET count = count + 1", (name, street, bucket))
            if ph.showdown and shown:
                cur.execute("INSERT OR REPLACE INTO showdowns VALUES (?, ?, ?, ?, ?)",
                            (hid, name, shown, board, ph.line_str()))
        self.db.commit()
        self._priors = None
        return True

    def add_records(self, records) -> int:
        return sum(self.add_hand(r) for r in records)

    # ------------------------------------------------------------ priors
    @_locked
    def refresh_priors(self) -> dict:
        """Pooled population rates (all modelled players) where there is enough data."""
        pooled = {(s, st): (n, k) for s, st, n, k in self.db.execute(
            "SELECT stat, street, SUM(opportunities), SUM(successes) FROM stat_counts GROUP BY stat, street")}
        priors = {}
        for key in set(DEFAULT_PRIOR) | set(pooled):
            n, k = pooled.get(key, (0, 0))
            mean = k / n if n >= MIN_POOL else DEFAULT_PRIOR.get(key, 0.5)
            priors[key] = mean
            self.db.execute("INSERT OR REPLACE INTO priors VALUES (?, ?, ?, ?)", (key[0], key[1], mean,
                                                                                 self.prior_weight))
        self.db.commit()
        self._priors = priors
        return priors

    def prior(self, stat: str, street: int) -> float:
        if self._priors is None:
            self.refresh_priors()
        return self._priors.get((stat, street), DEFAULT_PRIOR.get((stat, street), 0.5))

    # ------------------------------------------------------------ queries
    def names(self, min_hands: int = 0) -> list[tuple[str, int]]:
        return list(self.db.execute("SELECT name, hands FROM opponents WHERE hands >= ? ORDER BY hands DESC",
                                    (min_hands,)))

    def hands_seen(self, name: str) -> int:
        row = self.db.execute("SELECT hands FROM opponents WHERE name = ?", (name,)).fetchone()
        return row[0] if row else 0

    @_locked
    def estimate(self, name: str, stat: str, street: int) -> Estimate:
        row = self.db.execute("SELECT opportunities, successes FROM stat_counts WHERE name = ? AND stat = ? "
                              "AND street = ?", (name, stat, street)).fetchone()
        n, k = row if row else (0, 0)
        return Estimate(k, n, self.prior(stat, street), self.prior_weight)

    def stats(self, name: str) -> dict[tuple[str, int], Estimate]:
        keys = set(DEFAULT_PRIOR) | {(s, st) for s, st in self.db.execute(
            "SELECT stat, street FROM stat_counts WHERE name = ?", (name,))}
        return {key: self.estimate(name, *key) for key in sorted(keys)}

    def size_histogram(self, name: str, street: int) -> dict[str, int]:
        return dict(self.db.execute("SELECT bucket, count FROM bet_sizes WHERE name = ? AND street = ?",
                                    (name, street)))

    def showdowns(self, name: str) -> list[tuple[str, str, str]]:
        return list(self.db.execute("SELECT cards, board, line FROM showdowns WHERE name = ?", (name,)))
