"""Keep a bot running: restart it when it exits or stalls, write a heartbeat and a daily summary.

    OPENPOKER_API_KEY=... python scripts/supervise.py --log logs/op_live.jsonl -- \\
        .venv/bin/python -u scripts/openpoker_bot.py --hands 100000000 --search-seconds 4 \\
        --log logs/op_live.jsonl --opponents-db logs/opponents.db

The command after ``--`` runs as a child with this process's environment (so a
key passed as an environment variable reaches it and is never written here).

* **Restarts.**  When the child exits, for any reason, it is started again
  after a wait that doubles from 10 s up to 5 min, and goes back to 10 s once a
  run has lasted 10 minutes.  Each restart is a fresh process: the Open Poker
  client finds its seat again (``/me/active-game``) and resyncs the hand.
* **Stalls.**  The child's JSON-lines log (``--log``) must grow: if nothing new
  is written for ``--stall-minutes`` (default 15; a table sends something every
  few seconds, a lobby wait far less often than that), the child is stopped and
  restarted.
* **Heartbeat.**  Every minute ``--heartbeat`` (default ``logs/heartbeat.json``)
  is rewritten: child pid, uptime, restarts, seconds since the log last grew,
  and the latest season snapshot the bot logged.
* **Daily summary.**  At each UTC midnight (and when the supervisor stops) a
  line is appended to ``--summary`` (default ``logs/daily_summary.jsonl``):
  hands dealt, replica breaks, fallback decisions, restarts, and the season
  score and rank at the start and end of the day.

Stop it with Ctrl-C or SIGTERM: the child gets SIGTERM, then SIGKILL after 20 s.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


class LogTail:
    """Reads only what a JSON-lines log gained since the last call."""

    def __init__(self, path: Path):
        self.path = path
        self.pos = path.stat().st_size if path.exists() else 0

    def new_records(self) -> list[dict]:
        if not self.path.exists():
            return []
        size = self.path.stat().st_size
        if size < self.pos:  # the log was replaced
            self.pos = 0
        out = []
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # leave a half-written last line for next time
        self.pos += end
        for line in chunk[:end].splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


class Day:
    """Counts for one UTC day, from the bot's log records."""

    def __init__(self, date: str, season: dict | None):
        self.date = date
        self.hands = self.breaks = self.fallbacks = self.agent = self.restarts = 0
        self.season_start = season
        self.season_end = season

    def add(self, rec: dict) -> None:
        m = rec.get("msg") or {}
        t = m.get("type")
        if rec.get("dir") == "in" and t == "hand_start" and not m.get("_replayed"):
            self.hands += 1
        elif rec.get("dir") == "note" and t == "replica_break":
            self.breaks += 1
        elif rec.get("dir") == "note" and t == "decision":
            if m.get("source") == "fallback":
                self.fallbacks += 1
            else:
                self.agent += 1
        elif rec.get("dir") == "note" and t == "season_me":
            self.season_end = m.get("data")
            if self.season_start is None:
                self.season_start = self.season_end

    def summary(self) -> dict:
        def pick(d):
            return None if d is None else {k: d.get(k) for k in ("score", "rank", "hands_played", "chip_balance",
                                                                  "chips_at_table")}
        return {"date": self.date, "hands": self.hands, "replica_breaks": self.breaks,
                "agent_decisions": self.agent, "fallback_decisions": self.fallbacks, "restarts": self.restarts,
                "season_start": pick(self.season_start), "season_end": pick(self.season_end)}


class Supervisor:
    def __init__(self, cmd: list[str], log: Path, *, heartbeat: Path, summary: Path, stall_minutes: float = 15.0,
                 min_wait: float = 10.0, max_wait: float = 300.0, healthy_after: float = 600.0,
                 tick: float = 60.0, max_restarts: int | None = None, done_code: int | None = None,
                 out=print):
        self.cmd, self.log = cmd, log
        self.heartbeat, self.summary_path = heartbeat, summary
        self.stall = stall_minutes * 60
        self.min_wait, self.max_wait, self.healthy_after = min_wait, max_wait, healthy_after
        self.tick, self.max_restarts = tick, max_restarts
        self.done_code = done_code  # a child exit with this code means "finished": no restart
        self.out = out
        self.tail = LogTail(log)
        self.day = Day(_today(), None)
        self.child: subprocess.Popen | None = None
        self.started = time.monotonic()
        self.child_started = 0.0
        self.last_growth = time.monotonic()
        self.restarts = 0
        self.stopping = False

    # ------------------------------------------------------------ child
    def _start(self) -> None:
        self.child = subprocess.Popen(self.cmd, start_new_session=True)
        self.child_started = self.last_growth = time.monotonic()
        self.out(f"[supervise] started pid {self.child.pid}")

    def _stop_child(self, why: str) -> None:
        if self.child is None or self.child.poll() is not None:
            return
        self.out(f"[supervise] stopping pid {self.child.pid} ({why})")
        try:
            os.killpg(self.child.pid, signal.SIGTERM)
            self.child.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(self.child.pid, signal.SIGKILL)
            self.child.wait()
        except ProcessLookupError:
            pass

    # ------------------------------------------------------------ loop
    def run(self) -> None:
        wait = self.min_wait
        self._start()
        while not self.stopping:
            deadline = time.monotonic() + self.tick
            while not self.stopping and time.monotonic() < deadline and self.child.poll() is None:
                time.sleep(min(1.0, self.tick))
            self._read_log()
            if self.stopping:
                break
            if self.child.poll() is None and time.monotonic() - self.last_growth > self.stall:
                self._stop_child(f"log silent for {self.stall / 60:.0f} min")
            if self.child.poll() is not None:
                ran = time.monotonic() - self.child_started
                self.out(f"[supervise] child exited with {self.child.returncode} after {ran / 60:.1f} min")
                if self.done_code is not None and self.child.returncode == self.done_code:
                    self.out("[supervise] the child finished on purpose: not restarting")
                    break
                if self.max_restarts is not None and self.restarts >= self.max_restarts:
                    break
                wait = self.min_wait if ran >= self.healthy_after else wait
                self.out(f"[supervise] restarting in {wait:.0f}s")
                end = time.monotonic() + wait
                while not self.stopping and time.monotonic() < end:
                    time.sleep(min(1.0, wait))
                if self.stopping:
                    break
                self.restarts += 1
                self.day.restarts += 1
                wait = min(wait * 2, self.max_wait)
                self._start()
            self._write_heartbeat()
        self._stop_child("supervisor stopping")
        self._read_log()
        self._write_summary()

    def _read_log(self) -> None:
        recs = self.tail.new_records()
        if recs:
            self.last_growth = time.monotonic()
        for r in recs:
            when = datetime.fromtimestamp(r.get("t", time.time()), timezone.utc).strftime("%Y-%m-%d")
            if when != self.day.date:
                self._write_summary()
                self.day = Day(when, self.day.season_end)
            self.day.add(r)

    def _write_heartbeat(self) -> None:
        hb = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "child_pid": self.child.pid if self.child else None,
              "child_running": self.child is not None and self.child.poll() is None,
              "child_uptime_min": round((time.monotonic() - self.child_started) / 60, 1),
              "supervisor_uptime_min": round((time.monotonic() - self.started) / 60, 1),
              "restarts": self.restarts,
              "log_silent_s": round(time.monotonic() - self.last_growth),
              "today": self.day.summary()}
        _atomic_write(self.heartbeat, json.dumps(hb, indent=1))

    def _write_summary(self) -> None:
        s = self.day.summary()
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.summary_path, "a") as f:
            f.write(json.dumps(s) + "\n")
        self.out(f"[supervise] day {s['date']}: {s['hands']} hands, {s['replica_breaks']} breaks, "
                 f"{s['fallback_decisions']} fallback decisions, {s['restarts']} restarts, "
                 f"score {(s['season_start'] or {}).get('score')} -> {(s['season_end'] or {}).get('score')}")


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", required=True, help="the child's JSON-lines log, watched for stalls and counted")
    p.add_argument("--heartbeat", default="logs/heartbeat.json")
    p.add_argument("--summary", default="logs/daily_summary.jsonl")
    p.add_argument("--stall-minutes", type=float, default=15.0)
    p.add_argument("--done-code", type=int, default=None,
                   help="a child exit code that means it finished on purpose (no restart)")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command to keep running")
    args = p.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        sys.exit("give the command to run after --")
    sup = Supervisor(cmd, Path(args.log), heartbeat=Path(args.heartbeat), summary=Path(args.summary),
                     stall_minutes=args.stall_minutes, done_code=args.done_code)

    def stop(*_):
        sup.stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sup.run()


if __name__ == "__main__":
    main()
