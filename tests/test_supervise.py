"""scripts/supervise.py: restarts, stall detection, heartbeat and daily summary."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("supervise", Path(__file__).parents[1] / "scripts" / "supervise.py")
supervise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervise)

WRITE = """
import json, sys, time
with open(sys.argv[1], "a") as f:
    f.write(json.dumps({"t": time.time(), "dir": "in", "msg": {"type": "hand_start"}}) + "\\n")
    f.write(json.dumps({"t": time.time(), "dir": "note", "msg": {"type": "decision", "source": "agent"}}) + "\\n")
    f.write(json.dumps({"t": time.time(), "dir": "note", "msg": {"type": "season_me", "data": {"score": 7}}}) + "\\n")
time.sleep(float(sys.argv[2]))
"""


def _sup(tmp_path, sleep: float, **kw):
    log = tmp_path / "bot.jsonl"
    script = tmp_path / "child.py"
    script.write_text(WRITE)
    lines = []
    sup = supervise.Supervisor([sys.executable, str(script), str(log), str(sleep)], log,
                               heartbeat=tmp_path / "hb.json", summary=tmp_path / "days.jsonl",
                               min_wait=0.1, max_wait=0.2, tick=0.2, out=lines.append, **kw)
    return sup, lines


def test_a_child_that_exits_is_restarted_and_counted(tmp_path):
    sup, lines = _sup(tmp_path, 0.0, max_restarts=2)
    sup.run()
    assert sup.restarts == 2
    day = json.loads((tmp_path / "days.jsonl").read_text().splitlines()[-1])
    assert day["hands"] == 3 and day["agent_decisions"] == 3 and day["restarts"] == 2
    assert day["season_end"]["score"] == 7
    hb = json.loads((tmp_path / "hb.json").read_text())
    assert hb["restarts"] >= 1 and "today" in hb


def test_a_silent_child_is_stopped_and_restarted(tmp_path):
    sup, lines = _sup(tmp_path, 60.0, max_restarts=1, stall_minutes=0.02)
    sup.run()
    assert sup.restarts == 1
    assert any("log silent" in x for x in lines)
    assert sup.child.poll() is not None  # nothing left running


def test_a_child_that_finishes_on_purpose_is_not_restarted(tmp_path):
    log = tmp_path / "bot.jsonl"
    script = tmp_path / "child.py"
    script.write_text("import sys\nsys.exit(3)\n")
    lines = []
    sup = supervise.Supervisor([sys.executable, str(script)], log, heartbeat=tmp_path / "hb.json",
                               summary=tmp_path / "days.jsonl", min_wait=0.1, max_wait=0.2, tick=0.2,
                               max_restarts=3, done_code=3, out=lines.append)
    sup.run()
    assert sup.restarts == 0
    assert any("not restarting" in m for m in lines)
