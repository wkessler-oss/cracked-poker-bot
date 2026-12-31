import asyncio
import random

import pytest

from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, RingRandomBot
from pokerbot.openpoker.mock import MockTable
from pokerbot.openpoker.session import Session

websockets = pytest.importorskip("websockets")


def _field(seats, seed):
    kinds = [lambda i: RingCallBot(), lambda i: RingRaiseBot(0.7), lambda i: RingRandomBot(seed + i),
             lambda i: EquityBot(seed + i)]
    return {s: kinds[i % len(kinds)](i) for i, s in enumerate(seats)}


async def _direct(session: Session, table: MockTable, hands: int):
    """Connect a session to the mock through in-memory queues (no sockets)."""
    to_client: asyncio.Queue = asyncio.Queue()
    to_server: asyncio.Queue = asyncio.Queue()

    async def client():
        while True:
            msg = await to_client.get()
            if msg is None:
                return
            out, req = session.handle(msg)
            for m in out:
                await to_server.put(m)
            if req is not None:
                await to_server.put(session.decide(req))

    task = asyncio.create_task(client())
    res = await table.run(to_client.put, to_server.get, hands)
    await to_client.put(None)
    await task
    return res


class Recorder(RingRandomBot):
    """A random agent that records whether it ever saw an inconsistent view."""

    def act(self, view):
        assert view.hole[self.seat][0] >= 0
        assert all(h == (-1, -1) for i, h in enumerate(view.hole) if i != self.seat)
        return super().act(view)


@pytest.mark.parametrize("seats,remote,echo_own,send_delta", [
    ([0, 1, 2, 3, 4, 5], 2, True, True),
    ([0, 2, 3, 5], 3, True, False),  # gaps in the seats; stacks inferred from "stack"
    ([1, 4], 4, False, True),  # heads-up, own actions not echoed
    ([0, 3, 5], 0, False, False),
])
def test_session_keeps_an_exact_replica_against_the_mock(seats, remote, echo_own, send_delta):
    field = _field([s for s in seats if s != remote], seed=len(seats))
    rng = random.Random(sum(seats))
    stacks = {s: rng.randrange(1000, 5001) for s in field}
    table = MockTable(field, remote, seed=7, echo_own=echo_own, send_delta=send_delta, field_stacks=stacks)
    session = Session(Recorder(3), seed=1)
    res = asyncio.run(_direct(session, table, 80))
    assert res.hands == 80 and res.chips_ok
    assert res.rejected == 0 and res.timeouts == 0
    assert session.stats.broken_hands == 0, session.stats.reasons
    assert session.stats.fallback_decisions == 0
    assert session.stats.agent_decisions == res.remote_actions > 0


def test_broken_replica_falls_back_without_illegal_actions():
    """If the replica is wrong (here: the session is told the wrong dealer
    direction by corrupting its roster), the fallback still acts legally."""
    field = _field([0, 1, 3, 4], seed=2)
    table = MockTable(field, 1, seed=9)
    session = Session(RingRandomBot(4), seed=2)
    orig = session._on_hand_start

    def corrupt(msg):
        msg = dict(msg, dealer_seat=(msg["dealer_seat"] + 1) % 6)
        return orig(msg)

    session._on_hand_start = corrupt
    res = asyncio.run(_direct(session, table, 30))
    assert res.hands == 30 and res.rejected == 0
    assert session.stats.broken_hands > 0 and session.stats.fallback_decisions > 0


def test_client_over_websockets_with_auth():
    from pokerbot.openpoker.client import Client
    from pokerbot.openpoker.mock import serve

    async def main():
        table = MockTable(_field([0, 2, 4, 5], seed=5), 2, seed=11)
        server, port, done = await serve(table, 25, api_key="k")
        session = Session(RingCallBot(), seed=3)
        client = Client(session, "k", url=f"ws://127.0.0.1:{port}", max_hands=25, log=lambda m: None,
                        min_send_interval=0.0)
        await asyncio.wait_for(client.run(), 60)
        res = await asyncio.wait_for(done, 10)
        server.close()
        return res, session

    res, session = asyncio.run(main())
    assert res.hands == 25 and res.rejected == 0
    assert session.stats.broken_hands == 0


def test_client_stops_on_bad_key():
    from pokerbot.openpoker.client import Client
    from pokerbot.openpoker.mock import serve

    async def main():
        table = MockTable(_field([0, 1], seed=6), 1, seed=12)
        server, port, done = await serve(table, 5, api_key="right")
        client = Client(Session(RingCallBot()), "wrong", url=f"ws://127.0.0.1:{port}", log=lambda m: None)
        await asyncio.wait_for(client.run(), 20)
        server.close()
        return client

    client = asyncio.run(main())
    assert client.stopping


@pytest.mark.parametrize("seats,remote,rules", [
    ([0, 1, 2, 3, 4, 5], 1, {"clockwise_increasing": False}),
    ([0, 2, 5], 2, {"clockwise_increasing": False}),
    ([1, 4], 1, {"heads_up_dealer_posts_sb": False}),
    ([2, 3], 3, {"heads_up_dealer_posts_sb": False, "clockwise_increasing": False}),
])
def test_session_settles_unstated_table_rules(seats, remote, rules):
    """Starting from the default guesses, the session finds the mock's rules
    from the first contradiction, replays the hand, and loses no hands."""
    from pokerbot.openpoker.session import DEFAULT_RULES
    field = _field([s for s in seats if s != remote], seed=len(seats) + 10)
    table = MockTable(field, remote, seed=13, rules=rules, amount_mode="to_total", send_delta=False)
    session = Session(Recorder(5), seed=4)
    res = asyncio.run(_direct(session, table, 60))
    assert res.hands == 60 and res.rejected == 0
    assert session.stats.broken_hands == 0, session.stats.reasons
    expected = dict(DEFAULT_RULES, **rules)
    if len(seats) == 2:
        assert session.rules["heads_up_dealer_posts_sb"] == expected["heads_up_dealer_posts_sb"]
    else:
        assert session.rules["clockwise_increasing"] == expected["clockwise_increasing"]
    changes = [n for n in session.notes if n["type"] == "rules_changed"]
    assert len(changes) == 1


def test_amount_is_not_needed():
    """With amount reported as a street total and no contribution_delta, the
    replica still holds (it uses the stack after each action)."""
    field = _field([0, 1, 3], seed=21)
    table = MockTable(field, 3, seed=14, amount_mode="to_total", send_delta=False, echo_own=True)
    session = Session(Recorder(6), seed=5)
    res = asyncio.run(_direct(session, table, 60))
    assert session.stats.broken_hands == 0 and res.rejected == 0


def test_parse_logs_reproduces_the_hands(tmp_path):
    """A mock session logged to JSON lines replays into per-hand records whose
    nets match the mock and whose bet sizes are pot fractions."""
    from pokerbot.openpoker.client import Client
    from pokerbot.openpoker.mock import serve
    from pokerbot.openpoker.records import parse_log

    log = tmp_path / "op.jsonl"

    async def main():
        table = MockTable(_field([0, 1, 3, 4], seed=8), 3, seed=15, echo_own=False,
                          rules={"clockwise_increasing": False})
        server, port, done = await serve(table, 30, api_key="k")
        client = Client(Session(RingRandomBot(7), seed=8), "k", url=f"ws://127.0.0.1:{port}", max_hands=30,
                        log=lambda m: None, min_send_interval=0.0, log_path=str(log))
        await asyncio.wait_for(client.run(), 60)
        res = await asyncio.wait_for(done, 10)
        server.close()
        return res

    res = asyncio.run(main())
    with open(log) as f:
        rec = parse_log(f)
    assert len(rec.records) == 30 and rec.summary.broken == 0
    assert len(rec.summary.rule_changes) == 1
    assert sum(r["net"][3] for r in rec.records) == res.remote_net
    for r in rec.records:
        assert sum(r["net"].values()) == 0
        for a in r["actions"]:
            if a["action"] in ("raise", "all_in") and "frac" in a:
                assert a["frac"] > 0
    assert rec.summary.amount_matches["street_total"] > 0 and rec.summary.amount_matches["added"] == 0


def test_live_log_replays_without_breaks():
    """Real Open Poker messages (2026-12-19): street labels after the action,
    all-ins reported with a zero contribution, snapshots after every action."""
    from pathlib import Path
    from pokerbot.openpoker.records import parse_log

    path = Path(__file__).parent / "data" / "openpoker_live_2026-12-19.jsonl"
    with open(path) as f:
        rec = parse_log(f)
    assert rec.summary.hands >= 4
    assert rec.summary.broken == 0, rec.summary.reasons
    assert rec.summary.rule_changes == []  # the default guesses held
    allins = [a for r in rec.records for a in r["actions"] if a["action"] == "all_in"]
    assert allins and all(a.get("added", 0) > 0 for a in allins)


def test_resync_into_a_hand_we_were_not_dealt():
    """Live 2026-12-19: after a disconnect the resync replayed every dealt seat's
    own hand_start plus a full one listing the players; we were dealt out of the
    hand under way.  The replica must leave us out (it once expected us to act)
    and count each hand once."""
    from pathlib import Path
    from pokerbot.openpoker.records import parse_log

    path = Path(__file__).parent / "data" / "openpoker_resync_dealt_out.jsonl"
    with open(path) as f:
        rec = parse_log(f)
    assert rec.summary.broken == 0, rec.summary.reasons
    assert [r["hand_id"][:8] for r in rec.records] == ["fe962209", "143cdf98", "3db0e192"]
    last = rec.records[-1]
    assert last["hero_seat"] is None and sorted(p["seat"] for p in last["players"]) == [0, 1, 2, 3, 5]
    assert rec.records[1]["hero_seat"] == 4  # dealt in (while disconnected) the hand before


def test_busted_rejoins_instead_of_rebuying():
    """Live 2026-12-19: after busting with 3,000 off the table the server
    refused a rebuy ("cannot_rebuy"); the session must queue again."""
    s = Session(RingCallBot())
    out, _ = s.handle({"type": "busted", "options": ["rebuy", "leave"]})
    assert out == [{"type": "join_lobby", "buy_in": 2000}]
    out, _ = s.handle({"type": "error", "code": "insufficient_funds", "message": "Balance too low"})
    assert out == [{"type": "join_lobby", "buy_in": 1000}]
    out, _ = s.handle({"type": "error", "code": "insufficient_funds", "message": "Balance too low"})
    assert out == [{"type": "rebuy", "amount": 0}]
    out, _ = s.handle({"type": "rebuy_confirmed", "new_stack": 0})
    assert out[0]["type"] == "join_lobby"
    out, _ = s.handle({"type": "error", "code": "cannot_rebuy", "message": "you still have chips"})
    assert out == [{"type": "join_lobby", "buy_in": 2000}]


def test_unseated_while_disconnected_queues_again():
    """Live 2026-12-21: the resync after a reconnect got "not_at_table", and the
    session sat idle until the supervisor restarted it."""
    s = Session(RingCallBot())
    s.handle({"type": "table_joined", "table_id": "A", "seat": 1, "players": []})
    out, _ = s.handle({"type": "connected"})
    assert out[0]["type"] == "resync_request"
    out, _ = s.handle({"type": "error", "code": "not_at_table", "message": "You are not at this table"})
    assert out == [{"type": "join_lobby", "buy_in": 2000}] and s.table_id is None
    out, _ = s.handle({"type": "error", "code": "not_at_table", "message": "You are not at this table"})
    assert out == []  # already queued: join only once


def test_a_spectator_resync_queues_again():
    """Live 2026-12-26: after hours asleep our seat was gone, but the server answered the
    resync as to a spectator (no "hero" key at all) instead of an error, and the session sat idle."""
    def resync(role, **hero):
        s = Session(RingCallBot())
        s.handle({"type": "table_joined", "table_id": "A", "seat": 3, "players": []})
        s.handle({"type": "connected"})
        out, _ = s.handle({"type": "resync_response", "table_id": "A", "role": role, "replayed_events": [], "snapshot": {
            "street": "preflop", "hand_id": "h9", "board": [], "pot": 30, **hero,
            "seats": [{"seat": 3, "name": "someone", "stack": 1500, "status": "active"}]}})
        return s, out

    s, out = resync("spectator")
    assert out == [{"type": "join_lobby", "buy_in": 2000}] and s.table_id is None
    s, out = resync("player", hero={"seat": 3})  # still seated, not to act
    assert out == [] and s.table_id == "A"


def test_a_new_table_restarts_the_sequence_numbers():
    """Live 2026-12-19: after moving tables, the new table's table_seq values
    were lower than the old table's; they must not be dropped as replays."""
    s = Session(RingCallBot())
    s.handle({"type": "table_joined", "table_id": "A", "seat": 1,
              "players": [{"seat": 0, "name": "x", "stack": 2000}, {"seat": 1, "name": "me", "stack": 2000}]})
    s.handle({"type": "hand_start", "table_id": "A", "table_seq": 5000, "stream": "event", "hand_id": "h1",
              "seat": 1, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    s.handle({"type": "busted", "options": ["rebuy", "leave"]})
    s.handle({"type": "table_joined", "table_id": "B", "seat": 3, "table_seq": 40, "stream": "event",
              "players": [{"seat": 2, "name": "y", "stack": 2000}, {"seat": 3, "name": "me", "stack": 2000}]})
    s.handle({"type": "hand_start", "table_id": "B", "table_seq": 41, "stream": "event", "hand_id": "h2",
              "seat": 3, "dealer_seat": 2, "blinds": {"small_blind": 10, "big_blind": 20}})
    assert s.hand_id == "h2" and s.state is not None and s.table_id == "B"


def test_a_disconnected_seat_with_chips_is_not_dealt_in():
    """Live 2026-12-20: a disconnected player kept his seat and chips but was not
    dealt; counting him put the blinds and the order of play one seat off (18
    broken hands).  The first snapshot's in_hand flags decide who was dealt."""
    from pathlib import Path
    from pokerbot.openpoker.records import parse_log

    path = Path(__file__).parent / "data" / "openpoker_disconnected_seat.jsonl"
    with open(path) as f:
        rec = parse_log(f)
    assert rec.summary.hands == 4
    assert rec.summary.broken == 0, rec.summary.reasons
    assert all(2 not in [p["seat"] for p in r["players"]] for r in rec.records)  # seat 2 sat out


def _seated(**kw):
    s = Session(RingCallBot(), **kw)
    s.handle({"type": "table_joined", "table_id": "A", "seat": 3, "players": []})
    return s


def _result(**stacks):
    return {"type": "hand_result", "table_id": "A", "final_stacks": {k[1:]: v for k, v in stacks.items()}}


LEFT = {"type": "player_left", "table_id": "A", "seat": 3, "name": "me", "reason": "left"}
JOIN = [{"type": "join_lobby", "buy_in": 2000}]


def test_a_big_stack_leaves_and_sits_down_again_with_the_buy_in():
    s = _seated(leave_at=4000)
    assert s.handle(_result(s3=3999, s1=9000))[0] == []
    assert s.handle(_result(s3=4000, s1=9000))[0] == [{"type": "leave_table"}]
    assert s.handle({**LEFT, "seat": 1})[0] == []  # someone else left
    assert s.handle(LEFT)[0] == JOIN and s.table_id is None  # only once the server says we are out
    assert s.handle(LEFT)[0] == []


def test_a_big_stack_stays_by_default():
    assert _seated().handle(_result(s3=50000))[0] == []


def test_a_replayed_hand_result_does_not_leave():
    """A resync can replay an old hand's result while we are already in the next hand;
    leaving then would forfeit the chips in the pot."""
    s = _seated(leave_at=4000)
    out, _ = s.handle({"type": "resync_response", "table_id": "A", "role": "player",
                       "replayed_events": [_result(s3=9000)], "snapshot": None})
    assert out == []


def test_joining_before_the_server_frees_our_seat_queues_again():
    """Live 2026-12-30: the join after a bust was refused ("already_seated") because the
    server had not freed the seat yet, and the session sat idle for 15 minutes."""
    s = _seated()
    assert s.handle({"type": "busted", "table_id": "A", "options": ["rebuy", "leave"]})[0] == JOIN
    assert s.handle({"type": "error", "code": "already_seated", "table_id": "A", "seat": 3})[0] == []
    assert s.handle({**LEFT, "reason": "busted"})[0] == JOIN


def test_leaving_with_a_big_stack_against_the_mock():
    field = _field([0, 1, 4, 5], seed=3)
    table = MockTable(field, 2, seed=21, field_stacks={s: 5000 for s in field})
    session = Session(RingCallBot(), seed=1, leave_at=4000)
    res = asyncio.run(_direct(session, table, 300))
    assert res.hands == 300 and res.chips_ok and res.rejected == 0 and res.timeouts == 0
    assert session.stats.broken_hands == 0, session.stats.reasons
    assert res.banked
    # the mock reads the request during the next hand, so a big stack plays at most a hand or two more
    s = res.remote_stacks
    assert max(s) >= 4000 and not any(min(s[i:i + 4]) >= 4000 for i in range(len(s) - 3))
