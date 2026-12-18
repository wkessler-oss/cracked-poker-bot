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
