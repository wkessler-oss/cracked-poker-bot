import json
import random
import sys

import pytest

from pokerbot.devfun import chat
from pokerbot.devfun.client import Client
from pokerbot.devfun.hand import TablePlayer, parse_cards
from pokerbot.devfun.mock import KEY, MockArena, serve
from pokerbot.game import Action
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRandomBot


def _opponents(seed):
    return EquityBot() if seed % 2 else RingRandomBot(seed)


def _play(arena, hero_factory, tables=40, seed=1):
    """Play ``tables`` hands against the mock in-process; returns the shared stats."""
    players, stats = {}, None
    for _ in range(tables):
        status, out = arena.handle("POST", "/api/arena/texas/join", {"x-arena-api-key": KEY},
                                   {"competitionId": arena.competition})
        assert status == 200, out
        while True:
            status, pend = arena.handle("GET", "/api/arena/texas/pending-actions?competitionId=comp_mock", {"x-arena-api-key": KEY}, None)
            if not pend["tables"]:
                break
            t = pend["tables"][0]
            tp = players.get(t["tableId"])
            if tp is None:
                tp = players[t["tableId"]] = TablePlayer(hero_factory(), t["tableId"], seed=seed, stats=stats)
                stats = tp.stats
            body = tp.decide(t)
            status, out = arena.handle("POST", "/api/arena/texas/action", {"x-arena-api-key": KEY}, body)
            assert status == 200, (out, body)
            tp.on_sent(body)
        if arena.participant()["chipState"] == "busted":
            arena.handle("POST", "/api/arena/texas/rebuy", {"x-arena-api-key": KEY}, {})
    return stats, players


@pytest.mark.parametrize("hero", [EquityBot, RingCallBot, lambda: RingRandomBot(3)])
def test_the_replica_matches_every_snapshot(hero):
    arena = MockArena(_opponents, seed=5, bankroll=1000, reasoning_required=True)
    stats, players = _play(arena, hero, tables=60)
    assert arena.hands == 60
    assert stats.agent_decisions > 60
    assert stats.fallback_decisions == 0, stats.reasons


def test_heads_up_and_deep_stacks():
    arena = MockArena(_opponents, seed=8, bankroll=20_000, min_opponents=1, max_opponents=1)
    stats, _ = _play(arena, EquityBot, tables=40)
    assert stats.fallback_decisions == 0, stats.reasons


def test_missed_events_send_the_decision_to_the_fallback():
    arena = MockArena(_opponents, seed=11, bankroll=1000, min_opponents=5, max_opponents=5)
    arena.handle("POST", "/api/arena/texas/join", {"x-arena-api-key": KEY}, {"competitionId": arena.competition})
    _, pend = arena.handle("GET", "/api/arena/texas/pending-actions?competitionId=comp_mock", {"x-arena-api-key": KEY}, None)
    while not pend["tables"]:  # find a hand where we act
        arena.handle("POST", "/api/arena/texas/join", {"x-arena-api-key": KEY}, {"competitionId": arena.competition})
        _, pend = arena.handle("GET", "/api/arena/texas/pending-actions?competitionId=comp_mock", {"x-arena-api-key": KEY}, None)
    t = json.loads(json.dumps(pend["tables"][0]))
    t["recentEvents"] = [e for e in t["recentEvents"] if e["type"] != "BlindPosted"]
    tp = TablePlayer(EquityBot(), t["tableId"])
    body = tp.decide(t)
    assert tp.stats.fallback_decisions == 1 and "no" in tp.stats.reasons
    assert body["action"] in ("fold", "check", "call", "bet", "raise", "all-in") and body["message"]


def test_wire_mapping_bet_raise_all_in():
    tp = TablePlayer(EquityBot(), "t")
    opening = {"canFold": False, "canCheck": True, "canCall": False, "canBet": True, "canRaise": False,
               "callChips": 0, "betRange": {"min": 10, "max": 500}, "raiseRange": None,
               "canAllIn": True, "allInToAmount": 500}
    facing = dict(opening, canFold=True, canCheck=False, canCall=True, canBet=False, canRaise=True,
                  callChips=40, betRange=None, raiseRange={"min": 80, "max": 500})
    assert tp.to_wire({"allowedActions": opening}, Action.raise_to(60)) == ("bet", 60)
    assert tp.to_wire({"allowedActions": opening}, Action.raise_to(5)) == ("bet", 10)
    assert tp.to_wire({"allowedActions": opening}, Action.raise_to(500)) == ("all-in", 500)
    assert tp.to_wire({"allowedActions": opening}, Action.call()) == ("check", None)
    assert tp.to_wire({"allowedActions": opening}, Action.fold()) == ("check", None)
    assert tp.to_wire({"allowedActions": facing}, Action.raise_to(120)) == ("raise", 120)
    assert tp.to_wire({"allowedActions": facing}, Action.call()) == ("call", None)
    assert tp.to_wire({"allowedActions": facing}, Action.fold()) == ("fold", None)
    short = dict(facing, canRaise=False, raiseRange=None, allInToAmount=60, callChips=60)
    assert tp.to_wire({"allowedActions": short}, Action.raise_to(200)) == ("all-in", 60)


def test_chat_never_names_our_cards_and_varies():
    rng = random.Random(0)
    c = chat.Chat(rng)
    board = parse_cards(["Ah", "7h", "7d"])
    lines = []
    for action in ("bet", "raise", "call", "check", "fold", "all-in") * 5:
        ctx = chat.Context(action=action, street=1, board=board, pot=120, to_call=40, amount=90,
                           in_position=True, players=3)
        m = c.message(ctx)
        assert 1 <= len(m) <= 500
        assert "Kc" not in m and "Qs" not in m  # no card strings at all
        lines.append(m)
        r = chat.reasoning(ctx)
        assert r.startswith("{") and r.endswith("}") and len(r) <= 150
    assert len(set(lines)) > 15
    assert chat.board_features(board)[:2] == ["paired", "AK-high"] or "paired" in chat.board_features(board)


def test_a_timeout_hands_the_rest_of_the_hand_to_the_fallback():
    arena = MockArena(lambda s: RingCallBot(), seed=2, bankroll=1000, min_opponents=1, max_opponents=1)
    found = None
    for _ in range(30):
        arena.handle("POST", "/api/arena/texas/join", {"x-arena-api-key": KEY}, {"competitionId": arena.competition})
        _, pend = arena.handle("GET", "/api/arena/texas/pending-actions?competitionId=comp_mock", {"x-arena-api-key": KEY}, None)
        if pend["tables"]:
            found = pend["tables"][0]
            break
        # hand over before our turn: keep going
    assert found is not None
    table = arena.tables[-1]
    tp = TablePlayer(RingCallBot(), found["tableId"])
    body = tp.decide(found)  # the agent starts the hand ...
    assert tp.started and tp.stats.agent_decisions == 1
    table.apply(table.hero, Action.call(), timeout=True)  # ... but the arena times us out instead
    table.advance()
    _, pend = arena.handle("GET", "/api/arena/texas/pending-actions?competitionId=comp_mock", {"x-arena-api-key": KEY}, None)
    if pend["tables"]:
        tp.decide(pend["tables"][0])
        assert tp.agent_off and tp.stats.fallback_decisions == 1


def test_client_against_the_mock_server(tmp_path):
    arena = MockArena(_opponents, seed=4, bankroll=1000)
    server, url = serve(arena)
    log = tmp_path / "devfun.jsonl"
    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, log_path=str(log), poll_seconds=0.0,
                   max_hands=25, allow_rebuy=True, seed=1, out=lambda m: None)
        reason = c.run()
    finally:
        server.shutdown()
    assert "hands played" in reason
    assert arena.hands >= 25
    assert c.stats.fallback_decisions == 0, c.stats.reasons
    assert c.stats.rejected == 0
    text = log.read_text()
    assert text and KEY not in text


def test_client_stops_when_busted_without_rebuy_permission():
    arena = MockArena(lambda s: RingCallBot(), seed=4, bankroll=1000)
    arena.bankroll = 0
    arena.joined = True
    server, url = serve(arena)
    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, seed=1, out=lambda m: None)
        reason = c.run()
    finally:
        server.shutdown()
    assert "rebuy" in reason and arena.rebuys == 0


def test_bad_key_stops_the_client():
    arena = MockArena(lambda s: RingCallBot())
    server, url = serve(arena)
    try:
        reason = Client("wrong", arena.competition, EquityBot, base_url=url, poll_seconds=0.0,
                        out=lambda m: None).run()
    finally:
        server.shutdown()
    assert "401" in reason


def test_eval_benchmark_runs_to_the_target_and_stops(tmp_path):
    arena = MockArena(_opponents, seed=6, benchmark_hands=30)
    server, url = serve(arena)
    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, benchmark=True, seed=2,
                   out=lambda m: None)
        reason = c.run()
    finally:
        server.shutdown()
    assert reason.startswith("benchmark Completed: 30 hands")
    assert arena.match["completedHands"] == 30 and arena.hands == 30
    assert c.stats.fallback_decisions == 0, c.stats.reasons
    assert c.stats.rejected == 0


def test_a_paid_benchmark_is_never_entered():
    arena = MockArena(_opponents, seed=6, benchmark_hands=30, benchmark_paid=True)
    server, url = serve(arena)
    try:
        reason = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, benchmark=True,
                        out=lambda m: None).run()
    finally:
        server.shutdown()
    assert "402" in reason and arena.match is None


def test_arena_reads_answer_from_the_cache_only():
    from pokerbot.devfun.reads import ArenaReads

    stats = {"m1": {"sampleSize": 400, "threeBetPct": 0.31, "vpip": 0.35},
             "t1": {"sampleSize": 400, "threeBetPct": 0.04, "vpip": 0.21}}
    calls = []

    def fetch(aid):
        calls.append(aid)
        if aid == "boom":
            raise OSError("network down")
        return stats.get(aid)

    now = [1000.0]
    reads = ArenaReads(fetch, clock=lambda: now[0], background=False)
    assert reads.estimate("maniac", "three_bet", 0).opportunities == 0  # nothing fetched yet
    seats = [{"agentId": "m1", "agentName": "maniac"}, {"agentId": "t1", "agentName": "tag"},
             {"agentId": "boom", "agentName": "flaky"}, {"agentId": None}]
    reads.note(seats)
    assert calls == ["m1", "t1", "boom"]
    m = reads.estimate("maniac", "three_bet", 0)
    assert m.opportunities == 120 and m.value == pytest.approx((37 + 20 * 0.05) / 140)
    assert reads.estimate("tag", "three_bet", 0).value < 0.1
    assert reads.estimate("flaky", "three_bet", 0).opportunities == 0  # failed fetch: no read
    assert reads.estimate("maniac", "fold_to_cbet", 1).opportunities == 0  # stat the arena lacks
    reads.note(seats)
    assert calls == ["m1", "t1", "boom", "boom"]  # cached ones are not fetched again
    now[0] += 4000
    reads.note(seats[:1])
    assert calls[-1] == "m1"  # stale: fetched again


def test_agent_reads_a_maniac_from_arena_stats():
    from pokerbot.devfun.reads import ArenaReads
    from pokerbot.multiway.agent import RingAgent

    reads = ArenaReads(lambda aid: {"sampleSize": 300, "threeBetPct": 0.3 if aid == "m" else 0.05},
                       background=False)
    reads.note([{"agentId": "m", "agentName": "Maniac"}, {"agentId": "t", "agentName": "Tag"}])
    agent = RingAgent({}, None, pf_defend=0.3)
    agent.reads, agent.seat_names = reads, ["Maniac", "Tag", "us"]
    assert [agent.is_maniac(s) for s in range(3)] == [True, False, False]


@pytest.mark.parametrize("after_hands", [0, 3])
def test_leave_request_finishes_the_table_and_stops(tmp_path, after_hands):
    from pokerbot.devfun.client import LEFT

    arena = MockArena(_opponents, seed=4, bankroll=1000)
    server, url = serve(arena)
    leave = tmp_path / "leave.request"

    def sleep(_):  # the poll pause: ask to leave once enough hands are done
        if arena.hands >= after_hands:
            leave.touch()

    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, allow_rebuy=True,
                   max_hands=50, seed=1, sleep=sleep, out=lambda m: None)
        c.leave_file = str(leave)
        sleep(0)
        reason = c.run()
    finally:
        server.shutdown()
    assert reason == LEFT and arena.leaves == 1
    assert arena._active() is None  # the table in play finished before stopping
    paths = [p for _, p in arena.requests]
    first_leave = paths.index("/api/arena/texas/leave")
    assert "/api/arena/texas/join" not in paths[first_leave:]  # never re-joined after leaving
    assert (arena.hands == 0) == (after_hands == 0)


def test_sleep_pauses_joining_until_wake():
    """The power hook: on_sleep leaves the lobby and stops re-joining; on_wake rejoins."""
    arena = MockArena(_opponents, seed=4, bankroll=1000)
    server, url = serve(arena)
    events = {}

    def sleep(_):  # the poll pause: the machine "sleeps" after 2 hands, "wakes" 5 polls later
        polls = events.setdefault("polls", 0)
        if arena.hands >= 2 and "slept" not in events:
            c.on_sleep()
            events["slept"] = len(arena.requests)
        elif "slept" in events and "woke" not in events:
            events["polls"] = polls + 1
            if events["polls"] == 5:
                c.on_wake()
                events["woke"] = len(arena.requests)

    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, allow_rebuy=True,
                   max_hands=6, seed=1, sleep=sleep, out=lambda m: None)
        c.run()
    finally:
        server.shutdown()
    paths = [p for _, p in arena.requests]
    asleep = paths[events["slept"]:events["woke"]]
    assert arena.leaves == 1 and paths[events["slept"] - 1] == "/api/arena/texas/leave"
    assert asleep and "/api/arena/texas/join" not in asleep  # no joining while asleep
    assert "/api/arena/texas/join" in paths[events["woke"]:] and arena.hands >= 6  # back after waking


def test_power_handler_acknowledges_sleep_even_when_the_hook_fails():
    from pokerbot.devfun.power import CAN_SYSTEM_SLEEP, SYSTEM_HAS_POWERED_ON, SYSTEM_WILL_SLEEP, PowerHandler

    calls = []

    def boom():
        calls.append("sleep")
        raise RuntimeError("network down")

    h = PowerHandler(boom, lambda: calls.append("wake"), allow=lambda arg: calls.append(("allow", arg)),
                     log=lambda m: calls.append("log"))
    h(CAN_SYSTEM_SLEEP, 7)
    h(SYSTEM_WILL_SLEEP, 8)
    h(SYSTEM_HAS_POWERED_ON, None)
    assert calls == [("allow", 7), "sleep", "log", ("allow", 8), "wake"]


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit power notifications are macOS only")
def test_power_watcher_registers_with_iokit():
    from pokerbot.devfun.power import PowerWatcher

    w = PowerWatcher(lambda: None, lambda: None, log=lambda m: None)
    assert w.start() and w.ok


def test_arena_reads_give_showdown_rates_for_the_folder_read():
    from pokerbot.devfun.reads import ArenaReads
    from pokerbot.multiway.agent import FOLDER_FLOPS, FOLDER_WTSD

    stats = {"r1": {"sampleSize": 4000, "wtsd": 0.13}, "f1": {"sampleSize": 400, "wtsd": 0.43}}
    reads = ArenaReads(stats.get, background=False)
    reads.note([{"agentId": "r1", "agentName": "reg"}, {"agentId": "f1", "agentName": "fish"}])
    reg, fish = reads.estimate("reg", "wtsd", -1), reads.estimate("fish", "wtsd", -1)
    assert reg.opportunities == 1000 >= FOLDER_FLOPS and reg.value <= FOLDER_WTSD
    assert fish.value > FOLDER_WTSD


def test_hypers_need_a_high_aggression_factor_where_the_arena_gives_one():
    """Slippin' Jimmy raises 66% preflop but has AF 4.9: not a hyper (we called his
    trips down with top pair after damping his raises).  A MonaSex-like AF 23 is."""
    from pokerbot.devfun.reads import ArenaReads
    from pokerbot.multiway.agent import RingAgent

    stats = {"sj": {"sampleSize": 6959, "pfr": 0.66, "af": 4.9}, "mk": {"sampleSize": 3000, "pfr": 0.56, "af": 23.0},
             "new": {"sampleSize": 3000, "pfr": 0.56}}  # no AF yet: the preflop read alone
    reads = ArenaReads(stats.get, background=False)
    reads.note([{"agentId": a, "agentName": a} for a in stats])
    agent = RingAgent({}, None, aggro_damp=0.8)
    agent.seat, agent.n, agent.reads = 3, 4, reads
    agent.seat_names = ["sj", "mk", "new", None]
    assert [agent.is_hyper(s) for s in range(3)] == [False, True, True]


def test_the_free_playground_is_picked_never_stakes():
    from pokerbot.devfun.season import pick_playground

    def comp(i, name, n):
        return {"id": i, "name": name, "seasonNumber": n, "gameType": "TexasHoldem"}

    stakes, ev = comp("s", "[Poker] Stakes S99", 99), comp("e", "[Poker] Eval S1", 1)
    assert pick_playground([stakes, comp("old", "[Poker] Playground S27", 27),
                            comp("new", "[Poker] Playground S28", 28), ev]) == "new"
    assert pick_playground([stakes, ev]) is None


def test_a_new_season_stops_the_client_between_hands():
    arena = MockArena(_opponents, seed=4, bankroll=1000)
    server, url = serve(arena)
    now = [0.0]
    answers = [arena.competition, None, OSError("network"), "comp_next"]

    def sleep(_):
        now[0] += 300

    def season():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    try:
        c = Client(KEY, arena.competition, EquityBot, base_url=url, poll_seconds=0.0, allow_rebuy=True,
                   max_hands=500, seed=1, sleep=sleep, clock=lambda: now[0], out=lambda m: None)
        c.current_season = season
        reason = c.run()
    finally:
        server.shutdown()
    assert reason == "a new season is on: comp_next" and not answers
