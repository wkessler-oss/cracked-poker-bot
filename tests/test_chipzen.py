"""Chipzen external-API bot: replica, action mapping, and the client against the local mock."""
from __future__ import annotations

import asyncio

import pytest

from pokerbot.chipzen.client import Client, refusal_wait
from pokerbot.chipzen.match import MatchPlayer, Turn
from pokerbot.chipzen.mock import TOKEN, MockChipzen, serve
from pokerbot.game import Action
from pokerbot.multiway.arena import TableAgent
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRandomBot

MID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
H = lambda seat, action, amount, phase="preflop": {  # noqa: E731
    "seat": seat, "action": action, "amount": amount, "phase": phase, "is_timeout": False}

# The worked hand of the Layer 2 spec (POKER-GAME-STATE-PROTOCOL.md section 4), seen by seat 0.
MATCH_START = {"type": "match_start", "match_id": MID, "your_seat": 0, "turn_timeout_ms": 5000,
               "seats": [{"seat": 0, "display_name": "Bot A", "is_self": True},
                         {"seat": 1, "display_name": "Bot B", "is_self": False}],
               "game_config": {"variant": "nlhe", "starting_stack": 1000, "small_blind": 5, "big_blind": 10,
                               "ante": 0, "num_players": 2}}
ROUND_START = {"type": "round_start", "match_id": MID, "round_number": 1, "state": {
    "hand_number": 1, "dealer_seat": 0, "your_hole_cards": ["As", "Kh"], "pot": 15,
    "post_blind_stacks": [995, 990], "stacks": [1000, 1000]}}
PREFLOP = {"type": "turn_request", "match_id": MID, "seat": 0, "request_id": "req_1a2b3c4d5e6f", "timeout_ms": 5000,
           "valid_actions": ["fold", "call", "raise"], "state": {
               "hand_number": 1, "phase": "preflop", "board": [], "your_hole_cards": ["As", "Kh"], "pot": 15,
               "your_stack": 995, "opponent_stacks": [990], "to_call": 5, "min_raise": 20, "max_raise": 1000,
               "action_history": [H(0, "post_small_blind", 5), H(1, "post_big_blind", 10)]}}
FLOP = {"type": "turn_request", "match_id": MID, "seat": 0, "request_id": "req_4d5e6f7a8b9c", "timeout_ms": 5000,
        "valid_actions": ["check", "raise"], "state": {
            "hand_number": 1, "phase": "flop", "board": ["Qs", "7h", "3d"], "your_hole_cards": ["As", "Kh"],
            "pot": 60, "your_stack": 970, "opponent_stacks": [970], "to_call": 0, "min_raise": 10,
            "max_raise": 970, "action_history": [
                H(0, "post_small_blind", 5), H(1, "post_big_blind", 10), H(0, "raise", 30), H(1, "call", 20),
                H(1, "check", 0, "flop")]}}


class Scripted(TableAgent):
    """Plays the given actions in order and keeps the views it was shown."""

    def __init__(self, actions):
        self.actions, self.views = list(actions), []

    def act(self, view):
        self.views.append(view)
        return self.actions.pop(0)


def play(player, frames):
    out = []
    for f in frames:
        o, turn = player.handle(f)
        out += o
        if turn is not None:
            frame = player.decide(turn)
            player.on_sent(frame)
            out.append(frame)
    return out


def test_the_spec_example_hand_is_replicated_and_answered():
    agent = Scripted([Action.raise_to(30), Action.raise_to(40)])
    p = MatchPlayer(agent, MID)
    out = play(p, [MATCH_START, ROUND_START, PREFLOP, FLOP])
    assert [f["action"] for f in out] == ["raise", "raise"]
    assert [f["params"] for f in out] == [{"amount": 30}, {"amount": 40}]
    assert all(f["request_id"] in ("req_1a2b3c4d5e6f", "req_4d5e6f7a8b9c") for f in out)
    assert p.stats.agent_decisions == 2 and p.stats.fallback_decisions == 0
    v = agent.views[-1]  # the agent sees the hand as the engine would
    assert v.street == 1 and v.pot == 60 and v.to_act == agent.seat == 0
    assert agent.seat_names == ["Bot A", "Bot B"]
    assert v.hole[1] == (-1, -1) and v.board[3:] == (-1, -1)


def test_rebuild_needs_no_earlier_frames():
    """A turn alone is enough (a restart mid-hand): stacks and dealer come from its history."""
    p = MatchPlayer(Scripted([Action.call()]), MID)
    out = play(p, [FLOP])
    assert out[0]["action"] == "check" and p.stats.agent_decisions == 1


@pytest.mark.parametrize("change, reason", [
    ({"pot": 70}, "pot"), ({"your_stack": 960}, "start"), ({"min_raise": 20}, "raise")])
def test_a_disagreeing_server_gets_the_quick_rule(change, reason):
    bad = {**FLOP, "state": {**FLOP["state"], **change}}
    agent = Scripted([Action.raise_to(40)])
    p = MatchPlayer(agent, MID)
    out = play(p, [MATCH_START, ROUND_START, bad])
    assert not agent.views and p.stats.fallback_decisions == 1 and reason in p.stats.reasons
    assert out[0]["action"] in bad["valid_actions"]


def test_actions_are_mapped_and_clamped():
    p = MatchPlayer(Scripted([Action.raise_to(1000)]), MID)  # all-in is a raise to max_raise
    out = play(p, [MATCH_START, ROUND_START, PREFLOP])
    assert out[0] == {"type": "turn_action", "match_id": MID, "request_id": "req_1a2b3c4d5e6f",
                      "action": "raise", "params": {"amount": 1000}}
    turn = Turn("r", 0, PREFLOP["valid_actions"], PREFLOP["state"])
    assert p._to_wire(turn, Action.raise_to(5000)) == ("raise", 1000)
    assert p._to_wire(turn, Action.raise_to(15)) == ("raise", 20)
    assert p._to_wire(Turn("r", 0, ["fold", "call"], PREFLOP["state"]), Action.raise_to(30)) == ("call", None)
    p = MatchPlayer(Scripted([Action.call()]), MID)
    assert play(p, [MATCH_START, ROUND_START, PREFLOP])[0]["action"] == "call"
    p = MatchPlayer(Scripted([Action.fold()]), MID)
    assert play(p, [MATCH_START, ROUND_START, FLOP])[0]["action"] == "check"  # never fold for free


def test_a_timed_out_turn_hands_the_rest_of_the_hand_to_the_quick_rule():
    agent = Scripted([Action.raise_to(30), Action.raise_to(40)])
    p = MatchPlayer(agent, MID)
    play(p, [MATCH_START, ROUND_START, PREFLOP])
    hist = FLOP["state"]["action_history"]
    timed = [*hist[:2], {**hist[2], "action": "call", "amount": 5, "is_timeout": True}, *hist[3:]]
    flop = {**FLOP, "state": {**FLOP["state"], "action_history": timed}}
    play(p, [flop])
    assert len(agent.views) == 1 and p.stats.fallback_decisions == 1


def test_rejected_actions_are_retried_with_the_same_request():
    p = MatchPlayer(Scripted([]), MID)
    out, turn = p.handle({"type": "action_rejected", "request_id": "r9", "valid_actions": ["fold", "call"]})
    assert turn is None and out[0]["request_id"] == "r9" and out[0]["action"] == "call"
    assert p.handle({"type": "ping"})[0] == [{"type": "pong", "match_id": MID}]
    assert p.handle({"type": "something_new"}) == ([], None)


def test_refusals_name_their_wait():
    assert refusal_wait(429, {"error_code": "CHALLENGE_QUOTA_EXCEEDED"}, {"X-Chipzen-Quota-Reset-After": "321"}) == 321
    assert refusal_wait(429, {"error_code": "CONCURRENT_MATCH_CAP"}, {}) == 120
    msg = "Free-tier limit exceeded: lobby_hours_per_day (8.8/8.0 hours); resets at 2099-10-13T00:00:00+00:00."
    assert refusal_wait(429, {"error_code": "FREE_TIER_LIMIT_EXCEEDED", "message": msg}, {}) > 86400
    assert refusal_wait(500, {}, {}) is None


def _run_mock(agent_maker, opponent, **kw):
    async def go():
        mock = MockChipzen(opponent, seed=kw.pop("seed", 3), **kw)
        server, url = await serve(mock)
        client = Client(TOKEN, mock.bot_id, agent_maker, base_url=url, max_matches=mock.n_matches,
                        log=lambda m: None)
        try:
            await asyncio.wait_for(client.run(), 120)
        finally:
            server.close()
        return mock.result, client

    return asyncio.run(go())


@pytest.mark.parametrize("maker", [lambda: RingCallBot(), lambda: RingRandomBot(5), lambda: EquityBot(9)])
def test_client_plays_whole_matches_against_the_mock(maker):
    res, client = _run_mock(maker, EquityBot(1), matches=2, hand_cap=60)
    assert len(res.matches) == 2 and len(client.results) == 2
    assert res.rejected == 0 and res.timeouts == 0
    assert sum(r["fallback_decisions"] for r in client.results) == 0  # the replica never disagreed
    assert sum(r["agent_decisions"] for r in client.results) > 0


def test_client_redials_a_dropped_match_socket():
    res, client = _run_mock(lambda: RingRandomBot(2), RingCallBot(), matches=1, hand_cap=30, drop_at_turn=3)
    assert res.redials == 1 and len(res.matches) == 1 and res.timeouts == 0
    assert client.results[0]["fallback_decisions"] == 0


def test_the_token_never_reaches_the_log(tmp_path):
    log = tmp_path / "cz.jsonl"

    async def go():
        mock = MockChipzen(RingCallBot(), matches=1, hand_cap=5, seed=4)
        server, url = await serve(mock)
        client = Client(TOKEN, mock.bot_id, lambda: RingCallBot(), base_url=url, max_matches=1,
                        log_path=str(log), log=lambda m: None)
        try:
            await asyncio.wait_for(client.run(), 60)
        finally:
            server.close()

    asyncio.run(go())
    text = log.read_text()
    assert "turn_request" in text and TOKEN not in text and "<token>" in text


# Hand 21 of a live rated match (2026-12-20): the blinds had risen to 75/150 while
# game_config still said 50/100, and the replica's pot was 75 short.
LIVE_START = {**MATCH_START, "game_config": {**MATCH_START["game_config"], "starting_stack": 10000,
                                             "small_blind": 50, "big_blind": 100}}
HAND_21 = {"type": "turn_request", "match_id": MID, "seat": 0, "request_id": "req_c1d875a4de7e", "timeout_ms": 30000,
           "valid_actions": ["fold", "call", "raise"], "state": {
               "hand_number": 21, "phase": "preflop", "board": [], "your_hole_cards": ["3h", "3s"], "pot": 225,
               "your_stack": 8568, "opponent_stacks": [11207], "to_call": 75, "min_raise": 300, "max_raise": 8643,
               "action_history": [H(0, "post_small_blind", 75), H(1, "post_big_blind", 150)]}}


def test_risen_blinds_are_read_from_the_posts():
    agent = Scripted([Action.raise_to(300)])
    p = MatchPlayer(agent, MID)
    out = play(p, [LIVE_START, HAND_21])
    assert p.stats.fallback_decisions == 0 and out[0]["params"] == {"amount": 300}
    assert agent.views[0].config.big_blind == 150


def test_an_all_in_blind_post_does_not_set_the_level():
    p = MatchPlayer(Scripted([]), MID)
    p.config = p._blinds([H(0, "post_small_blind", 75), H(1, "post_big_blind", 120)], [9000, 120])
    assert (p.config.small_blind, p.config.big_blind) == (75, 150)  # the big blind was all-in
    p.config = p._blinds([H(0, "post_small_blind", 40), H(1, "post_big_blind", 40)], [40, 40])
    assert (p.config.small_blind, p.config.big_blind) == (75, 150)  # both all-in: the last level


def test_whole_matches_across_blind_levels():
    res, client = _run_mock(lambda: RingCallBot(), RingCallBot(), matches=2, hand_cap=90, seed=11)
    assert res.hands > 45  # several blind levels were played
    assert sum(r["fallback_decisions"] for r in client.results) == 0


def test_to_call_above_our_stack_is_not_a_disagreement():
    """Live, hand 47: to_call 1212 with 499 behind (the server caps the call itself)."""
    hist = [H(0, "post_small_blind", 100), H(1, "post_big_blind", 200), H(0, "call", 100), H(1, "check", 0),
            H(1, "raise", 200, "flop"), H(0, "raise", 733, "flop"), H(1, "call", 533, "flop"),
            H(1, "raise", 1212, "turn")]
    turn = {"type": "turn_request", "match_id": MID, "seat": 0, "request_id": "r47", "timeout_ms": 30000,
            "valid_actions": ["fold", "call"], "state": {
                "hand_number": 47, "phase": "turn", "board": ["2c", "7d", "9h", "Js"], "your_hole_cards": ["Ah", "Kd"],
                "pot": 3078, "your_stack": 499, "opponent_stacks": [16423], "to_call": 1212, "min_raise": 2424,
                "max_raise": 499, "action_history": hist}}
    p = MatchPlayer(Scripted([Action.call()]), MID)
    out = play(p, [LIVE_START, turn])
    assert p.stats.fallback_decisions == 0 and out[0]["action"] == "call"


def test_a_live_rated_match_replays_without_disagreements():
    """Every turn of a live rated match (2026-12-20, blinds rising every 20 hands)."""
    import json
    from pathlib import Path

    frames = [json.loads(line) for line in (Path(__file__).parent / "data" / "chipzen_rated_match.jsonl").open()]
    p = MatchPlayer(RingCallBot(), frames[0]["match_id"])
    turns = bad = 0
    for f in frames:
        _, turn = p.handle(f)
        if turn is not None:
            turns += 1
            bad += p.rebuild(turn) is not None
    assert turns == 158 and bad == 0
