import random
from pathlib import Path

import pytest

from pokerbot.multiway.arena import masked_view
from pokerbot.multiway.bots import EquityBot, RingCallBot, RingRaiseBot, ShoveBot
from pokerbot.multiway.table import TableConfig, TableState
from pokerbot.opponents.archetype import classify, classify_counts
from pokerbot.opponents.features import hand_features, record_from_state, size_bucket
from pokerbot.opponents.store import OpponentStore


def _play(agents, names, hands, seed):
    """Records of locally played hands (button rotating, stacks reset)."""
    rng = random.Random(seed)
    n = len(agents)
    out = []
    for h in range(hands):
        cards = rng.sample(range(52), 2 * n + 5)
        button = h % n
        s = TableState.new_hand(TableConfig(10, 20), [2000] * n, button,
                                [tuple(cards[2 * i:2 * i + 2]) for i in range(n)], tuple(cards[2 * n:]))
        for d, a in enumerate(agents):
            a.new_hand(d, n, button)
        while not s.finished:
            s.apply(agents[s.to_act].act(masked_view(s, s.to_act)))
        out.append(record_from_state(s, names, f"h{seed}-{h}"))
    return out


def _rec(actions, positions=("BTN", "SB", "BB"), net=None, shown=None, board=("2c", "3d", "4h")):
    names = ["a", "b", "c"][: len(positions)]
    return {"hand_id": "x", "players": [{"seat": i, "name": names[i], "stack": 2000, "position": p}
                                        for i, p in enumerate(positions)],
            "actions": actions, "board": list(board), "shown": shown or {}, "net": net or {}, "replica_ok": True}


def test_features_of_a_simple_hand():
    """BTN opens, SB folds, BB 3-bets, BTN calls; flop: BB c-bets, BTN folds."""
    acts = [
        {"street": 0, "seat": 0, "action": "raise", "frac": 0.6, "raise_index": 0, "to_call": 20},
        {"street": 0, "seat": 1, "action": "fold", "raise_index": 1, "to_call": 50},
        {"street": 0, "seat": 2, "action": "raise", "frac": 0.8, "raise_index": 1, "to_call": 40},
        {"street": 0, "seat": 0, "action": "call", "raise_index": 2, "to_call": 120},
        {"street": 1, "seat": 2, "action": "raise", "frac": 0.5, "raise_index": 0, "to_call": 0},
        {"street": 1, "seat": 0, "action": "fold", "raise_index": 1, "to_call": 200},
    ]
    f = hand_features(_rec(acts, net={0: -180, 1: -10, 2: 190}))
    a, b, c = f["a"], f["b"], f["c"]
    assert a.counts[("vpip", 0)] == [1, 1] and a.counts[("pfr", 0)] == [1, 1]
    assert a.counts[("open_raise", 0)] == [1, 1]
    assert b.counts[("vpip", 0)] == [1, 0] and b.counts[("fold_to_steal", 0)] == [1, 1]
    assert c.counts[("three_bet", 0)] == [1, 1] and c.counts[("fold_to_steal", 0)] == [1, 0]
    assert a.counts[("fold_to_three_bet", 0)] == [1, 0]
    assert c.counts[("cbet", 1)] == [1, 1] and a.counts[("fold_to_cbet", 1)] == [1, 1]
    assert a.counts[("wtsd", -1)] == [1, 0]
    assert a.line_str() == "P:B0.6,C|F:F" and c.line_str() == "P:R0.8|F:B0.5"
    assert (1, "<0.6") in c.sizes


def test_store_is_idempotent_and_shrinks_toward_the_prior(tmp_path):
    path = tmp_path / "opp.db"
    store = OpponentStore(str(path), exclude={"me"})
    recs = _play([RingCallBot(), RingRaiseBot(0.7), EquityBot(1)], ["station", "maniac", "me"], 60, seed=1)
    assert store.add_records(recs) == 60
    assert store.add_records(recs) == 0  # already stored
    assert [n for n, _ in store.names()] and "me" not in dict(store.names())
    store.close()
    store = OpponentStore(str(path))  # persists across restarts
    assert store.hands_seen("station") == 60
    e = store.estimate("station", "pfr", 0)
    assert e.successes == 0 and e.opportunities == 60
    assert 0 < e.value < e.prior  # pulled toward the prior, not to zero
    assert e.confidence == pytest.approx(60 / 80)
    fresh = store.estimate("nobody", "vpip", 0)
    assert fresh.opportunities == 0 and fresh.value == fresh.prior


def test_stats_separate_styles():
    store = OpponentStore()
    recs = _play([RingCallBot(), RingRaiseBot(0.7, max_raises=4), EquityBot(2), ShoveBot(3)],
                 ["station", "maniac", "equity", "shover"], 400, seed=2)
    store.add_records(recs)
    v = lambda n, s, st=0: store.estimate(n, s, st).value
    assert v("station", "vpip") > 0.9 and v("station", "pfr") < 0.05
    assert v("maniac", "pfr") > 0.9
    assert v("equity", "vpip") < v("station", "vpip")
    assert store.estimate("station", "aggression", 1).value < 0.05
    assert store.size_histogram("maniac", 1)  # it bets after the flop
    assert store.showdowns("station")


def test_archetypes():
    store = OpponentStore()
    recs = _play([RingCallBot(), RingRaiseBot(0.7, max_raises=4), EquityBot(4), RingCallBot()],
                 ["station", "maniac", "equity", "station2"], 300, seed=3)
    store.add_records(recs)
    post = classify(store, "station")
    assert max(post, key=post.get) == "calling_station" and post["calling_station"] > 0.9
    assert max(classify(store, "maniac"), key=classify(store, "maniac").get) in ("gambler", "bluffer")
    # With no data the flat "unknown" profile keeps its prior.
    empty = classify_counts({s: (0, 0) for s in ("vpip", "pfr")}, {"vpip": 0.3, "pfr": 0.2})
    assert empty["unknown"] == pytest.approx(0.3)


def test_live_fixture_feeds_the_store():
    from pokerbot.openpoker.records import parse_log

    with open(Path(__file__).parent / "data" / "openpoker_live_2026-12-19.jsonl") as f:
        rec = parse_log(f)
    store = OpponentStore(exclude={"wkbot"})
    assert store.add_records(rec.records) >= 4
    names = dict(store.names())
    assert "wkbot" not in names and "Primus" in names
    assert store.estimate("Primus", "vpip", 0).opportunities >= 4


def test_size_buckets():
    assert size_bucket(0.33) == "<0.4" and size_bucket(1.0) == "<1.15" and size_bucket(3.0) == ">1.7"
    assert size_bucket(5.0, all_in=True) == "allin"
