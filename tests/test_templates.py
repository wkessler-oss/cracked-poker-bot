"""Template replicas: legal play, distinct styles, and the classifier telling
the distinctive ones apart."""
import random
import sys
from pathlib import Path

import pytest

from pokerbot.multiway.arena import ring_match
from pokerbot.multiway.bots import EquityBot
from pokerbot.multiway.templates import TEMPLATE_NAMES, TEMPLATES, TemplateBot, preflop_rank, with_params
from pokerbot.opponents.archetype import classify
from pokerbot.opponents.store import OpponentStore

sys.path.insert(0, str(Path(__file__).parent))
from test_opponents import _play  # noqa: E402


@pytest.fixture(scope="module")
def store():
    """About 600 hands per replica, six-handed, tables drawn from all seven."""
    st = OpponentStore()
    names = list(TEMPLATES)
    rng = random.Random(11)
    for g in range(7):
        six = rng.sample(names, 6)
        st.add_records(_play([TemplateBot(n, seed=rng.randrange(2**31)) for n in six], six, 100, seed=200 + g))
    return st


def test_preflop_rank_orders_classes():
    r = preflop_rank()
    aces, sevens_deuce_off = 12, 91 + 5 * 4 // 2 + 0  # AA; 72o (hi=5, lo=0)
    assert r[aces] == pytest.approx(1.0)
    assert r[sevens_deuce_off] < 0.05
    assert len(set(r)) == 169


def test_every_replica_has_a_style_and_plays_legally(store):
    # The fixture's hands ran through the real table state: an illegal action raises.
    seen = dict(store.names())
    assert set(seen) == set(TEMPLATES)
    assert all(h >= 400 for h in seen.values())


def test_styles_are_ordered(store):
    v = lambda n, s, st=0: store.estimate(n, s, st).raw
    assert v("rock", "vpip") < v("shark", "vpip") < v("gambler", "vpip")
    assert v("calling_station", "pfr") < v("rock", "pfr")
    assert v("calling_station", "open_limp") > 0.3 and v("shark", "open_limp") == 0
    assert v("gambler", "aggression", 1) > 2 * v("calling_station", "aggression", 1)
    assert v("bluffer", "aggression", 1) > v("rock", "aggression", 1)


@pytest.mark.parametrize("name", ["calling_station", "gambler", "rock"])
def test_distinctive_templates_are_classified(store, name):
    post = classify(store, name)
    assert max(post, key=post.get) == name


def test_llmish_is_not_confidently_a_template(store):
    post = classify(store, "llmish")
    assert max(v for k, v in post.items() if k != "unknown") < 0.6


def test_with_params_and_pool_field():
    tight = with_params("shark", vpip=0.1, pfr=0.08)
    assert tight.vpip == 0.1 and tight.value == TEMPLATES["shark"].value
    pool = [TemplateBot(n, seed=i) for i, n in enumerate(TEMPLATE_NAMES)] + [TemplateBot("llmish", seed=9)]
    r = ring_match(EquityBot(1), pool, deals=4, seed=3, pick=5)
    assert len(r.per_deal) == 4


PREFLOP_FIELDS = ("vpip", "pfr", "limp", "open_bb", "three_bet", "four_bet")


def test_fitted_devfun_templates_change_only_postflop_play():
    from pokerbot.multiway.templates import DEVFUN, DEVFUN_FIT

    for name, style in DEVFUN_FIT.items():
        old = DEVFUN[name.replace("dfx_", "df_")]
        assert all(getattr(style, f) == getattr(old, f) for f in PREFLOP_FIELDS if name != "dfx_hyper")
        assert style.call_base > old.call_base or name == "dfx_fish"  # they give up more (fish less so)


def _facing_flop_bet(hole, board):
    from pokerbot.cards import cards_from_str
    from pokerbot.game import Action
    from pokerbot.multiway.table import TableConfig, TableState

    rest = [c for c in range(52) if c not in cards_from_str(hole + board)]
    s = TableState.new_hand(TableConfig(), [10000] * 2, 0, [tuple(cards_from_str(hole)), tuple(rest[:2])],
                            tuple(cards_from_str(board)) + tuple(rest[2:4]))
    s.apply(Action.call())  # the button limps, the big blind checks
    s.apply(Action.call())
    s.apply(Action.raise_to(20))  # the big blind bets half the pot on the flop
    return s


def test_fitted_tag_folds_a_middle_pair_the_old_tag_calls():
    from pokerbot.multiway.arena import masked_view

    s = _facing_flop_bet("8s9c", "9dKh3c")  # second pair, no draw
    calls = {}
    for name in ("df_tag", "dfx_tag"):
        bot = TemplateBot(name, seed=1)
        bot.new_hand(s.to_act, 2, 0)
        calls[name] = bot.act(masked_view(s, s.to_act)).kind.name
    assert calls == {"df_tag": "CALL", "dfx_tag": "FOLD"}


def test_street_tax_is_off_by_default():
    from pokerbot.multiway.templates import Style

    assert Style().street_tax == 0.0
