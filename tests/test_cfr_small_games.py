import pytest

from pokerbot.cfr.exploitability import exploitability, expected_value
from pokerbot.cfr.games import Kuhn, Leduc
from pokerbot.cfr.mccfr import ExternalSamplingMCCFR, table_policy, uniform_policy


def test_uniform_exploitability_matches_published_values():
    # OpenSpiel NashConv: Kuhn 0.91667, Leduc 4.74722 (exploitability = half).
    assert exploitability(Kuhn(), uniform_policy(Kuhn())) == pytest.approx(11 / 24)
    assert exploitability(Leduc(), uniform_policy(Leduc())) == pytest.approx(4.747222 / 2, abs=1e-5)


def test_known_kuhn_equilibrium_is_unexploitable():
    a = 0.2  # any alpha in [0, 1/3] gives a Nash equilibrium
    bet_first = {0: a, 1: 0.0, 2: 3 * a}
    call_after_check_bet = {0: 0.0, 1: a + 1 / 3, 2: 1.0}
    p2_bet_after_check = {0: 1 / 3, 1: 0.0, 2: 1.0}
    p2_call = {0: 0.0, 1: 1 / 3, 2: 1.0}
    g = Kuhn()

    def policy(s):
        card = s[0][g.player(s)]
        q = {"": bet_first, "pb": call_after_check_bet, "p": p2_bet_after_check, "b": p2_call}[s[1]][card]
        return [1 - q, q]

    assert exploitability(g, policy) == pytest.approx(0.0, abs=1e-12)
    assert expected_value(g, policy) == pytest.approx(-1 / 18)


@pytest.mark.parametrize("weighting", ["uniform", "linear"])
def test_mccfr_converges_on_kuhn(weighting):
    g = Kuhn()
    s = ExternalSamplingMCCFR(g, seed=3, weighting=weighting)
    s.iterate(30000)
    pol = table_policy(g, s.average_strategy())
    assert exploitability(g, pol) < 0.01
    assert expected_value(g, pol) == pytest.approx(-1 / 18, abs=0.01)


def test_mccfr_converges_on_leduc():
    g = Leduc()
    s = ExternalSamplingMCCFR(g, seed=3)
    s.iterate(2000)
    early = exploitability(g, table_policy(g, s.average_strategy()))
    s.iterate(18000)
    late = exploitability(g, table_policy(g, s.average_strategy()))
    assert late < early and late < 0.15
