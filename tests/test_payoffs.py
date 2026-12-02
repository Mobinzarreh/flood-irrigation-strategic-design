import numpy as np
import pytest

from irrigation_game import params, payoffs, published


@pytest.mark.parametrize("key", list(published.TABLE1))
def test_table1_matches_published(key):
    player, profile = key
    strategies = tuple(1 if part[0] == "C" else 0 for part in profile.split(","))
    for topo in params.TOPOLOGIES:
        assert payoffs.payoff(topo, player, strategies) == published.TABLE1[key][topo.name]


def test_independent_payoff():
    assert payoffs.independent_npv() == pytest.approx(-9231.94, abs=0.01)
    assert payoffs.payoff(params.LINEAR, 1, (0, 1, 1)) == 5769


def test_cooperation_impact_is_one_when_alone():
    for topo in params.TOPOLOGIES:
        assert payoffs.cooperation_impact(topo.alpha, topo.beta, 0) == 1


def test_independent_payoff_does_not_depend_on_others():
    for topo in params.TOPOLOGIES:
        V = payoffs.payoff_tensor(topo)
        assert np.all(V[0, :, :, 0] == V[0, 0, 0, 0])
        assert np.all(V[:, 0, :, 1] == V[0, 0, 0, 1])
        assert np.all(V[:, :, 0, 2] == V[0, 0, 0, 2])


def test_stag_hunt_structure():
    """Both all-collaborate and all-independent are Nash equilibria in every topology."""
    for topo in params.TOPOLOGIES:
        V = payoffs.payoff_tensor(topo)
        for i in range(3):
            deviate_from_c = [1, 1, 1]
            deviate_from_c[i] = 0
            deviate_from_i = [0, 0, 0]
            deviate_from_i[i] = 1
            assert V[1, 1, 1, i] > V[tuple(deviate_from_c) + (i,)]
            assert V[0, 0, 0, i] > V[tuple(deviate_from_i) + (i,)]
