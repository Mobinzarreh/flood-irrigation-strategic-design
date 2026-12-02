from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irrigation_game import abm, legacy, params, payoffs

DATA = Path(__file__).parent / "data"
REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "original_abm_outputs"


@pytest.mark.parametrize("topology", list(legacy.SCENARIO_LETTER))
def test_replays_original_runs_exactly(topology):
    """2,000 randomly drawn runs of the original July 2024 simulation, reproduced bit for bit."""
    sample = pd.read_csv(DATA / "original_runs_sample.csv")
    sample = sample[sample.topology == topology]
    r = abm.simulate(
        legacy.abm_2024_tensor(topology),
        sample[["init_p1", "init_p2", "init_p3"]].to_numpy(),
        sample.seed.to_numpy(),
    )
    assert np.array_equal(r.final, sample[["final_p1", "final_p2", "final_p3"]].to_numpy())


@pytest.mark.parametrize("topology", ["Linear", "Star"])
def test_fig3_curve_matches_original(topology):
    init, seeds = abm.initial_conditions(100)
    r = abm.simulate(legacy.fig3_tensor(topology), init, seeds, eps=1e-20, record_cpc=True)
    original = pd.read_csv(REFERENCE / f"cpc_{topology.lower()}.csv")[["Player1", "Player2", "Player3"]].to_numpy()
    assert r.cpc.shape == original.shape
    assert np.array_equal(r.cpc, original)


def test_runs_end_in_a_pure_equilibrium():
    init, seeds = abm.initial_conditions(5)
    r = abm.simulate(payoffs.payoff_tensor(params.BUS), init, seeds)
    assert np.all((r.final == 0).all(axis=1) | (r.final == 1).all(axis=1))
    assert np.all(r.rounds < 3000)


def test_extreme_starts_stay_put():
    init = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    r = abm.simulate(payoffs.payoff_tensor(params.STAR), init, np.array([0, 0]))
    assert np.array_equal(r.final, init)
    assert np.array_equal(r.rounds, [0, 0])


def test_initial_conditions_grid():
    init, seeds = abm.initial_conditions(3)
    assert init.shape == (1331 * 3, 3)
    assert set(np.round(np.unique(init), 10)) == set(np.round(np.linspace(0, 1, 11), 10))
    assert np.array_equal(np.unique(seeds), [0, 1, 2])
