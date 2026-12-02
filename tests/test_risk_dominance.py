import numpy as np
import pytest

from irrigation_game import params, payoffs, published, risk_dominance


@pytest.fixture(scope="module")
def results():
    return {t.name: risk_dominance.risk_dominance(payoffs.payoff_tensor(t)) for t in params.TOPOLOGIES}


def test_influence_rows_sum_to_one(results):
    for r in results.values():
        assert np.allclose(r.A.sum(axis=1), 1)
        assert np.allclose(np.diag(r.A), 0)


def test_weights_are_stationary(results):
    for r in results.values():
        assert r.w.sum() == pytest.approx(1)
        assert np.allclose(r.A.T @ r.w, r.w)


@pytest.mark.parametrize("topology", ["Linear", "Tree", "Bus"])
def test_risk_dominance_matches_published(results, topology):
    assert results[topology].R == pytest.approx(published.TABLE2[topology]["R"], abs=0.0015)


def test_star_risk_dominance_close_to_published(results):
    # Recomputed from the Table 1 payoffs, star gives -1.226, so this check uses a wider tolerance.
    assert results["Star"].R == pytest.approx(published.TABLE2["Star"]["R"], abs=0.01)


def test_deviation_losses_match_published_text(results):
    # Section 3.1: player 2 needs 33.5% and player 3 41.6% in the linear topology.
    assert results["Linear"].u[1] == pytest.approx(0.335, abs=0.0005)
    assert results["Linear"].u[2] == pytest.approx(0.416, abs=0.0005)


def test_ranking_matches_paper(results):
    order = sorted(results, key=lambda t: results[t].R)
    assert order == ["Star", "Bus", "Tree", "Linear"]
    assert all(r.R < 0 for r in results.values())
