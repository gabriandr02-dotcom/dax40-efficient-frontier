"""Checks on the portfolio maths, using hand-computed cases and simulated data."""

import numpy as np
import pytest

from dax40_frontier import portfolio as pf
from dax40_frontier.data import simulate

RF = 0.02


@pytest.fixture(scope="module")
def market():
    return pf.annualised_moments(simulate(n_stocks=15).returns)


def random_long_only(n, count=5000):
    return np.random.default_rng(1).dirichlet(np.full(n, 0.3), size=count)


def test_moments_match_hand_calculation():
    mu, sigma = pf.annualised_moments([[0.01, 0.00], [0.03, 0.04]], days=100)
    assert mu == pytest.approx([2.0, 2.0])
    assert sigma == pytest.approx(np.array([[0.02, 0.04], [0.04, 0.08]]))


def test_uncorrelated_assets_match_hand_calculation():
    # Variances 0.04 and 0.01: GMV weights are proportional to 25 and 100
    mu, sigma = np.array([0.10, 0.06]), np.diag([0.04, 0.01])
    assert pf.gmv_unconstrained(sigma) == pytest.approx([0.2, 0.8])
    assert pf.gmv_long_only(sigma) == pytest.approx([0.2, 0.8], abs=1e-6)
    # Tangency weights are proportional to 0.08/0.04 = 2 and 0.04/0.01 = 4
    assert pf.tangency_unconstrained(mu, sigma, RF) == pytest.approx([1 / 3, 2 / 3])
    assert pf.tangency_long_only(mu, sigma, RF) == pytest.approx([1 / 3, 2 / 3], abs=1e-6)


def test_long_only_weights_are_valid(market):
    mu, sigma = market
    _, _, frontier = pf.frontier_long_only(mu, sigma, 20)
    for w in [pf.gmv_long_only(sigma), pf.tangency_long_only(mu, sigma, RF), *frontier]:
        assert w.sum() == pytest.approx(1)
        assert w.min() >= 0


def test_gmv_long_only_satisfies_optimality_conditions(market):
    # Held assets share the same marginal variance; excluded ones have a higher one
    _, sigma = market
    w = pf.gmv_long_only(sigma)
    marginal, variance = sigma @ w, w @ sigma @ w
    assert marginal[w > 1e-6] == pytest.approx(variance, rel=1e-4)
    assert (marginal >= variance * (1 - 1e-4)).all()


def test_no_random_portfolio_beats_the_optimal_ones(market):
    mu, sigma = market
    w = random_long_only(len(mu))
    vols = np.sqrt(np.einsum("ij,jk,ik->i", w, sigma, w))
    sharpes = (w @ mu - RF) / vols
    assert vols.min() >= pf.portfolio_volatility(pf.gmv_long_only(sigma), sigma)
    assert sharpes.max() <= pf.sharpe_ratio(pf.tangency_long_only(mu, sigma, RF), mu, sigma, RF)


def test_long_only_tangency_is_the_best_point_of_the_frontier(market):
    mu, sigma = market
    vols, rets, _ = pf.frontier_long_only(mu, sigma, 200)
    best = pf.sharpe_ratio(pf.tangency_long_only(mu, sigma, RF), mu, sigma, RF)
    grid_best = ((rets - RF) / vols).max()
    assert grid_best <= best + 1e-6
    assert grid_best == pytest.approx(best, rel=1e-3)


def test_unconstrained_portfolios_lie_on_the_frontier(market):
    mu, sigma = market
    for w in [pf.gmv_unconstrained(sigma), pf.tangency_unconstrained(mu, sigma, RF)]:
        expected = pf.frontier_unconstrained(mu, sigma, [pf.portfolio_return(w, mu)])
        assert pf.portfolio_volatility(w, sigma) == pytest.approx(expected[0])


def test_allowing_short_sales_never_increases_risk(market):
    mu, sigma = market
    vols, rets, _ = pf.frontier_long_only(mu, sigma, 30)
    assert (pf.frontier_unconstrained(mu, sigma, rets) <= vols + 1e-8).all()


def test_impossible_requests_raise_an_error(market):
    mu, sigma = market
    with pytest.raises(ValueError):
        pf.min_variance_for_target(mu, sigma, mu.max() + 0.01)
    with pytest.raises(ValueError):
        pf.tangency_long_only(mu, sigma, rf=mu.max() + 0.01)
    with pytest.raises(ValueError):
        pf.tangency_unconstrained(mu, sigma, rf=mu.max() + 10)
