import numpy as np
import pytest

from dax_frontier import portfolio as pf


def test_gmv_long_only_is_feasible_and_optimal(synthetic_moments):
    m = synthetic_moments
    w = pf.min_variance_long_only(m)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all()
    assert pf.kkt_violation(m, w) < 1e-5


def test_matches_unconstrained_when_no_short_is_needed():
    # With no correlation the unconstrained GMV is already long-only.
    m = pf.Moments(np.array([0.05, 0.10, 0.15]), np.diag([0.04, 0.05, 0.06]), rf=0.01)
    assert np.allclose(pf.min_variance_long_only(m), pf.gmv_unconstrained(m), atol=1e-6)


def test_frontier_points_are_optimal(synthetic_moments):
    m = synthetic_moments
    f = pf.frontier_long_only(m, 25)
    assert np.allclose(f.weights.sum(axis=1), 1.0)
    assert (f.weights >= -1e-12).all()
    assert np.allclose(f.ret, f.targets, atol=1e-6)
    for w, t in zip(f.weights, f.targets):
        assert pf.kkt_violation(m, w, t) < 1e-5


def test_frontier_volatility_is_increasing(synthetic_moments):
    f = pf.frontier_long_only(synthetic_moments, 40)
    assert np.all(np.diff(f.vol) >= -1e-9)


def test_long_only_is_never_better_than_unconstrained(synthetic_moments):
    m = synthetic_moments
    f = pf.frontier_long_only(m, 20)
    k = pf._constants(m)
    vol_u = np.sqrt((k.A * f.ret**2 - 2 * k.B * f.ret + k.C) / k.D)
    assert (f.vol >= vol_u - 1e-9).all()


def test_tangency_long_only_beats_random_portfolios(synthetic_moments):
    m = synthetic_moments
    w = pf.tangency_long_only(m)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all()
    best = m.stats(w)[2]
    rng = np.random.default_rng(1)
    for _ in range(3000):
        r = rng.dirichlet(np.ones(m.n) * rng.uniform(0.1, 2))
        assert m.stats(r)[2] <= best + 1e-9


def test_tangency_matches_grid_refinement_used_in_the_r_script(synthetic_moments):
    """Re-implement the R logic (best grid point, then a fine grid) and compare."""
    m = synthetic_moments
    f = pf.frontier_long_only(m, 60)
    sharpe = (f.ret - m.rf) / f.vol
    best = int(np.argmax(sharpe))
    fine = np.linspace(f.targets[max(0, best - 1)], f.targets[min(59, best + 1)], 41)
    cand = [pf.min_variance_long_only(m, t) for t in fine]
    r_style = max(m.stats(w)[2] for w in cand)
    exact = m.stats(pf.tangency_long_only(m))[2]
    assert exact >= r_style - 1e-9
    assert exact - r_style < 1e-4


def test_no_asset_above_risk_free_rate_raises():
    m = pf.Moments(np.array([0.01, 0.015]), np.diag([0.04, 0.05]), rf=0.05)
    with pytest.raises(pf.OptimisationError):
        pf.tangency_long_only(m)
