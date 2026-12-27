import numpy as np

from dax_frontier import portfolio as pf


def test_two_assets_match_hand_calculation():
    # Uncorrelated assets: GMV weights are proportional to 1 / variance.
    m = pf.Moments(np.array([0.10, 0.20]), np.diag([0.04, 0.09]), rf=0.02)
    w = pf.gmv_unconstrained(m)
    assert np.allclose(w, [0.09 / 0.13, 0.04 / 0.13])


def test_weights_sum_to_one(synthetic_moments):
    for w in (pf.gmv_unconstrained(synthetic_moments), pf.tangency_unconstrained(synthetic_moments)):
        assert np.isclose(w.sum(), 1.0)


def test_frontier_matches_direct_solution(synthetic_moments):
    """The closed-form frontier volatility equals the one from solving the KKT system."""
    m = synthetic_moments
    grid, vol = pf.frontier_unconstrained(m, 15)
    one = np.ones(m.n)
    for target, v in zip(grid, vol):
        kkt = np.block([[2 * m.sigma, one[:, None], m.mu[:, None]],
                        [one[None, :], np.zeros((1, 2))],
                        [m.mu[None, :], np.zeros((1, 2))]])
        rhs = np.concatenate([np.zeros(m.n), [1.0, target]])
        w = np.linalg.solve(kkt, rhs)[: m.n]
        assert np.isclose(np.sqrt(w @ m.sigma @ w), v, rtol=1e-9)


def test_gmv_is_frontier_minimum(synthetic_moments):
    m = synthetic_moments
    grid, vol = pf.frontier_unconstrained(m, 200)
    _, vol_gmv, _ = m.stats(pf.gmv_unconstrained(m))
    assert vol.min() >= vol_gmv - 1e-12


def test_tangency_has_the_highest_sharpe(synthetic_moments):
    m = synthetic_moments
    best = m.stats(pf.tangency_unconstrained(m))[2]
    rng = np.random.default_rng(0)
    for _ in range(2000):
        w = rng.normal(size=m.n)
        w /= w.sum()
        assert m.stats(w)[2] <= best + 1e-9
