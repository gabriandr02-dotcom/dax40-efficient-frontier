"""Markowitz portfolio maths: moments, efficient frontiers and key portfolios.

Notation: mu = annualised mean returns, sigma = annualised covariance matrix,
w = portfolio weights (always summing to 1), rf = annual risk-free rate.
"""

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


def annualised_moments(returns, days=TRADING_DAYS):
    """Mean vector and covariance matrix of daily returns, both times `days`."""
    r = np.asarray(returns, dtype=float)
    return r.mean(axis=0) * days, np.cov(r, rowvar=False) * days


def portfolio_return(w, mu):
    return float(np.dot(w, mu))


def portfolio_volatility(w, sigma):
    return float(np.sqrt(w @ sigma @ w))


def sharpe_ratio(w, mu, sigma, rf):
    return (portfolio_return(w, mu) - rf) / portfolio_volatility(w, sigma)


# ---- Short selling allowed: closed-form solutions ------------------------

def gmv_unconstrained(sigma):
    """Global minimum variance: sigma^-1 * 1, rescaled to sum to 1."""
    x = np.linalg.solve(sigma, np.ones(len(sigma)))
    return x / x.sum()


def tangency_unconstrained(mu, sigma, rf):
    """Maximum Sharpe ratio: sigma^-1 * (mu - rf), rescaled to sum to 1."""
    x = np.linalg.solve(sigma, mu - rf)
    if x.sum() <= 0:
        # rf is above the GMV return: rescaling would give the *minimum* Sharpe
        raise ValueError("No tangency portfolio: rf is not below the GMV return.")
    return x / x.sum()


def frontier_unconstrained(mu, sigma, targets):
    """Lowest volatility for each target return (Merton's A, B, C formula)."""
    one = np.ones(len(mu))
    inv_one, inv_mu = np.linalg.solve(sigma, one), np.linalg.solve(sigma, mu)
    a, b, c = one @ inv_one, one @ inv_mu, mu @ inv_mu
    targets = np.asarray(targets, dtype=float)
    return np.sqrt((a * targets**2 - 2 * b * targets + c) / (a * c - b**2))


# ---- Long-only: quadratic programming ------------------------------------

def _min_variance_long_only(sigma, constraints, x0):
    """Minimise x' sigma x subject to x >= 0 and linear equalities (row, value)."""
    scale = np.trace(sigma) / len(sigma)  # brings the objective close to 1
    s = sigma / scale
    result = minimize(
        lambda x: x @ s @ x,
        x0,
        jac=lambda x: 2 * s @ x,
        method="SLSQP",
        bounds=[(0, None)] * len(sigma),
        constraints=[
            {"type": "eq", "fun": lambda x, r=row, v=value: r @ x - v,
             "jac": lambda x, r=row: r}
            for row, value in constraints
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Optimisation failed: {result.message}")
    x = np.where(result.x < 1e-8, 0.0, result.x)
    return x / x.sum()


def gmv_long_only(sigma):
    n = len(sigma)
    return _min_variance_long_only(sigma, [(np.ones(n), 1.0)], np.full(n, 1 / n))


def min_variance_for_target(mu, sigma, target):
    """Long-only portfolio with the lowest variance and expected return `target`."""
    n = len(mu)
    if not mu.min() <= target <= mu.max():
        raise ValueError("Target return is outside the range of the assets.")
    # Start from a feasible mix of the lowest- and highest-return assets
    x0, spread = np.zeros(n), mu.max() - mu.min()
    share = (target - mu.min()) / spread
    x0[mu.argmin()], x0[mu.argmax()] = 1 - share, share
    return _min_variance_long_only(sigma, [(np.ones(n), 1.0), (mu, target)], x0)


def tangency_long_only(mu, sigma, rf):
    """Long-only portfolio with the maximum Sharpe ratio.

    The Sharpe ratio does not change if w is multiplied by a constant. So we can
    fix the excess return at 1, minimise the variance (a convex problem), and
    rescale the solution so that the weights sum to 1.
    """
    excess = mu - rf
    best = excess.argmax()
    if excess[best] <= 0:
        raise ValueError("No tangency portfolio: no asset returns more than rf.")
    x0 = np.zeros(len(mu))
    x0[best] = 1 / excess[best]
    return _min_variance_long_only(sigma, [(excess, 1.0)], x0)


def frontier_long_only(mu, sigma, n_points=60):
    """Efficient long-only portfolios, from the GMV to the highest-return asset.

    Returns (volatilities, returns, weights), with one row of weights per point.
    """
    start = portfolio_return(gmv_long_only(sigma), mu)
    targets = np.linspace(start, mu.max() - 1e-6, n_points)
    weights = np.array([min_variance_for_target(mu, sigma, t) for t in targets])
    vols = np.array([portfolio_volatility(w, sigma) for w in weights])
    return vols, weights @ mu, weights
