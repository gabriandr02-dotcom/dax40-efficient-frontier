"""Mean-variance optimisation.

Two frontiers, as in the R script:

* unconstrained (short selling allowed): closed-form Markowitz solution;
* long-only (0 <= w <= 1): quadratic programming, solved with SLSQP.

Everything is annualised: mean x 252 and covariance x 252.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
_SCALE = 1e2  # rescaled variance: SLSQP stalls with the raw 1e-2 magnitudes and with 1e4


@dataclass(frozen=True)
class Moments:
    """Annualised expected returns and covariance of the assets."""

    mu: np.ndarray
    sigma: np.ndarray
    rf: float

    @classmethod
    def from_returns(cls, returns: pd.DataFrame, rf: float, days: int = TRADING_DAYS) -> "Moments":
        return cls(returns.mean().to_numpy() * days, returns.cov().to_numpy() * days, rf)

    @property
    def n(self) -> int:
        return len(self.mu)

    @property
    def vol(self) -> np.ndarray:
        return np.sqrt(np.diag(self.sigma))

    def stats(self, w: np.ndarray) -> tuple[float, float, float]:
        """Annual return, annual volatility and Sharpe ratio of weights ``w``."""
        ret = float(self.mu @ w)
        vol = float(np.sqrt(w @ self.sigma @ w))
        return ret, vol, (ret - self.rf) / vol


# ---------------------------------------------------------------------------
# Unconstrained (closed form)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Constants:
    A: float
    B: float
    C: float
    D: float


def _constants(m: Moments) -> _Constants:
    one = np.ones(m.n)
    x1 = np.linalg.solve(m.sigma, one)
    xm = np.linalg.solve(m.sigma, m.mu)
    A, B, C = one @ x1, one @ xm, m.mu @ xm
    return _Constants(A, B, C, A * C - B**2)


def gmv_unconstrained(m: Moments) -> np.ndarray:
    x1 = np.linalg.solve(m.sigma, np.ones(m.n))
    return x1 / x1.sum()


def tangency_unconstrained(m: Moments) -> np.ndarray:
    z = np.linalg.solve(m.sigma, m.mu - m.rf)
    return z / z.sum()


def frontier_unconstrained(m: Moments, n_points: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Return (grid of expected returns, volatility on the frontier)."""
    k = _constants(m)
    grid = np.linspace(k.B / k.A, m.mu.max() * 1.3, n_points)
    vol = np.sqrt((k.A * grid**2 - 2 * k.B * grid + k.C) / k.D)
    return grid, vol


# ---------------------------------------------------------------------------
# Long-only (quadratic programming)
# ---------------------------------------------------------------------------

class OptimisationError(RuntimeError):
    pass


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.where(np.abs(w) < 1e-8, 0.0, w)
    return w / w.sum()


def _qp(sigma: np.ndarray, constraints: list[dict], x0: np.ndarray) -> np.ndarray:
    S = sigma * _SCALE
    res = minimize(lambda x: x @ S @ x, x0, jac=lambda x: 2 * S @ x,
                   bounds=[(0, None)] * len(x0), constraints=constraints,
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 3000})
    if not res.success:
        raise OptimisationError(res.message)
    return res.x


def min_variance_long_only(m: Moments, target: float | None = None,
                           x0: np.ndarray | None = None) -> np.ndarray:
    """Minimum-variance long-only portfolio, optionally with a target return."""
    n = m.n
    one = np.ones(n)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: one}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: m.mu @ w - target, "jac": lambda w: m.mu})
    starts = [x0] if x0 is not None else []
    starts.append(one / n)
    last: Exception | None = None
    for s in starts:
        try:
            return _clean(_qp(m.sigma, cons, s))
        except OptimisationError as exc:   # try the next starting point
            last = exc
    raise OptimisationError(f"Long-only QP failed (target={target}): {last}")


def tangency_long_only(m: Moments) -> np.ndarray:
    """Maximum-Sharpe long-only portfolio.

    Uses the convex reformulation  min y'Σy  s.t. (μ - rf)'y = 1, y >= 0,
    with w = y / sum(y). It is exact, so no grid refinement is needed.
    """
    excess = m.mu - m.rf
    if not (excess > 0).any():
        raise OptimisationError("No asset has an expected return above the risk-free rate.")
    cons = [{"type": "eq", "fun": lambda y: excess @ y - 1.0, "jac": lambda y: excess}]
    x0 = np.where(excess > 0, 1.0, 0.0)
    x0 = x0 / (excess @ x0)
    return _clean(_qp(m.sigma, cons, x0))


@dataclass(frozen=True)
class Frontier:
    targets: np.ndarray    # target returns used on the grid
    weights: np.ndarray    # one row of weights per target
    ret: np.ndarray
    vol: np.ndarray


def frontier_long_only(m: Moments, n_points: int = 60) -> Frontier:
    """Long-only frontier on a grid between the GMV return and max(mu)."""
    w_gmv = min_variance_long_only(m)
    grid = np.linspace(m.mu @ w_gmv, m.mu.max() - 1e-6, n_points)
    W, prev = [], w_gmv
    for target in grid:
        prev = min_variance_long_only(m, target, x0=prev)   # warm start
        W.append(prev)
    W = np.array(W)
    ret = W @ m.mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, m.sigma, W))
    return Frontier(grid, W, ret, vol)


# ---------------------------------------------------------------------------
# Optimality check (used in the tests and as a runtime guard)
# ---------------------------------------------------------------------------

def kkt_violation(m: Moments, w: np.ndarray, target: float | None = None, tol: float = 1e-7) -> float:
    """Largest violation of the KKT conditions of the long-only problem.

    The gradient 2Σw must equal  λ0·1 + λ1·μ  on the assets held (w > tol) and
    be at least that on the assets not held (their multiplier is non-negative).
    Returns a scale-free number: below ~1e-5 the solution is optimal.
    """
    g = 2 * m.sigma @ w
    held = w > tol
    cols = [np.ones(m.n)] + ([m.mu] if target is not None else [])
    Z = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(Z[held], g[held], rcond=None)
    reduced = g - Z @ coef
    scale = max(np.abs(g).max(), 1e-12)
    viol_held = np.abs(reduced[held]).max() if held.any() else 0.0
    viol_free = max(0.0, -reduced[~held].min()) if (~held).any() else 0.0
    return float(max(viol_held, viol_free) / scale)
