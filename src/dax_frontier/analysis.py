"""Result tables and the out-of-sample check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import portfolio as pf
from .data import MarketData
from .portfolio import Moments, TRADING_DAYS


@dataclass(frozen=True)
class Solution:
    """All optimal portfolios and both frontiers for one set of moments."""

    moments: Moments
    portfolios: dict[str, np.ndarray]
    grid_unconstrained: tuple[np.ndarray, np.ndarray]
    frontier_lo: pf.Frontier


def solve_all(m: Moments, n_points: int = 60) -> Solution:
    w_gmv_lo = pf.min_variance_long_only(m)
    w_tan_lo = pf.tangency_long_only(m)
    portfolios = {
        "GMV unconstrained": pf.gmv_unconstrained(m),
        "Tangency unconstrained": pf.tangency_unconstrained(m),
        "GMV long-only": w_gmv_lo,
        "Tangency long-only (max Sharpe)": w_tan_lo,
        "Equally weighted": np.full(m.n, 1.0 / m.n),
    }
    frontier = pf.frontier_long_only(m, n_points)
    # Guard: every long-only frontier point must satisfy the KKT conditions.
    worst = max(pf.kkt_violation(m, w, t) for w, t in zip(frontier.weights, frontier.targets))
    if worst > 1e-5:
        raise pf.OptimisationError(f"Long-only frontier is not optimal (KKT violation {worst:.2e}).")
    return Solution(m, portfolios, pf.frontier_unconstrained(m, n_points), frontier)


def _series_point(r: pd.Series) -> tuple[float, float]:
    return r.mean() * TRADING_DAYS, r.std(ddof=1) * np.sqrt(TRADING_DAYS)


def benchmark_points(data: MarketData) -> dict[str, tuple[float, float]]:
    pts = {"DAX index (.GDAXI)": _series_point(data.index_returns)}
    if data.replica_returns is not None:
        pts["Replicating portfolio"] = _series_point(data.replica_returns)
    return pts


def stats_table(sol: Solution, data: MarketData) -> pd.DataFrame:
    """Same columns as ``DAX40_frontier_stats.csv`` from the R script."""
    m = sol.moments
    rows = []
    for name, w in sol.portfolios.items():
        ret, vol, sharpe = m.stats(w)
        rows.append({"Portfolio": name, "Return_ann_pct": 100 * ret, "Volatility_ann_pct": 100 * vol,
                     "Sharpe": sharpe, "Max_weight_pct": 100 * w.max(),
                     "Short_positions": int((w < -1e-6).sum())})
    for name, (ret, vol) in benchmark_points(data).items():
        rows.append({"Portfolio": name, "Return_ann_pct": 100 * ret, "Volatility_ann_pct": 100 * vol,
                     "Sharpe": (ret - m.rf) / vol, "Max_weight_pct": np.nan, "Short_positions": np.nan})
    out = pd.DataFrame(rows)
    out[["Return_ann_pct", "Volatility_ann_pct", "Sharpe", "Max_weight_pct"]] = (
        out[["Return_ann_pct", "Volatility_ann_pct", "Sharpe", "Max_weight_pct"]].round(3))
    out["Short_positions"] = out["Short_positions"].astype("Int64")
    return out


def weights_table(sol: Solution, data: MarketData) -> pd.DataFrame:
    W = pd.DataFrame({f"{k} (%)": np.round(100 * w, 3) for k, w in sol.portfolios.items()},
                     index=data.universe)
    W.insert(0, "Company", data.short(data.universe))
    W.index.name = "RIC"
    return W.reset_index()


def points_table(sol: Solution) -> pd.DataFrame:
    mu_u, vol_u = sol.grid_unconstrained
    f = sol.frontier_lo
    return pd.concat([
        pd.DataFrame({"frontier": "unconstrained", "vol_pct": 100 * vol_u, "ret_pct": 100 * mu_u}),
        pd.DataFrame({"frontier": "long-only", "vol_pct": 100 * f.vol, "ret_pct": 100 * f.ret}),
    ], ignore_index=True)


# ---------------------------------------------------------------------------
# Out-of-sample check
# ---------------------------------------------------------------------------

def out_of_sample(returns: pd.DataFrame, rf: float, train_frac: float = 0.5) -> pd.DataFrame:
    """Estimate on the first part of the sample, evaluate on the rest.

    The in-sample frontier uses the same data to estimate and to judge the
    portfolios, so it is optimistic. This table shows how much of the Sharpe
    ratio survives when the weights are fixed before the test period.
    """
    cut = int(len(returns) * train_frac)
    train, test = returns.iloc[:cut], returns.iloc[cut:]
    m_train = Moments.from_returns(train, rf)
    m_test = Moments.from_returns(test, rf)
    candidates = {
        "GMV long-only": pf.min_variance_long_only(m_train),
        "Tangency long-only (max Sharpe)": pf.tangency_long_only(m_train),
        "Equally weighted": np.full(m_train.n, 1.0 / m_train.n),
    }
    rows = []
    for name, w in candidates.items():
        _, _, sharpe_in = m_train.stats(w)
        ret, vol, sharpe_out = m_test.stats(w)
        rows.append({"Portfolio": name,
                     "Train_period": f"{train.index[0]:%d/%m/%Y} - {train.index[-1]:%d/%m/%Y}",
                     "Test_period": f"{test.index[0]:%d/%m/%Y} - {test.index[-1]:%d/%m/%Y}",
                     "Sharpe_in_sample": round(sharpe_in, 3),
                     "Return_test_pct": round(100 * ret, 3),
                     "Volatility_test_pct": round(100 * vol, 3),
                     "Sharpe_out_of_sample": round(sharpe_out, 3),
                     "Stocks_held": int((w > 0).sum())})
    return pd.DataFrame(rows)
