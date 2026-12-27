"""Put data and portfolio maths together: key portfolios, tables, frontiers."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import portfolio as pf

GMV_U, TAN_U = "GMV unconstrained", "Tangency unconstrained"
GMV_LO, TAN_LO = "GMV long-only", "Tangency long-only"
EQUAL, INDEX = "Equally weighted", "Index"


@dataclass
class Analysis:
    mu: np.ndarray
    sigma: np.ndarray
    rf: float
    weights: pd.DataFrame    # stocks x portfolios
    stats: pd.DataFrame      # one row per portfolio, plus the index
    frontiers: pd.DataFrame  # columns: frontier, volatility, return


def analyse(data, rf=0.022, n_points=60):
    mu, sigma = pf.annualised_moments(data.returns)
    n = len(mu)

    weights = pd.DataFrame({
        GMV_U: pf.gmv_unconstrained(sigma),
        TAN_U: pf.tangency_unconstrained(mu, sigma, rf),
        GMV_LO: pf.gmv_long_only(sigma),
        TAN_LO: pf.tangency_long_only(mu, sigma, rf),
        EQUAL: np.full(n, 1 / n),
    }, index=data.returns.columns)

    rows = {}
    for name in weights:
        w = weights[name].to_numpy()
        rows[name] = {
            "return": pf.portfolio_return(w, mu),
            "volatility": pf.portfolio_volatility(w, sigma),
            "max_weight": w.max(),
            "short_positions": int((w < -1e-6).sum()),
        }
    rows[INDEX] = {
        "return": data.index_returns.mean() * pf.TRADING_DAYS,
        "volatility": data.index_returns.std() * np.sqrt(pf.TRADING_DAYS),
    }
    stats = pd.DataFrame.from_dict(rows, orient="index")
    stats.insert(2, "sharpe", (stats["return"] - rf) / stats["volatility"])

    stats["short_positions"] = stats["short_positions"].astype("Int64")

    targets = np.linspace(stats.at[GMV_U, "return"], mu.max() * 1.3, n_points)
    vol_lo, ret_lo, _ = pf.frontier_long_only(mu, sigma, n_points)
    frontiers = pd.concat([
        pd.DataFrame({"frontier": "unconstrained",
                      "volatility": pf.frontier_unconstrained(mu, sigma, targets),
                      "return": targets}),
        pd.DataFrame({"frontier": "long-only", "volatility": vol_lo, "return": ret_lo}),
    ], ignore_index=True)

    return Analysis(mu, sigma, rf, weights, stats, frontiers)
