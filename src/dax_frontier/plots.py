"""Charts (same four as the R script, plus the out-of-sample comparison)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .analysis import Solution, benchmark_points
from .data import MarketData

COL_U, COL_LO, COL_TAN, COL_GMV, COL_DAX, COL_EW = "#8c8c8c", "#1F3864", "#C0504D", "#2E8B57", "#E69F00", "#7B3FA0"


def _title_period(data: MarketData) -> str:
    return f"{data.start:%d/%m/%Y} - {data.end:%d/%m/%Y}"


def plot_frontier(sol: Solution, data: MarketData, path: Path) -> None:
    m, f = sol.moments, sol.frontier_lo
    P = sol.portfolios
    stats = {k: m.stats(w) for k, w in P.items()}
    bench = benchmark_points(data)
    rf = m.rf

    fig, ax = plt.subplots(figsize=(11, 7.2))
    xmax = max(m.vol.max(), f.vol.max()) * 1.05
    mu_u, vol_u = sol.grid_unconstrained
    ok = vol_u <= xmax
    ax.plot(100 * vol_u[ok], 100 * mu_u[ok], "--", color=COL_U, lw=2, label="Unconstrained frontier (short selling)")
    ax.plot(100 * f.vol, 100 * f.ret, color=COL_LO, lw=3, label="Long-only frontier")

    tan = stats["Tangency long-only (max Sharpe)"]
    slope = (tan[0] - rf) / tan[1]
    ax.plot([0, 100 * xmax], [100 * rf, 100 * (rf + slope * xmax)], ":", color=COL_TAN, lw=1.5, label="Capital market line")

    ax.scatter(100 * m.vol, 100 * m.mu, s=22, color="#4d4d4d", alpha=0.6, zorder=3, label="Individual stocks")
    for lab, x, y in zip(data.short(data.universe), m.vol, m.mu):
        ax.annotate(lab, (100 * x, 100 * y), xytext=(4, 0), textcoords="offset points", fontsize=6, color="#4d4d4d", va="center")

    marks = [("Tangency long-only (max Sharpe)", "s", COL_TAN, 80), ("GMV long-only", "^", COL_GMV, 90),
             ("GMV unconstrained", "^", COL_GMV, 70), ("Equally weighted", "D", COL_EW, 70)]
    for name, mk, col, size in marks:
        r, v, _ = stats[name]
        ax.scatter(100 * v, 100 * r, marker=mk, s=size, color=col if "unconstrained" not in name else "none",
                   edgecolor=col, linewidth=1.8, zorder=5, label=name)
    r, v = bench["DAX index (.GDAXI)"]
    ax.scatter(100 * v, 100 * r, marker="*", s=170, color=COL_DAX, edgecolor="black", linewidth=0.6, zorder=6, label="DAX index")
    if "Replicating portfolio" in bench:
        r, v = bench["Replicating portfolio"]
        ax.scatter(100 * v, 100 * r, marker="o", s=110, facecolor="none", edgecolor="black", linewidth=2, zorder=6,
                   label="Replicating portfolio")
    ax.scatter(0, 100 * rf, color=COL_TAN, s=36, zorder=5, label=f"Risk-free rate {100 * rf:.1f}%")

    ymin = min(m.mu.min(), 0, rf) - 0.05
    ymax = max(m.mu.max(), f.ret.max(), bench["DAX index (.GDAXI)"][0]) + 0.15
    ax.set_xlim(0, 100 * xmax)
    ax.set_ylim(100 * ymin, 100 * ymax)
    ax.set_xlabel("Annualised volatility (%)")
    ax.set_ylabel("Annualised return (%)")
    ax.set_title(f"DAX 40 efficient frontier ({_title_period(data)})")
    ax.grid(color="#e6e6e6")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weights(sol: Solution, data: MarketData, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharex=False)
    names = data.short(data.universe)
    for ax, key, col in zip(axes, ["GMV long-only", "Tangency long-only (max Sharpe)"], [COL_GMV, COL_TAN]):
        w = pd.Series(sol.portfolios[key], index=names)
        w = w[w > 0.005].sort_values()
        ax.barh(w.index, 100 * w.values, color=col)
        ax.set_title(key)
        ax.set_xlabel("Weight (%)")
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_performance(sol: Solution, data: MarketData, path: Path) -> None:
    R = data.returns.to_numpy()
    first = data.returns.index[0] - pd.tseries.offsets.BDay(1)
    idx = data.returns.index.insert(0, first)

    def cum(r) -> np.ndarray:
        return 100 * np.concatenate([[1.0], np.cumprod(1 + np.asarray(r))])

    series = {"DAX index": (cum(data.index_returns), COL_DAX, "-", 3),
              "Tangency long-only": (cum(R @ sol.portfolios["Tangency long-only (max Sharpe)"]), COL_TAN, "-", 2),
              "GMV long-only": (cum(R @ sol.portfolios["GMV long-only"]), COL_GMV, "-", 2),
              "Equally weighted": (cum(R @ sol.portfolios["Equally weighted"]), COL_EW, "-", 2)}
    if data.replica_returns is not None:
        series["Replicating portfolio"] = (cum(data.replica_returns), "black", "--", 2)

    fig, ax = plt.subplots(figsize=(11, 5.8))
    for name, (y, col, ls, lw) in series.items():
        ax.plot(idx, y, color=col, ls=ls, lw=lw, label=name)
    ax.set_ylabel("Value of 100 invested")
    ax.set_title("Cumulative performance (constant weights, rebalanced daily, in-sample weights)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.grid(color="#e6e6e6")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlation(data: MarketData, path: Path) -> None:
    names = np.array(data.short(data.universe))
    order = np.argsort(names)
    C = data.returns.corr().to_numpy()[np.ix_(order, order)]
    cmap = LinearSegmentedColormap.from_list("rwb", ["#2166AC", "white", "#B2182B"])
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names[order], rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names[order], fontsize=6)
    ax.set_title("Correlation of daily returns")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_out_of_sample(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["Sharpe_in_sample"], 0.4, color=COL_LO, label="Training period")
    ax.bar(x + 0.2, table["Sharpe_out_of_sample"], 0.4, color=COL_TAN, label="Test period")
    ax.set_xticks(x, table["Portfolio"], fontsize=9)
    ax.set_ylabel("Sharpe ratio (annualised)")
    ax.set_title("Weights fixed on the first half of the sample, judged on the second half")
    ax.axhline(0, color="black", lw=0.8)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
