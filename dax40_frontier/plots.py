"""Charts: efficient frontier, portfolio weights and cumulative performance."""

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import EQUAL, GMV_LO, GMV_U, INDEX, TAN_LO

COLOURS = {GMV_LO: "#2E8B57", GMV_U: "#2E8B57", TAN_LO: "#C0504D",
           EQUAL: "#7B3FA0", INDEX: "#E69F00"}
MARKERS = {GMV_LO: "^", GMV_U: "v", TAN_LO: "s", EQUAL: "D", INDEX: "*"}


def plot_frontier(result, names, path, title):
    fig, ax = plt.subplots(figsize=(11, 7))
    stock_vols = 100 * np.sqrt(np.diag(result.sigma))
    x_max = stock_vols.max() * 1.08

    ax.scatter(stock_vols, 100 * result.mu, s=16, color="grey", label="Individual stocks")
    for ric, x, y in zip(result.weights.index, stock_vols, 100 * result.mu):
        ax.annotate(names[ric], (x, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=6, color="dimgrey")

    styles = {"long-only": ("#1F3864", "-"), "unconstrained": ("grey", "--")}
    for name, points in result.frontiers.groupby("frontier"):
        colour, line = styles[name]
        ax.plot(100 * points["volatility"], 100 * points["return"], color=colour,
                linestyle=line, linewidth=2, label=f"Frontier, {name}")

    slope = result.stats.at[TAN_LO, "sharpe"]
    ax.plot([0, x_max], [100 * result.rf, 100 * result.rf + slope * x_max],
            color=COLOURS[TAN_LO], linestyle=":", label="Capital market line, long-only")
    for name, marker in MARKERS.items():
        row = result.stats.loc[name]
        ax.scatter(100 * row["volatility"], 100 * row["return"], marker=marker, s=90,
                   color=COLOURS[name], edgecolor="white", zorder=5, label=name)

    low, high = 100 * min(result.mu.min(), 0), 100 * result.mu.max()
    margin = 0.08 * (high - low)
    ax.set(xlim=(0, x_max), ylim=(low - margin, high + 2 * margin), title=title,
           xlabel="Annualised volatility (%)", ylabel="Annualised return (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def plot_weights(result, names, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, name in zip(axes, [GMV_LO, TAN_LO]):
        w = result.weights[name]
        w = 100 * w[w > 0.005].sort_values()
        ax.barh([names[ric] for ric in w.index], w, color=COLOURS[name])
        ax.set(title=name, xlabel="Weight (%)")
    _save(fig, path)


def plot_performance(result, data, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    series = {INDEX: data.index_returns}
    for name in [TAN_LO, GMV_LO, EQUAL]:
        series[name] = data.returns @ result.weights[name]
    for name, returns in series.items():
        growth = 100 * (1 + returns).cumprod()
        start = pd.Series([100.0], index=[growth.index[0] - pd.offsets.BDay(1)])
        ax.plot(pd.concat([start, growth]), color=COLOURS[name], label=name)
    ax.set(title="Value of 100 invested (constant weights, rebalanced daily, in-sample)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
