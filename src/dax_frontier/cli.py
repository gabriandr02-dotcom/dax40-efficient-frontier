"""Command line entry point:  python -m dax_frontier --workbook data/DAX40_Replication_LSEG_2026.xlsx"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import analysis, plots
from .data import load_market_data
from .portfolio import Moments

DEFAULT_RF = 0.022   # same value as the R script; change it with --rf


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dax-frontier", description=__doc__)
    p.add_argument("--workbook", type=Path, default=Path("data/DAX40_Replication_LSEG_2026.xlsx"),
                   help="LSEG workbook (default: %(default)s)")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="output folder (default: %(default)s)")
    p.add_argument("--rf", type=float, default=DEFAULT_RF, help="annual risk-free rate (default: %(default)s)")
    p.add_argument("--points", type=int, default=60, help="points on each frontier (default: %(default)s)")
    p.add_argument("--no-replica", action="store_true", help="do not add the replicating portfolio from the workbook")
    p.add_argument("--train-frac", type=float, default=0.5, help="training share for the out-of-sample check")
    return p


def run(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    data = load_market_data(args.workbook, with_replica=not args.no_replica)
    print(f"Universe: {len(data.universe)} stocks | {len(data.returns)} daily returns "
          f"from {data.returns.index[0]:%Y-%m-%d} to {data.end:%Y-%m-%d}")

    moments = Moments.from_returns(data.returns, args.rf)
    sol = analysis.solve_all(moments, args.points)

    stats = analysis.stats_table(sol, data)
    print(f"\nPortfolios (annualised, rf = {100 * args.rf:.2f}%)")
    print(stats.to_string(index=False))

    oos = analysis.out_of_sample(data.returns, args.rf, args.train_frac)
    print("\nOut-of-sample check")
    print(oos.to_string(index=False))

    stats.to_csv(out / "DAX40_frontier_stats.csv", index=False)
    analysis.weights_table(sol, data).to_csv(out / "DAX40_frontier_portfolios.csv", index=False)
    analysis.points_table(sol).to_csv(out / "DAX40_frontier_points.csv", index=False)
    oos.to_csv(out / "DAX40_out_of_sample.csv", index=False)

    plots.plot_frontier(sol, data, out / "DAX40_frontier.png")
    plots.plot_weights(sol, data, out / "DAX40_frontier_weights.png")
    plots.plot_performance(sol, data, out / "DAX40_frontier_performance.png")
    plots.plot_correlation(data, out / "DAX40_frontier_correlation.png")
    plots.plot_out_of_sample(oos, out / "DAX40_out_of_sample.png")
    print(f"\nFiles written to: {out.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
