"""Command line: python -m dax40_frontier [workbook.xlsx] [--rf 0.022] [--out output]"""

import argparse
from pathlib import Path

from . import plots
from .analysis import analyse
from .data import load_workbook, simulate


def main():
    parser = argparse.ArgumentParser(prog="python -m dax40_frontier",
                                     description="DAX 40 efficient frontier")
    parser.add_argument("workbook", nargs="?", help="LSEG workbook; simulated data if omitted")
    parser.add_argument("--rf", type=float, default=0.022, help="annual risk-free rate")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output folder")
    args = parser.parse_args()

    data = load_workbook(args.workbook) if args.workbook else simulate()
    title = "DAX 40 efficient frontier" if args.workbook else "Efficient frontier (simulated data)"
    print(f"{title}: {data.returns.shape[1]} stocks, {len(data.returns)} daily returns\n")

    result = analyse(data, rf=args.rf)
    print(result.stats.round(4).to_string(na_rep="-"))

    args.out.mkdir(parents=True, exist_ok=True)
    result.stats.to_csv(args.out / "stats.csv", index_label="portfolio")
    result.weights.to_csv(args.out / "weights.csv", index_label="ric")
    result.frontiers.to_csv(args.out / "frontiers.csv", index=False)
    plots.plot_frontier(result, data.names, args.out / "frontier.png", title)
    plots.plot_weights(result, data.names, args.out / "weights.png")
    plots.plot_performance(result, data, args.out / "performance.png")
    print(f"\nFiles written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
