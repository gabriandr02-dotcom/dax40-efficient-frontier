"""Compare the Python output with the CSV files written by the original R script.

Usage:
    python -m dax_frontier.compare_r --r-dir path/to/r_outputs --py-dir outputs

The folders must contain DAX40_frontier_stats.csv, DAX40_frontier_portfolios.csv
and DAX40_frontier_points.csv. The R long-only tangency portfolio is found on a
grid refined around the best point, while the Python one is exact, so a tiny
difference in that row (and only there) is expected.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _max_abs_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    return float(np.nanmax(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float))))


def compare(r_dir: Path, py_dir: Path) -> bool:
    ok = True

    rs, ps = (pd.read_csv(d / "DAX40_frontier_stats.csv") for d in (r_dir, py_dir))
    merged = rs.merge(ps, on="Portfolio", suffixes=("_R", "_py"))
    print("Statistics (max absolute difference per portfolio)")
    for _, row in merged.iterrows():
        diffs = [abs(row[f"{c}_R"] - row[f"{c}_py"]) for c in ("Return_ann_pct", "Volatility_ann_pct", "Sharpe")]
        tol = 5e-3 if "Tangency long-only" in row["Portfolio"] else 2e-3
        flag = "OK " if max(diffs) <= tol else "DIFF"
        ok &= flag == "OK "
        print(f"  [{flag}] {row['Portfolio']:<34} {max(diffs):.4f}")

    rw, pw = (pd.read_csv(d / "DAX40_frontier_portfolios.csv").set_index("RIC") for d in (r_dir, py_dir))
    cols = [c for c in rw.columns if c.endswith("(%)")]
    print("\nWeights in percentage points (max absolute difference per portfolio)")
    for c in cols:
        d = float(np.abs(rw[c] - pw.loc[rw.index, c]).max())
        tol = 0.5 if "Tangency long-only" in c else 0.01
        flag = "OK " if d <= tol else "DIFF"
        ok &= flag == "OK "
        print(f"  [{flag}] {c:<40} {d:.4f}")

    rp, pp = (pd.read_csv(d / "DAX40_frontier_points.csv") for d in (r_dir, py_dir))
    print("\nFrontier points (max absolute difference, percentage points)")
    for kind in ("unconstrained", "long-only"):
        a, b = rp[rp.frontier == kind][["vol_pct", "ret_pct"]], pp[pp.frontier == kind][["vol_pct", "ret_pct"]]
        d = _max_abs_diff(a.reset_index(drop=True), b.reset_index(drop=True))
        flag = "OK " if d <= 5e-3 else "DIFF"
        ok &= flag == "OK "
        print(f"  [{flag}] {kind:<14} {d:.5f}")
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r-dir", type=Path, required=True)
    p.add_argument("--py-dir", type=Path, default=Path("outputs"))
    args = p.parse_args(argv)
    ok = compare(args.r_dir, args.py_dir)
    print("\nResult:", "Python and R agree." if ok else "Differences found, see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
