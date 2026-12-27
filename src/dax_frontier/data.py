"""Load the LSEG workbook and build the daily total-return matrix.

The logic mirrors ``DAX40_efficient_frontier.R`` step by step:

1. The universe is the list of DAX members after the last quarterly review
   (fourth block of the ``Constituents`` sheet).
2. Trading days come from the DAX performance index (``.GDAXI``) between the
   start and end dates in ``Settings``.
3. Stock prices are pivoted to a dates x stocks matrix and forward-filled.
   Stocks that still have missing prices are dropped, with a warning.
4. Cash dividends are placed on their ex-dates and total returns are
   ``(P_t + D_t) / P_{t-1} - 1``.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# LSEG codes that changed between the review table and the price sheet.
RIC_RENAMES = {"QGEN.N": "QIA.DE", "FREG.DE": "FREn.DE"}


@dataclass(frozen=True)
class MarketData:
    """Everything the optimiser and the charts need."""

    prices: pd.DataFrame            # dates x stocks, forward-filled closes
    returns: pd.DataFrame           # daily total returns, one row per day after the first
    index_returns: pd.Series        # daily returns of the DAX performance index
    names: pd.Series                # RIC -> short company name
    start: pd.Timestamp
    end: pd.Timestamp
    replica_returns: pd.Series | None = None   # replicating portfolio, if available
    dropped: list[str] = field(default_factory=list)

    @property
    def universe(self) -> list[str]:
        return list(self.returns.columns)

    def short(self, rics) -> list[str]:
        return [self.names.get(r, r.split(".")[0]) for r in rics]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _sheet(path: Path, name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=name, header=None, engine="openpyxl")


def _long_block(df: pd.DataFrame, header_row: int, ncols: int, sheet: str) -> pd.DataFrame:
    """Read a stacked 'instrument | date | value' block that starts under ``header_row``.

    The block ends at the first empty cell in the first column, as in the R script.
    """
    if pd.isna(df.iat[header_row, 0]):
        raise ValueError(f"No data in sheet '{sheet}'. Refresh LSEG in Excel and save the workbook.")
    body = df.iloc[header_row + 1:, :ncols]
    empty = body.iloc[:, 0].isna().to_numpy()
    stop = int(np.argmax(empty)) if empty.any() else len(body)
    return body.iloc[:stop].reset_index(drop=True)


def _clean_ric(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().replace(RIC_RENAMES)


def _short_name(raw) -> str:
    return re.sub(r" \(.*| –.*", "", str(raw)).strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_market_data(workbook: str | Path, with_replica: bool = True) -> MarketData:
    path = Path(workbook).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")

    # --- Settings -------------------------------------------------------
    st = _sheet(path, "Settings")
    ric_perf = str(st.iat[3, 1]).strip()
    start = pd.Timestamp(st.iat[5, 1])
    end = pd.Timestamp(st.iat[6, 1])

    # --- Universe: members at the last review (columns M:N of 'Constituents')
    cs = _sheet(path, "Constituents")
    rics_raw = cs.iloc[5:, 12]
    stop = rics_raw.isna().to_numpy()
    rics_raw = rics_raw.iloc[: int(np.argmax(stop)) if stop.any() else len(rics_raw)]
    universe = list(_clean_ric(rics_raw))

    rl = _sheet(path, "RIC_List")
    names = pd.Series(
        {str(rl.iat[i, 0]).strip(): _short_name(rl.iat[i, 1]) for i in range(4, 45) if not pd.isna(rl.iat[i, 0])}
    )

    # --- Trading days from the index ------------------------------------
    ic = _long_block(_sheet(path, "Index_Close"), 3, 3, "Index_Close")
    ic.columns = ["ric", "date", "close"]
    ic["ric"] = ic["ric"].astype(str).str.strip()
    ic["date"] = pd.to_datetime(ic["date"])
    ic["close"] = pd.to_numeric(ic["close"], errors="coerce")
    idx = ic[(ic["ric"] == ric_perf) & ic["close"].notna()].drop_duplicates("date")
    idx = idx.set_index("date")["close"].sort_index()
    dates = idx.index[(idx.index >= start) & (idx.index <= end)]

    # --- Prices -----------------------------------------------------------
    pp = _long_block(_sheet(path, "Prices"), 3, 3, "Prices")
    pp.columns = ["ric", "date", "price"]
    pp["ric"] = _clean_ric(pp["ric"])
    pp["date"] = pd.to_datetime(pp["date"])
    pp["price"] = pd.to_numeric(pp["price"], errors="coerce")
    pp = pp[pp["ric"].isin(universe) & pp["date"].isin(dates) & pp["price"].notna()]
    pp = pp.drop_duplicates(["ric", "date"], keep="last")
    P = pp.pivot(index="date", columns="ric", values="price").reindex(index=dates, columns=universe)
    P = P.ffill()
    dropped = [c for c in P.columns if P[c].isna().any()]
    if dropped:
        warnings.warn(f"Dropped (missing prices): {', '.join(dropped)}")
        P = P.drop(columns=dropped)

    # --- Dividends on ex-dates --------------------------------------------
    dv = _long_block(_sheet(path, "Dividends"), 3, 3, "Dividends")
    dv.columns = ["ric", "date", "div"]
    dv["ric"] = _clean_ric(dv["ric"])
    dv["date"] = pd.to_datetime(dv["date"])
    dv["div"] = pd.to_numeric(dv["div"], errors="coerce")
    dv = dv[dv["ric"].isin(P.columns) & dv["date"].isin(dates[1:]) & (dv["div"] > 0)]
    D = dv.pivot_table(index="date", columns="ric", values="div", aggfunc="sum")
    D = D.reindex(index=dates, columns=P.columns).fillna(0.0)

    # --- Daily total returns ----------------------------------------------
    R = (P.iloc[1:].to_numpy() + D.iloc[1:].to_numpy()) / P.iloc[:-1].to_numpy() - 1.0
    R = pd.DataFrame(R, index=dates[1:], columns=P.columns)
    r_dax = idx.loc[dates].pct_change().dropna()
    r_dax.name = "DAX"

    replica = _load_replica(path, dates) if with_replica else None
    return MarketData(prices=P, returns=R, index_returns=r_dax, names=names,
                      start=dates[0], end=dates[-1], replica_returns=replica, dropped=dropped)


def _load_replica(path: Path, dates: pd.DatetimeIndex) -> pd.Series | None:
    """Replicating portfolio (performance version) from the 'Replication' sheet."""
    try:
        rp = _sheet(path, "Replication")
    except ValueError:
        return None
    body = rp.iloc[5:, [0, 9]].dropna()
    body.columns = ["date", "level"]
    body["date"] = pd.to_datetime(body["date"], errors="coerce")
    body["level"] = pd.to_numeric(body["level"], errors="coerce")
    level = body.dropna().drop_duplicates("date").set_index("date")["level"].reindex(dates)
    r = level.pct_change().dropna()
    if len(r) != len(dates) - 1 or not np.isfinite(r).all():
        return None
    r.name = "Replica"
    return r
