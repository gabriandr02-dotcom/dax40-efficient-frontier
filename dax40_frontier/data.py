"""Load the LSEG workbook, or simulate data with the same structure."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Codes in the constituent list that differ from the codes in the price sheet
RIC_FIXES = {"QGEN.N": "QIA.DE", "FREG.DE": "FREn.DE"}


@dataclass
class MarketData:
    returns: pd.DataFrame       # daily total returns, dates x stocks
    index_returns: pd.Series    # daily returns of the DAX performance index
    names: dict                 # RIC -> company name


def total_returns(prices, dividends):
    """(P_t + D_t) / P_(t-1) - 1, with D_t the dividend going ex on day t."""
    previous = prices.shift(1)
    return ((prices + dividends) / previous - 1).iloc[1:]


def _block(sheet, first_row, first_col=0, n_cols=3):
    """Rows of a table from `first_row` (0-based) down to the first empty cell."""
    block = sheet.iloc[first_row:, first_col:first_col + n_cols]
    empty = block.iloc[:, 0].isna().to_numpy()
    if empty.any():
        block = block.iloc[:empty.argmax()]
    if block.empty:
        raise ValueError("Empty table: refresh the LSEG data in Excel and save.")
    return block.reset_index(drop=True)


def _long_table(sheet):
    table = _block(sheet, first_row=4)
    table.columns = ["ric", "date", "value"]
    table["date"] = pd.to_datetime(table["date"], errors="coerce")
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    return table.dropna()


def _short_name(name):
    return re.sub(r" \(.*| –.*", "", str(name)).strip()


def load_workbook(path):
    """Read prices, dividends and index levels for the current DAX members."""
    sheets = pd.read_excel(
        path, header=None,
        sheet_name=["Settings", "RIC_List", "Index_Close", "Constituents",
                    "Prices", "Dividends"],
    )
    settings = sheets["Settings"]
    index_ric = settings.iat[3, 1]
    start, end = pd.Timestamp(settings.iat[5, 1]), pd.Timestamp(settings.iat[6, 1])

    # Members at the last quarterly review (fourth block of the sheet)
    members = _block(sheets["Constituents"], first_row=5, first_col=12, n_cols=1)
    universe = [RIC_FIXES.get(ric, ric) for ric in members.iloc[:, 0]]

    ric_list = _block(sheets["RIC_List"], first_row=4, n_cols=2)
    names = {ric: _short_name(name) for ric, name in ric_list.to_numpy()}

    index = _long_table(sheets["Index_Close"])
    index = index[(index["ric"] == index_ric) & index["date"].between(start, end)]
    index = index.drop_duplicates("date").set_index("date")["value"].sort_index()

    prices = _long_table(sheets["Prices"]).drop_duplicates(["ric", "date"], keep="last")
    prices = prices.pivot(index="date", columns="ric", values="value")
    prices = prices.reindex(index=index.index, columns=universe).ffill()
    # A stock without a price on the first day has no complete return history
    prices = prices.dropna(axis="columns")

    dividends = _long_table(sheets["Dividends"])
    dividends = dividends.pivot_table(index="date", columns="ric", values="value", aggfunc="sum")
    dividends = dividends.reindex(index=prices.index, columns=prices.columns).fillna(0.0)

    return MarketData(
        returns=total_returns(prices, dividends),
        index_returns=index.pct_change().iloc[1:],
        names={ric: names.get(ric, ric.split(".")[0]) for ric in prices.columns},
    )


def simulate(n_stocks=40, n_days=235, seed=40):
    """Simulated one-factor market, so the project runs without LSEG data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=n_days, name="date")
    market = rng.normal(0.0004, 0.010, n_days)
    betas = rng.uniform(0.5, 1.5, n_stocks)
    drifts = rng.normal(0.0003, 0.0006, n_stocks)
    noise = rng.normal(0.0, 1.0, (n_days, n_stocks)) * rng.uniform(0.008, 0.020, n_stocks)
    rics = [f"SIM{i:02d}" for i in range(1, n_stocks + 1)]
    returns = pd.DataFrame(market[:, None] * betas + drifts + noise, index=dates, columns=rics)
    return MarketData(returns, pd.Series(market, index=dates), {r: r for r in rics})
