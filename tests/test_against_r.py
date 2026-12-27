"""Compare with the original R script on the real LSEG data.

The data are licensed and not in the repository, so these tests are skipped
unless DAX40_DATA points to the folder with the workbook and the R output.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dax40_frontier.analysis import EQUAL, GMV_LO, GMV_U, INDEX, TAN_LO, TAN_U, analyse
from dax40_frontier.data import load_workbook

FOLDER = os.environ.get("DAX40_DATA")
pytestmark = pytest.mark.skipif(not FOLDER, reason="DAX40_DATA is not set")

R_NAMES = {GMV_U: "GMV unconstrained", TAN_U: "Tangency unconstrained", GMV_LO: "GMV long-only",
           TAN_LO: "Tangency long-only (max Sharpe)", EQUAL: "Equally weighted",
           INDEX: "DAX index (.GDAXI)"}


@pytest.fixture(scope="module")
def result():
    return analyse(load_workbook(Path(FOLDER) / "DAX40_Replication_LSEG_2026.xlsx"))


@pytest.mark.parametrize("name", [GMV_U, TAN_U, GMV_LO, EQUAL, INDEX])
def test_stats(result, name):
    r = pd.read_csv(Path(FOLDER) / "DAX40_frontier_stats.csv", index_col="Portfolio").loc[R_NAMES[name]]
    ours = result.stats.loc[name]
    assert 100 * ours["return"] == pytest.approx(r["Return_ann_pct"], abs=0.002)
    assert 100 * ours["volatility"] == pytest.approx(r["Volatility_ann_pct"], abs=0.002)
    assert ours["sharpe"] == pytest.approx(r["Sharpe"], abs=0.001)


@pytest.mark.parametrize("name", [GMV_U, TAN_U, GMV_LO])
def test_weights(result, name):
    r = pd.read_csv(Path(FOLDER) / "DAX40_frontier_portfolios.csv", index_col="RIC")
    ours = 100 * result.weights[name]
    assert np.abs(ours - r[f"{R_NAMES[name]} (%)"]).max() < 0.01


def test_long_only_tangency(result):
    # R searches a grid of points, here the problem is solved exactly:
    # the Sharpe ratio must be the same or slightly higher
    r = pd.read_csv(Path(FOLDER) / "DAX40_frontier_stats.csv", index_col="Portfolio").loc[R_NAMES[TAN_LO]]
    assert r["Sharpe"] - 0.0006 <= result.stats.at[TAN_LO, "sharpe"] <= r["Sharpe"] + 0.002


def test_frontiers(result):
    r = pd.read_csv(Path(FOLDER) / "DAX40_frontier_points.csv")
    assert 100 * result.frontiers["return"].to_numpy() == pytest.approx(r["ret_pct"].to_numpy(), abs=0.001)
    assert 100 * result.frontiers["volatility"].to_numpy() == pytest.approx(r["vol_pct"].to_numpy(), abs=0.001)
