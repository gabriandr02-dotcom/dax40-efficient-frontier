"""Integration tests on the real workbook (skipped when it is not available)."""

import numpy as np
import pytest

from dax_frontier import analysis
from dax_frontier.data import load_market_data
from dax_frontier.portfolio import Moments


@pytest.fixture(scope="module")
def data(workbook):
    return load_market_data(workbook)


def test_universe_and_shape(data):
    assert data.returns.shape[1] == 40
    assert not data.dropped
    assert np.isfinite(data.returns.to_numpy()).all()
    assert data.returns.abs().to_numpy().max() < 0.5          # no data errors


def test_index_total_return_matches_excel(data):
    # 'Replication' sheet: cumulative return of the DAX performance index = 5.1424%.
    assert np.isclose((1 + data.index_returns).prod() - 1, 0.0514236, atol=1e-6)


def test_replica_total_return_matches_excel(data):
    assert data.replica_returns is not None
    assert np.isclose((1 + data.replica_returns).prod() - 1, 0.0500441, atol=1e-6)


def test_returns_and_index_share_the_same_days(data):
    assert data.returns.index.equals(data.index_returns.index)


def test_full_pipeline_produces_consistent_tables(data):
    sol = analysis.solve_all(Moments.from_returns(data.returns, 0.022), 20)
    table = analysis.stats_table(sol, data)
    assert set(table["Portfolio"]) >= {"GMV long-only", "Tangency long-only (max Sharpe)", "DAX index (.GDAXI)"}
    lo = table.set_index("Portfolio")
    assert lo.loc["Tangency long-only (max Sharpe)", "Sharpe"] > lo.loc["GMV long-only", "Sharpe"]
    assert lo.loc["GMV long-only", "Short_positions"] == 0
    assert lo.loc["GMV unconstrained", "Volatility_ann_pct"] < lo.loc["GMV long-only", "Volatility_ann_pct"]
