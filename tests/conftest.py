import os
from pathlib import Path

import numpy as np
import pytest

from dax_frontier.portfolio import Moments

WORKBOOK = Path(os.environ.get("DAX_WORKBOOK", Path(__file__).resolve().parents[1] / "data" / "DAX40_Replication_LSEG_2026.xlsx"))


@pytest.fixture(scope="session")
def synthetic_moments() -> Moments:
    """Eight correlated assets with a known seed, no real data needed."""
    rng = np.random.default_rng(42)
    n = 8
    f = rng.normal(size=(n, 3))
    sigma = f @ f.T * 0.01 + np.diag(rng.uniform(0.01, 0.04, n))
    mu = rng.uniform(0.0, 0.25, n)
    return Moments(mu, sigma, rf=0.02)


@pytest.fixture(scope="session")
def workbook() -> Path:
    if not WORKBOOK.exists():
        pytest.skip("LSEG workbook not available (licensed data, not part of the repository)")
    return WORKBOOK
