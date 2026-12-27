import numpy as np
import pandas as pd

from dax_frontier import analysis


def test_out_of_sample_uses_only_training_data():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2026-01-01", periods=200)
    R = pd.DataFrame(rng.normal(0.0004, 0.01, (200, 6)), index=idx, columns=list("ABCDEF"))
    base = analysis.out_of_sample(R, 0.02)
    R2 = R.copy()
    R2.iloc[100:] = R2.iloc[100:] * 3 + 0.01      # change only the test period
    changed = analysis.out_of_sample(R2, 0.02)
    # Training statistics must not move when the test period changes.
    assert (base["Sharpe_in_sample"] == changed["Sharpe_in_sample"]).all()
    assert not (base["Sharpe_out_of_sample"] == changed["Sharpe_out_of_sample"]).all()
