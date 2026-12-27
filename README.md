# DAX 40 efficient frontier in Python

This project builds the mean-variance efficient frontier of the 40 DAX constituents in Python. It is a rewrite of an R script written for a university project on index replication (DAX 40, 2026 data from LSEG Workspace), and it adds tests, a command line interface and an out-of-sample check that the R version did not have.

## What it does

The program reads the LSEG workbook, rebuilds the daily total returns of the 40 stocks (price plus dividend on the ex-date) and estimates annualised mean returns and the covariance matrix with 252 trading days per year. It then solves five portfolios and two frontiers:

| Portfolio | Method |
|---|---|
| Global minimum variance (GMV), short selling allowed | closed form |
| Tangency portfolio, short selling allowed | closed form |
| GMV, long only | quadratic programme (SLSQP) |
| Tangency, long only | convex reformulation, exact |
| Equally weighted | 1/40 |

The unconstrained frontier uses the classical formula with A, B, C and D. The long-only frontier is solved point by point on 60 target returns, with warm starts. Every long-only solution is checked against the Karush-Kuhn-Tucker conditions, and the run stops if one of them is violated.

The long-only tangency portfolio is found exactly by minimising y'Σy subject to (μ − rf)'y = 1 and y ≥ 0, then rescaling the weights to sum to one. The R script finds it with a grid search that is refined around the best point, so the two can differ in the fifth decimal at most.

## Results (rf = 2.2%, 02/01/2026 to 02/12/2026)

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| GMV unconstrained | 25.7% | 9.8% | 2.40 |
| Tangency unconstrained | 157.5% | 25.2% | 6.17 |
| GMV long-only | 26.5% | 10.7% | 2.27 |
| Tangency long-only | 39.8% | 12.3% | 3.05 |
| Equally weighted | 10.9% | 15.2% | 0.57 |
| DAX index | 6.9% | 17.2% | 0.27 |
| Replicating portfolio | 6.7% | 17.2% | 0.26 |

![Frontier](docs/figures/DAX40_frontier.png)

## Read these numbers with care

The weights are estimated on the same eleven months that are then used to judge them, so the in-sample Sharpe ratios are far too good. The unconstrained tangency portfolio, with 20 short positions and a 157% return, is a textbook example of estimation error: the optimiser exploits noise in the sample means.

For this reason the program also runs a simple out-of-sample check. It fixes the weights on the first half of the sample and measures them on the second half.

| Portfolio | Sharpe in training | Sharpe in test |
|---|---|---|
| GMV long-only | 1.53 | 2.41 |
| Tangency long-only | 4.44 | -0.00 |
| Equally weighted | 0.35 | 0.86 |

The minimum variance portfolio holds up, which is consistent with the literature: it depends only on the covariance matrix, which is estimated much more precisely than the means. The tangency portfolio does not survive, because it depends on the means. One split of one year of data is not strong evidence, and the check should be repeated with a rolling window before drawing conclusions.

## Run it

```
pip install -r requirements.txt
cp /path/to/DAX40_Replication_LSEG_2026.xlsx data/
PYTHONPATH=src python -m dax_frontier --rf 0.022
```

Options: `--workbook`, `--out`, `--rf`, `--points`, `--no-replica`, `--train-frac`. The output folder receives four CSV files and five figures.

To compare with the original R script, run it first and then:

```
PYTHONPATH=src python -m dax_frontier.compare_r --r-dir path/to/r_outputs --py-dir outputs
```

## Tests

```
PYTHONPATH=src python -m pytest
```

There are 19 tests. They check the closed-form solutions against a hand calculation and against a direct solution of the optimality system, the long-only solutions against the KKT conditions, the exact tangency portfolio against random portfolios and against the R-style grid search, and the training-only property of the out-of-sample check. The integration tests run on the real workbook and check that the DAX total return (5.14%) and the replicating portfolio return (5.00%) match the Excel file. They are skipped if the workbook is missing.

## Layout

```
src/dax_frontier/data.py        reads the workbook and builds returns
src/dax_frontier/portfolio.py   optimisers (closed form and long-only QP)
src/dax_frontier/analysis.py    portfolios, tables, out-of-sample check
src/dax_frontier/plots.py       figures
src/dax_frontier/cli.py         command line
src/dax_frontier/compare_r.py   comparison with the R outputs
tests/                          pytest suite
```

## Limits

The risk-free rate of 2.2% is a parameter taken from the R script and should be replaced with a rate that matches the period. The model uses a single sample covariance matrix, no transaction costs and no constraints on position size or turnover. The returns are daily and annualised by scaling, which assumes they are independent over time.

## Data licence

The workbook contains data from LSEG Workspace. It is listed in `.gitignore` and must not be published. The code can be shared on its own.
