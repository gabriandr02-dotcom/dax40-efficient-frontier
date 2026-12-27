# DAX 40 efficient frontier

Markowitz portfolio optimisation on the 40 members of the DAX, in Python. It is a port of the
R script from a group project for the Database & Programming course at Grenoble IAE, and its
results are checked against the R output.

![Efficient frontier on simulated data](docs/frontier_simulated.png)

*Chart produced with simulated data. The LSEG data used for the results below are licensed and
are not included.*

## What it does

- Builds daily total returns (price change plus dividends) from an LSEG Workspace workbook
- Computes the efficient frontier with short selling (closed form) and long-only (quadratic
  programming with SciPy)
- Finds the global minimum variance (GMV) and maximum Sharpe (tangency) portfolios
- Compares them with an equally weighted portfolio and the DAX index

## Results

2 January to 2 December 2026, 235 daily returns, annualised over 252 days, risk-free rate 2.2%.

| Portfolio | Return | Volatility | Sharpe | Largest weight |
|---|---:|---:|---:|---:|
| GMV, short selling allowed | 25.7% | 9.8% | 2.40 | 15.4% |
| Tangency, short selling allowed | 157.5% | 25.2% | 6.17 | 58.0% |
| GMV, long-only | 26.5% | 10.7% | 2.27 | 16.6% |
| Tangency, long-only | 39.8% | 12.3% | 3.05 | 37.8% |
| Equally weighted | 10.9% | 15.2% | 0.57 | 2.5% |
| DAX index | 6.9% | 17.2% | 0.27 | – |

**These figures are in-sample.** The weights are chosen using the same returns that measure their
performance, so nobody could have earned them. With 40 stocks and less than one year of data, the
estimated mean returns are very noisy, and the optimiser concentrates on past winners. The 157.5%
return with short selling shows this problem; it is not a strategy. The stock list is the one after
the September 2026 review, which adds some selection bias. Transaction costs are ignored.

## Run it

```
pip install -r requirements.txt
python -m dax40_frontier                      # simulated data
python -m dax40_frontier path/to/workbook.xlsx --rf 0.022
```

Tables and charts are written to `output/`.

## Tests

```
python -m pytest
```

The tests cover hand-computed two-asset cases, the optimality conditions of the long-only GMV
portfolio, a comparison with 5,000 random portfolios, and the workbook loader. The comparison with
R needs the licensed data: it is skipped unless `DAX40_DATA` points to the folder that holds them.

One difference from R: the R script finds the long-only tangency portfolio by searching a grid of
frontier points, while this version solves for it directly. The Sharpe ratio is 3.048 in both.

## Structure

| File | Content |
|---|---|
| `dax40_frontier/data.py` | Workbook loader, total returns, simulated data |
| `dax40_frontier/portfolio.py` | Frontiers, GMV and tangency portfolios |
| `dax40_frontier/analysis.py` | Tables of weights and statistics |
| `dax40_frontier/plots.py` | Charts |
