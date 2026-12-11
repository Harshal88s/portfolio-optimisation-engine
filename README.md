# Portfolio Optimisation Engine (NSE)

Monte Carlo portfolio optimisation on 10 NSE large-cap stocks. The engine simulates **25,000 random long-only portfolios** on four years of daily prices, picks the **maximum-Sharpe** and **minimum-volatility** portfolios, and then tests them **out of sample** on the following year, against an equal-weight portfolio and the Nifty 50.

The out-of-sample test is the point of the project: a portfolio that looks best on past data is not guaranteed to stay best.

## Results

Universe: RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, HINDUNILVR, ITC, LT, BHARTIARTL, SUNPHARMA.
Risk-free rate: 6.5% a year (assumption, close to the 91-day T-bill yield). Seed 42, so every run gives the same numbers.

**In-sample (2 Dec 2021 to 28 Nov 2025), where the weights were chosen**

| Portfolio | Annual return (CAGR) | Volatility | Sharpe | Max drawdown | 1-day VaR 95% | 1-day ES 95% |
|---|---|---|---|---|---|---|
| Max-Sharpe | 26.5% | 13.4% | 1.34 | -16.2% | 1.2% | 1.8% |
| Min-Volatility | 17.0% | 11.9% | 0.83 | -16.5% | 1.1% | 1.5% |
| Equal-Weight | 15.7% | 12.7% | 0.70 | -14.8% | 1.2% | 1.7% |
| Nifty 50 | 11.4% | 13.7% | 0.38 | -16.5% | 1.3% | 2.0% |

**Out-of-sample (1 Dec 2025 to 10 Dec 2026), same weights held**

| Portfolio | Annual return (CAGR) | Volatility | Sharpe | Max drawdown | 1-day VaR 95% | 1-day ES 95% |
|---|---|---|---|---|---|---|
| Max-Sharpe | -4.7% | 14.6% | -0.70 | -15.5% | 1.5% | 2.0% |
| Min-Volatility | -3.1% | 14.1% | -0.61 | -18.3% | 1.5% | 1.9% |
| Equal-Weight | -5.3% | 14.5% | -0.75 | -20.4% | 1.4% | 1.8% |
| Nifty 50 | -1.8% | 14.7% | -0.50 | -15.6% | 1.6% | 2.0% |

Max-Sharpe weights: SUNPHARMA 30.3%, ITC 27.4%, BHARTIARTL 20.6%, LT 15.1%, RELIANCE 3.8%, TCS 1.7%, ICICIBANK 0.7%, others below 0.5%.

![Efficient frontier](results/efficient_frontier.png)
![Out-of-sample growth of Rs 1](results/out_of_sample.png)

## What the results show

1. **In-sample, optimisation looks very strong**: Sharpe 1.34 for max-Sharpe against 0.70 for equal weight.
2. **Out of sample, most of that edge disappears.** The max-Sharpe portfolio beat equal weight by only about 0.6 percentage points of return, and all three portfolios trailed the Nifty 50 in a falling year.
3. **Why:** the optimiser leans on the stocks with the highest past returns (four stocks hold 93% of the weight). Mean returns are estimated with large error, so a concentrated portfolio built on them carries that error forward. The max-Sharpe portfolio did have the smallest drawdown of the three (-15.5% vs -20.4% for equal weight).
4. **What I would try next:** shrink the expected-return and covariance estimates (e.g. Ledoit-Wolf), cap single-stock weights, and re-optimise on a rolling window instead of once.

## Method

| Step | Detail | Code |
|---|---|---|
| Data | Daily adjusted close prices from Yahoo Finance, cached in `data/` so results can be reproduced offline | `poe/data.py` |
| Returns | Simple daily returns; annualised with 252 trading days | `poe/metrics.py` |
| Simulation | 25,000 weight vectors drawn uniformly from the simplex (Dirichlet, alpha = 1): long-only, fully invested | `poe/optimiser.py` |
| Scoring | Expected return = mean x 252, volatility = sqrt(w' Σ w) with Σ the annualised covariance, Sharpe = (return - risk-free) / volatility | `poe/optimiser.py` |
| Test | Weights fixed from the in-sample period and applied to the next year (rebalanced daily to target weights, no costs) | `poe/backtest.py` |
| Risk | CAGR, volatility, Sharpe, maximum drawdown, historical 1-day VaR and Expected Shortfall at 95% | `poe/metrics.py` |

## Limitations

- **Selection bias:** the 10 stocks are today's large caps, which already did well. A fair test would pick the universe as it stood at the start date.
- **Benchmark:** the Nifty 50 series is a price index (no dividends), while the stock prices are dividend-adjusted, which flatters the portfolios by roughly 1 to 1.5% a year.
- **No costs or taxes**, and daily rebalancing is an idealisation.
- **Random search** only approximates the true optimum; a quadratic optimiser would find it exactly.
- The frontier chart plots the arithmetic annualised mean; the tables report compound annual growth (CAGR).

## Run it

```bash
pip install -r requirements.txt
python run.py          # prints the tables and rewrites results/
python -m pytest -q    # 7 unit tests
```

Delete the CSVs in `data/` to download fresh prices; change `TICKERS`, the dates or `RISK_FREE` at the top of `run.py`.
