# Portfolio Optimisation Engine (NSE)

Monte Carlo portfolio optimisation on 10 NSE large-cap stocks, tested the way a real portfolio would be run: **re-optimised every month on data available at the time, paying 0.1% on every rupee traded**, and compared with what the optimiser promised in-sample.

The engine simulates **25,000 random long-only portfolios**, picks the **maximum-Sharpe** and **minimum-volatility** portfolios, and tests them two ways against an equal-weight portfolio and the Nifty 50:

1. **Static split:** fit once on Dec 2021 to Nov 2025 (in-sample), then hold the weights through Dec 2025 to Dec 2026 (out-of-sample).
2. **Walk-forward:** on the first trading day of every month from Jan 2023, re-fit on the trailing 252 trading days and trade to the new weights. 48 rebalances, every return out of sample.

The point of the project is the gap between the two: a portfolio that looks best on past data is not guaranteed to stay best.

*Results generated 13 Dec 2026 from cached prices ending 10 Dec 2026.*

## Results

Universe: RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, HINDUNILVR, ITC, LT, BHARTIARTL, SUNPHARMA.
Risk-free rate 6.5% a year (assumption, close to the 91-day T-bill yield). Seed 42, so every run gives the same numbers. All portfolio returns are **after 0.1% transaction costs**; the Nifty 50 is buy-and-hold with no costs.

### In-sample vs out-of-sample

In-sample 02 Dec 2021 to 28 Nov 2025 (weights fitted and scored on the same data). Out-of-sample 01 Dec 2025 to 10 Dec 2026, with either the in-sample weights held (**static**, rebalanced back to target monthly) or the monthly **walk-forward** weights.

| Portfolio | Sharpe in-sample | Sharpe OOS static | Sharpe OOS walk-forward | CAGR in-sample | CAGR OOS static | CAGR OOS walk-forward | Max DD in-sample | Max DD OOS static | Max DD OOS walk-forward |
|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | **1.32** | -0.72 | **-0.96** | 26.2% | -4.8% | -12.8% | -16.4% | -15.6% | -27.6% |
| Min-Volatility | 0.82 | -0.61 | -0.93 | 16.8% | -3.1% | -7.5% | -16.5% | -18.3% | -21.0% |
| Equal-Weight | 0.68 | -0.74 | -0.73 | 15.4% | -5.1% | -5.0% | -15.0% | -20.4% | -20.4% |
| Nifty 50 | 0.38 | -0.50 | -0.50 | 11.4% | -1.8% | -1.8% | -16.5% | -15.6% | -15.6% |

### Walk-forward, full period (02 Jan 2023 to 10 Dec 2026)

48 monthly rebalances, each fitted on the previous 252 trading days only.

| Portfolio | CAGR before costs | CAGR after costs | Cost drag | Volatility | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown | 1-day VaR 95% | 1-day ES 95% | Traded per year |
|---|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | 17.5% | **16.8%** | 0.69% | 15.6% | **0.66** | **1.73** | **-27.6%** | 1.4% | 2.2% | 585% |
| Min-Volatility | 10.7% | 10.4% | 0.26% | 11.7% | 0.35 | 0.52 | -26.3% | 1.1% | 1.5% | 239% |
| Equal-Weight | 10.0% | 10.0% | 0.08% | 12.2% | 0.31 | 0.40 | -21.7% | 1.2% | 1.6% | 72% |
| Nifty 50 | 9.5% | 9.5% | 0.00% | 12.8% | 0.27 | n/a | -15.8% | 1.2% | 1.8% | 0% |

"Avg in-sample Sharpe at fit" is the Sharpe each month's chosen portfolio had on its own training window, averaged over the 48 fits: what the optimiser expected. "Traded per year" is the value bought plus sold per year as a share of the portfolio (585% means the whole portfolio is replaced roughly three times a year).

Walk-forward max-Sharpe by calendar year, after costs, against the Nifty 50: 2023 **+51.3%** vs +20.0%; 2024 **+27.7%** vs +8.8%; 2025 +8.0% vs +10.5%; 2026 to 10 Dec **-12.7%** vs -1.6%.

### Static weights fitted in-sample

| Portfolio | Weights (holdings of 0.5% or more) |
|---|---|
| Max-Sharpe | SUNPHARMA 30.3%, ITC 27.4%, BHARTIARTL 20.6%, LT 15.1%, RELIANCE 3.8%, TCS 1.7%, ICICIBANK 0.7% |
| Min-Volatility | SUNPHARMA 21.6%, HINDUNILVR 18.3%, ITC 17.2%, ICICIBANK 14.7%, TCS 8.5%, HDFCBANK 8.3%, BHARTIARTL 4.9%, RELIANCE 2.3%, INFY 2.2%, LT 2.0% |

The latest walk-forward max-Sharpe portfolio (Dec 2026) holds **72.9% in ICICIBANK**: the optimiser routinely concentrates in whichever stock had the best trailing year.

## Charts

**1. Efficient frontier.** The grey cloud is the 25,000 random portfolios in-sample, darker = higher Sharpe; the dotted line is the capital market line through the max-Sharpe portfolio. Each arrow runs from where a portfolio sat in-sample (filled) to where the same weights landed out of sample (hollow). All three end up in the same place below zero: the in-sample ranking did not survive.

![Efficient frontier](results/efficient_frontier.png)

**2. Walk-forward growth of Rs 1 and drawdown.** Top: value of Rs 1 after costs. Bottom: distance below the previous peak.

![Growth and drawdown](results/drawdown.png)

**3. Rolling Sharpe.** Sharpe ratio over the trailing 252 trading days of the walk-forward portfolios.

![Rolling Sharpe](results/rolling_sharpe.png)

## What the results show

1. **The in-sample Sharpe is an overestimate.** Across 48 walk-forward fits, the max-Sharpe portfolio expected a Sharpe of 1.73 on average and delivered 0.66 after costs, about 38% of the promise. In the static test it went from 1.32 in-sample to -0.72 out of sample.
2. **Over four years, re-optimising paid, but with more risk.** Walk-forward max-Sharpe compounded at 16.8% a year after costs against 9.5% for the Nifty 50 and 10.0% for equal weight, with the best Sharpe (0.66). It also had the deepest drawdown (-27.6% against -15.8% for the Nifty) and higher volatility (15.6% against 12.8%).
3. **All of that edge came in 2023 and 2024.** Max-Sharpe beat the Nifty by 31 and 19 percentage points in those years, then trailed it in 2025 and 2026. In the hold-out year the walk-forward version did worse than simply holding the static weights (-12.8% against -4.8%), because it kept moving into the stocks with the best trailing year just as they fell.
4. **Min-volatility did not protect the downside out of sample.** Its drawdown (-26.3%) was far worse than the Nifty's (-15.8%): low past volatility of a concentrated 10-stock basket did not mean low future volatility.
5. **Costs at 0.1% are small but scale with turnover.** Cost drag is roughly cost x turnover: 0.69% a year for max-Sharpe (585% traded) against 0.08% for equal weight (72%). At a more realistic all-in cost for Indian delivery trades, the drag on max-Sharpe would be several times larger.
6. **What I would try next:** shrink the return and covariance estimates (e.g. Ledoit-Wolf, or drop expected returns and use risk parity), cap single-stock weights at 20 to 25%, add a turnover penalty or a no-trade band, and test longer look-back windows.

## Method

| Step | Detail | Code |
|---|---|---|
| Data | Daily adjusted close prices from Yahoo Finance, cached in `data/` so results reproduce offline | `poe/data.py` |
| Returns | Simple daily returns; annualised with 252 trading days | `poe/metrics.py` |
| Simulation | 25,000 weight vectors drawn uniformly from the simplex (Dirichlet, alpha = 1): long-only, fully invested | `poe/optimiser.py` |
| Scoring | Expected return = mean x 252, volatility = sqrt(w' Σ w) with Σ the annualised covariance, Sharpe = (return - risk-free) / volatility | `poe/optimiser.py` |
| Rebalancing | First trading day of each month. Trades happen at the previous close, so new weights earn that day's return onwards. Between rebalances holdings drift with prices | `poe/backtest.py` (`run_backtest`, `rebalance_dates`) |
| Transaction cost | 0.1% of value traded: cost = 0.001 x Σ abs(target weight - drifted weight), deducted on the rebalance day. Buying in from cash counts as trading | `poe/backtest.py` |
| Static test | Weights fitted once on the in-sample period; in-sample and out-of-sample both rebalanced monthly to those weights, with costs | `fixed_weight_backtest` |
| Walk-forward | Each month, fit on the 252 trading days strictly before the rebalance date (no look-ahead, checked by a unit test), then trade to the new weights | `walk_forward` |
| Risk | CAGR, volatility, Sharpe, maximum drawdown, historical 1-day VaR and Expected Shortfall at 95%, drawdown series, rolling Sharpe | `poe/metrics.py` |

## Limitations

- **Selection bias:** the 10 stocks are today's large caps, which already did well. A fair test would pick the universe as it stood at the start date.
- **Benchmark:** the Nifty 50 series is a price index (no dividends), while the stock prices are dividend-adjusted, which flatters the portfolios by roughly 1 to 1.5% a year. The Nifty is also charged no costs.
- **Costs:** a flat 0.1% per rupee traded; no taxes, market impact or bid-ask spread. Securities transaction tax on Indian delivery trades is itself about 0.1% on each side, so 0.1% all-in is optimistic.
- **Short history:** four years of walk-forward results, in one market, on 10 stocks. The standard error of a Sharpe ratio over four years is about 0.5, so the gap between the strategies (0.66 against 0.27) is within what chance alone could produce.
- **Random search** only approximates the true optimum; a quadratic optimiser would find it exactly.
- The frontier chart plots the arithmetic annualised mean; the tables report compound annual growth (CAGR).

## Run it

```bash
pip install -r requirements.txt
```

```bash
python run.py
```

```bash
python -m pytest -q
```

`run.py` prints the tables and rewrites `results/` (the three charts, `results.json` and `tables.md`) in a few seconds. The test suite has 14 unit tests, including checks that costs are charged on the value traded and that the walk-forward never sees data from the rebalance day or later.

Delete the CSVs in `data/` to download fresh prices. Change `TICKERS`, the dates, `RISK_FREE`, `COST`, `LOOKBACK` or `ROLLING` at the top of `run.py`.
