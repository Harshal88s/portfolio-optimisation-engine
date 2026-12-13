# Portfolio Optimisation Engine (NSE)

**What a portfolio optimiser promises, and what it delivers.** Monte Carlo mean-variance optimisation on 10 NSE large-cap stocks, tested the way a portfolio would actually be run: re-optimised every month using only data available at the time, paying 0.1% on every rupee traded, and compared with an equal-weight portfolio and the Nifty 50.

![Expected vs delivered Sharpe](results/promised_vs_delivered.png)

*Generated from `results/results.json`. "Expected" is the Sharpe each monthly portfolio had on its own training window, averaged over 48 refits. "Delivered" is the Sharpe actually earned afterwards, after costs.*

## Headline result

| Max-Sharpe portfolio | Value |
|---|---|
| Sharpe the optimiser expected (average over 48 monthly fits) | **1.73** |
| Sharpe delivered out of sample, after 0.1% costs | **0.66** (about 38% of the promise) |
| Static test: in-sample Sharpe, then the held-out year (Dec 2025 to Dec 2026) | **1.32, then -0.72** |
| Walk-forward CAGR after costs vs Nifty 50 | 16.8% vs 9.5% |
| Walk-forward max drawdown vs Nifty 50 | -27.6% vs -15.8% |

The full-period gap over the Nifty is **not statistically distinguishable from noise** with four years of data (see [Limitations](#limitations)). The point of the project is the gap between in-sample promise and out-of-sample result, not a claim that the strategy beats the market.

Results generated 14 Dec 2026 from cached prices; the last price observation is 10 Dec 2026.

## What this project does

1. Simulates 25,000 random long-only, fully invested portfolios and picks the maximum-Sharpe and minimum-volatility ones.
2. **Static test.** Fits once on 02 Dec 2021 to 28 Nov 2025 (in-sample), then holds those weights through 01 Dec 2025 to 10 Dec 2026 (out-of-sample).
3. **Walk-forward test.** On the first trading day of every month from Jan 2023, re-fits on the trailing 252 trading days and trades to the new weights. 48 rebalances; every return is out of sample.
4. Reports return, volatility, Sharpe, maximum drawdown, historical 1-day VaR and Expected Shortfall at 95%, turnover and cost drag against equal weight and the Nifty 50.

## Results

Universe: RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, HINDUNILVR, ITC, LT, BHARTIARTL, SUNPHARMA. Risk-free rate 6.5% a year, a fixed assumption (a 5.5% sensitivity run is below). Seed 42, so every run gives the same numbers. All portfolio returns are after 0.1% transaction costs; the Nifty 50 is buy-and-hold with no costs.

### In-sample vs out-of-sample

| Portfolio | Sharpe in-sample | Sharpe OOS static | Sharpe OOS walk-forward | CAGR in-sample | CAGR OOS static | CAGR OOS walk-forward | Max DD in-sample | Max DD OOS static | Max DD OOS walk-forward |
|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | 1.32 | -0.72 | -0.96 | 26.2% | -4.8% | -12.8% | -16.4% | -15.6% | -27.6% |
| Min-Volatility | 0.82 | -0.61 | -0.93 | 16.8% | -3.1% | -7.5% | -16.5% | -18.3% | -21.0% |
| Equal-Weight | 0.68 | -0.74 | -0.73 | 15.4% | -5.1% | -5.0% | -15.0% | -20.4% | -20.4% |
| Nifty 50 | 0.38 | -0.50 | -0.50 | 11.4% | -1.8% | -1.8% | -16.5% | -15.6% | -15.6% |

In-sample is 02 Dec 2021 to 28 Nov 2025 (weights fitted and scored on the same data). Out-of-sample is 01 Dec 2025 to 10 Dec 2026, using either the in-sample weights held (static, rebalanced back to target monthly) or the monthly walk-forward weights.

### Walk-forward, full period (02 Jan 2023 to 10 Dec 2026)

| Portfolio | CAGR before costs | CAGR after costs | Cost drag | Volatility | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown | 1-day VaR 95% | 1-day ES 95% | Traded per year |
|---|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | 17.5% | 16.8% | 0.69% | 15.6% | 0.66 | 1.73 | -27.6% | 1.4% | 2.2% | 585% |
| Min-Volatility | 10.7% | 10.4% | 0.26% | 11.7% | 0.35 | 0.52 | -26.3% | 1.1% | 1.5% | 239% |
| Equal-Weight | 10.0% | 10.0% | 0.08% | 12.2% | 0.31 | 0.40 | -21.7% | 1.2% | 1.6% | 72% |
| Nifty 50 | 9.5% | 9.5% | 0.00% | 12.8% | 0.27 | n/a | -15.8% | 1.2% | 1.8% | 0% |

"Traded per year" is the value bought plus sold per year as a share of the portfolio (585% means the whole portfolio is replaced roughly three times a year).

Walk-forward max-Sharpe by calendar year, after costs, against the Nifty 50:

| Year | Max-Sharpe | Nifty 50 |
|---|---|---|
| 2023 | +51.3% | +20.0% |
| 2024 | +27.7% | +8.8% |
| 2025 | +8.0% | +10.5% |
| 2026 (to 10 Dec) | -12.7% | -1.6% |

### Static weights fitted in-sample

| Portfolio | Weights (holdings of 0.5% or more) |
|---|---|
| Max-Sharpe | SUNPHARMA 30.3%, ITC 27.4%, BHARTIARTL 20.6%, LT 15.1%, RELIANCE 3.8%, TCS 1.7%, ICICIBANK 0.7% |
| Min-Volatility | SUNPHARMA 21.6%, HINDUNILVR 18.3%, ITC 17.2%, ICICIBANK 14.7%, TCS 8.5%, HDFCBANK 8.3%, BHARTIARTL 4.9%, RELIANCE 2.3%, INFY 2.2%, LT 2.0% |

Four stocks make up 93.4% of the static max-Sharpe portfolio. The latest walk-forward max-Sharpe portfolio (Dec 2026) holds 72.9% in ICICIBANK.

### Exact solver vs Monte Carlo

Random search only approximates the optimum, so the repo also solves the same problem exactly with SLSQP (`scipy.optimize.minimize`; long-only, fully invested, several starting points for max-Sharpe). Both are fitted on the same in-sample window and scored the same way.

| Portfolio | Method | In-sample Sharpe (fixed weights, no costs) | Out-of-sample Sharpe, static (after costs) | Effective no. of stocks |
|---|---|---|---|---|
| Max-Sharpe | Monte Carlo (25,000 draws) | 1.34 | -0.72 | 4.3 |
| Max-Sharpe | SLSQP (exact) | 1.43 | -0.63 | 3.5 |
| Min-Volatility | Monte Carlo (25,000 draws) | 0.83 | -0.61 | 6.7 |
| Min-Volatility | SLSQP (exact) | 0.84 | -0.71 | 6.7 |

Walk-forward over the full period, after 0.1% costs:

| Portfolio | CAGR | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown |
|---|---|---|---|---|
| Max-Sharpe, Monte Carlo | 16.8% | 0.66 | 1.73 | -27.6% |
| Max-Sharpe, SLSQP exact | 15.3% | 0.54 | 1.94 | -29.7% |

The exact solver finds a better in-sample portfolio (1.43 against 1.34 on the static fit) and a higher expected Sharpe at each refit (1.94 against 1.73), but it delivered a lower Sharpe out of sample (0.54 against 0.66). A better optimiser makes the in-sample fit better, not the out-of-sample result. That is the same overfitting the project measures, seen from a second angle. The Monte Carlo pick is partly regularised by its own sampling: only about 2% of random Dirichlet draws put more than half the portfolio in one stock, so it tends to land on more diversified portfolios than the true optimum. The headline results above use the Monte Carlo version; full tables are in `results/tables.md`.

### How concentrated the optimiser gets

Effective number of stocks is $1 / \sum_i w_i^2$: 10 for equal weight, 1 for a single stock.

| Portfolio | Mean effective no. of stocks (of 10) | Median largest weight | Months with one stock above 50% |
|---|---|---|---|
| Max-Sharpe, Monte Carlo | 3.1 | 49% | 40% (19 of 48) |
| Max-Sharpe, SLSQP exact | 2.3 | 53% | 58% (28 of 48) |
| Min-Volatility, Monte Carlo | 6.6 | 22% | 0% (0 of 48) |
| Equal-Weight | 10.0 | 10% | 0% (0 of 48) |

![Walk-forward max-Sharpe weights](results/walk_forward_weights.png)

### Sensitivity to the risk-free rate

The whole study re-run with 5.5% instead of 6.5%, with the Monte Carlo picks re-selected at each rate:

| Risk-free rate | Max-Sharpe expected (avg at fit) | Max-Sharpe delivered (walk-forward, net) | Equal-Weight | Nifty 50 | Max-Sharpe static: in-sample, then out-of-sample |
|---|---|---|---|---|---|
| 6.5% | 1.73 | 0.66 | 0.31 | 0.27 | 1.32, then -0.72 |
| 5.5% | 1.81 | 0.75 | 0.39 | 0.34 | 1.40, then -0.65 |

A lower risk-free rate raises every Sharpe ratio by a similar amount, and the gap between expected and delivered does not close (1.81 against 0.75). The conclusion does not depend on the rate.

## Charts

**1. Monte Carlo portfolio cloud and in-sample vs out-of-sample movement.** The grey cloud is the 25,000 random portfolios in-sample, darker = higher Sharpe; its upper-left edge approximates the efficient frontier. The dotted line is the capital market line through the max-Sharpe portfolio. Each arrow runs from where a portfolio sat in-sample (filled) to where the same weights landed out of sample (hollow). All three end up below zero.

![Efficient frontier](results/efficient_frontier.png)

**2. Walk-forward growth of Rs 1 and drawdown.** Top: value of Rs 1 after costs. Bottom: distance below the previous peak.

![Growth and drawdown](results/drawdown.png)

**3. Rolling Sharpe.** Sharpe ratio over the trailing 252 trading days of the walk-forward portfolios.

![Rolling Sharpe](results/rolling_sharpe.png)

## What the results show

- **The in-sample Sharpe is an overestimate.** Across 48 walk-forward fits the max-Sharpe portfolio expected a Sharpe of 1.73 on average and delivered 0.66 after costs. In the static test it went from 1.32 in-sample to -0.72 out of sample.
- **Over four years, re-optimising paid, but with more risk.** Walk-forward max-Sharpe compounded at 16.8% a year after costs against 9.5% for the Nifty 50 and 10.0% for equal weight, with the best Sharpe (0.66). It also had the deepest drawdown (-27.6% against -15.8%) and higher volatility (15.6% against 12.8%).
- **All of that edge came in 2023 and 2024.** Max-Sharpe beat the Nifty by 31 and 19 percentage points in those years, then trailed it in 2025 and 2026. In the hold-out year the walk-forward version did worse than holding the static weights (-12.8% against -4.8%), because it kept moving into the stocks with the best trailing year just as they fell.
- **The optimiser concentrates.** With 10 stocks available, the walk-forward max-Sharpe portfolio held an effective 3.1 stocks on average, and one stock was above 50% in 19 of 48 months. The latest portfolio is 72.9% in one name. Only equal weight is actually diversified.
- **Min-volatility did not protect the downside out of sample.** Its drawdown (-26.3%) was far worse than the Nifty's (-15.8%): low past volatility of a concentrated basket did not mean low future volatility.
- **Costs are small but scale with turnover.** Cost drag is roughly cost x turnover: 0.69% a year for max-Sharpe (585% traded) against 0.08% for equal weight (72%).

## Mathematical framework

Daily simple returns $r_t = P_t / P_{t-1} - 1$ from dividend-adjusted closes, annualised with 252 trading days.

**Inputs.** $\mu = 252 \cdot \bar r$ and $\Sigma = 252 \cdot \operatorname{Cov}(r)$, estimated on the training window only.

**Portfolio score** for weights $w$ ($w_i \ge 0$, $\sum_i w_i = 1$):

$$\mu_p = w^\top \mu, \qquad \sigma_p = \sqrt{w^\top \Sigma w}, \qquad S = \frac{\mu_p - r_f}{\sigma_p}$$

**Search.** 25,000 weight vectors drawn uniformly from the simplex, $w \sim \text{Dirichlet}(1, \dots, 1)$. The maximum-$S$ and minimum-$\sigma_p$ draws are selected. This approximates, but does not solve exactly, the optimisation; `solve_exact` solves it with SLSQP for comparison.

**Rebalancing and costs.** Between rebalances, holdings drift: $w \leftarrow w(1 + r) / (1 + w^\top r)$. At a rebalance the cost is $c \sum_i |w^{\text{target}}_i - w^{\text{drifted}}_i|$ with $c = 0.1\%$, deducted from that day's return: $R^{\text{net}} = (1 - \text{cost})(1 + R^{\text{gross}}) - 1$. Buying in from cash counts as trading.

**Walk-forward.** For the rebalance on date $d$, weights are fitted on the 252 trading days strictly before $d$ and earn returns from $d$ onwards.

**Risk metrics.** CAGR $= \prod(1 + R)^{252/n} - 1$; Sharpe from realised daily returns $= \overline{(R - r_f/252)} / \sigma_R \cdot \sqrt{252}$; maximum drawdown of the wealth series; historical 1-day $\text{VaR}_{95\%} = -q_{5\%}(R)$ and $\text{ES}_{95\%} = -\mathbb{E}[R \mid R \le q_{5\%}]$.

**Sampling error.** A standard approximation for the standard error of an annualised Sharpe ratio over $T$ years is $\sqrt{(1 + S^2/2)/T}$, about 0.5 for four years and about 1 for one year.

## Method summary

| Step | Detail | Code |
|---|---|---|
| Data | Daily adjusted close prices from Yahoo Finance, cached in `data/` so results reproduce offline | `poe/data.py` |
| Returns | Simple daily returns, annualised with 252 trading days | `poe/metrics.py` |
| Simulation | 25,000 weight vectors from the simplex (Dirichlet, alpha = 1): long-only, fully invested | `poe/optimiser.py` |
| Exact solver | SLSQP max-Sharpe and min-volatility, long-only, several starting points | `poe/optimiser.py` (`solve_exact`) |
| Scoring | Expected return = mean x 252, volatility = sqrt(w' Σ w), Sharpe = (return - risk-free) / volatility | `poe/optimiser.py` |
| Rebalancing | First trading day of each month. Trades happen at the previous close, so new weights earn that day's return onwards. Holdings drift between rebalances | `poe/backtest.py` (`run_backtest`, `rebalance_dates`) |
| Transaction cost | 0.1% of value traded, deducted on the rebalance day | `poe/backtest.py` |
| Static test | Weights fitted once in-sample; in-sample and out-of-sample both rebalanced monthly to those weights, with costs | `poe/backtest.py` (`fixed_weight_backtest`) |
| Walk-forward | Each month, fit on the 252 trading days strictly before the rebalance date, then trade to the new weights | `poe/backtest.py` (`walk_forward`) |
| Risk | CAGR, volatility, Sharpe, max drawdown, historical VaR and ES at 95%, drawdown series, rolling Sharpe | `poe/metrics.py` |

## Limitations

- **Selection bias.** The 10 stocks are today's large caps, which already did well. A fair test would choose the universe as it stood at the start date (point-in-time index membership).
- **Benchmark mismatch.** The Nifty 50 series is a price index (no dividends), while the stock prices are dividend-adjusted. This flatters the portfolios by roughly 1 to 1.5% a year. The Nifty is also charged no costs.
- **Costs.** A flat 0.1% per rupee traded; no taxes, market impact or bid-ask spread. Securities transaction tax on equity delivery trades is itself 0.1% on each side (NSE, rates in force from 1 April 2026), so 0.1% all-in is optimistic and the drag on the high-turnover max-Sharpe portfolio would be several times larger at realistic costs.
- **Short history.** Four years of walk-forward results, in one market, on 10 stocks. The standard error of a Sharpe ratio over four years is about 0.5, so the gap between max-Sharpe and the Nifty (0.66 against 0.27) is within what chance alone could produce. The 12-month static hold-out has a standard error of about 1, so its Sharpe ratios are very imprecise.
- **Risk-free rate.** A fixed 6.5% a year assumption for the whole period, chosen conservatively. Recent 91-day Treasury bill auction cut-offs have been lower (roughly 5.3% to 5.5%, RBI), and I have not checked the 2023 to 2024 yields. The 5.5% re-run above raises every Sharpe ratio by about 0.08 to 0.09 and leaves the conclusion unchanged.
- **Optimiser.** The headline results use random search, which only approximates the true optimum. The exact SLSQP comparison above shows that solving it exactly does not improve out-of-sample results. Neither method applies shrinkage, weight caps or a turnover limit.
- **Estimation.** Expected returns are plain historical means, the noisiest input to the model. No shrinkage, weight caps or turnover control.
- The frontier chart plots the arithmetic annualised mean; the tables report compound annual growth (CAGR).

## Relationship to the earlier project

[Portfolio-Optimizer](https://github.com/Harshal88s/Portfolio-Optimizer) is the first version: four stocks, 18 Nov 2020 to 17 Nov 2025, exact SLSQP and Monte Carlo, quarterly walk-forward, risk-free 5.5%. This project is not a like-for-like rerun of it. The universe (10 large caps instead of four stocks including one small cap), the window (Dec 2021 to Dec 2026), the risk-free rate, the rebalancing frequency and the headline optimiser (random search here, exact SLSQP there) all differ, so differences in results should not be attributed to market conditions alone.

## What I would try next

- Shrink the return and covariance estimates (Ledoit-Wolf), or drop expected returns and use risk parity.
- Cap single-stock weights at 20 to 25%.
- Add a turnover penalty or a no-trade band.
- Test longer look-back windows and other cost assumptions.
- Add bootstrap confidence intervals on Sharpe differences, and a total-return benchmark.
- Use a point-in-time universe.

## Project structure

```
.
├── run.py                  # runs the full study, rewrites results/
├── poe/
│   ├── data.py             # download and cache prices
│   ├── optimiser.py        # Monte Carlo simulation and selection, exact SLSQP solver
│   ├── backtest.py         # costs, static split, walk-forward
│   └── metrics.py          # return and risk statistics, concentration
├── scripts/promised_vs_delivered.py   # builds the headline chart from results.json
├── tests/test_engine.py    # 18 unit tests
├── data/                   # cached prices (stocks and Nifty 50)
├── results/                # charts, results.json, tables.md
├── requirements.txt
└── LICENSE                 # MIT
```

## Run it

```bash
pip install -r requirements.txt
python run.py
python -m pytest -q
```

`run.py` prints the tables and rewrites `results/` (a few seconds). The test suite has 18 unit tests, including checks that costs are charged on the value traded, that the walk-forward never sees data from the rebalance day or later, and that the SLSQP solver matches the closed-form answer on a two-asset case and beats random search.

Delete the CSVs in `data/` to download fresh prices. Change `TICKERS`, the dates, `RISK_FREE`, `COST`, `LOOKBACK` or `ROLLING` at the top of `run.py`.

## Data note

Prices come from Yahoo Finance's public chart endpoint and are cached in `data/` only so the analysis can be reproduced. Adjusted prices can be revised by the provider. This is a research project, not investment advice.
