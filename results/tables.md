**In-sample vs out-of-sample** (in-sample 02 Dec 2021 to 28 Nov 2025; out-of-sample 01 Dec 2025 to 10 Dec 2026)

| Portfolio | Sharpe: in-sample | Sharpe: out-of-sample, static | Sharpe: out-of-sample, walk-forward | CAGR: in-sample | CAGR: OOS static | CAGR: OOS walk-forward | Max DD: in-sample | Max DD: OOS static | Max DD: OOS walk-forward |
|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | 1.32 | -0.72 | -0.96 | 26.2% | -4.8% | -12.8% | -16.4% | -15.6% | -27.6% |
| Min-Volatility | 0.82 | -0.61 | -0.93 | 16.8% | -3.1% | -7.5% | -16.5% | -18.3% | -21.0% |
| Equal-Weight | 0.68 | -0.74 | -0.73 | 15.4% | -5.1% | -5.0% | -15.0% | -20.4% | -20.4% |
| Nifty 50 | 0.38 | -0.50 | -0.50 | 11.4% | -1.8% | -1.8% | -16.5% | -15.6% | -15.6% |

**Walk-forward, full period** (02 Jan 2023 to 10 Dec 2026, 48 monthly rebalances, all out of sample)

| Portfolio | CAGR before costs | CAGR after 0.1% costs | Cost drag | Volatility | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown | 1-day VaR 95% | 1-day ES 95% | Traded per year |
|---|---|---|---|---|---|---|---|---|---|---|
| Max-Sharpe | 17.5% | 16.8% | 0.69% | 15.6% | 0.66 | 1.73 | -27.6% | 1.4% | 2.2% | 585% |
| Min-Volatility | 10.7% | 10.4% | 0.26% | 11.7% | 0.35 | 0.52 | -26.3% | 1.1% | 1.5% | 239% |
| Equal-Weight | 10.0% | 10.0% | 0.08% | 12.2% | 0.31 | 0.40 | -21.7% | 1.2% | 1.6% | 72% |
| Nifty 50 | 9.5% | 9.5% | 0.00% | 12.8% | 0.27 | n/a | -15.8% | 1.2% | 1.8% | 0% |

**Static weights fitted on the in-sample period** (holdings of 0.5% or more)

| Portfolio | Weights |
|---|---|
| Max-Sharpe | SUNPHARMA 30.3%, ITC 27.4%, BHARTIARTL 20.6%, LT 15.1%, RELIANCE 3.8%, TCS 1.7%, ICICIBANK 0.7% |
| Min-Volatility | SUNPHARMA 21.6%, HINDUNILVR 18.3%, ITC 17.2%, ICICIBANK 14.7%, TCS 8.5%, HDFCBANK 8.3%, BHARTIARTL 4.9%, RELIANCE 2.3%, INFY 2.2%, LT 2.0% |

**Exact solver (SLSQP) vs the Monte Carlo pick**, both fitted on the in-sample period and then held through the out-of-sample year

| Portfolio | Method | In-sample Sharpe (fixed weights, no costs) | In-sample volatility | Effective no. of stocks | Out-of-sample Sharpe, static (after costs) | Weights (0.5% or more) |
|---|---|---|---|---|---|---|
| Max-Sharpe | Monte Carlo (25,000 draws) | 1.34 | 13.4% | 4.3 | -0.72 | SUNPHARMA 30.3%, ITC 27.4%, BHARTIARTL 20.6%, LT 15.1%, RELIANCE 3.8%, TCS 1.7%, ICICIBANK 0.7% |
| Max-Sharpe | SLSQP (exact) | 1.43 | 13.9% | 3.5 | -0.63 | BHARTIARTL 35.4%, SUNPHARMA 31.3%, ITC 23.9%, LT 9.2% |
| Min-Volatility | Monte Carlo (25,000 draws) | 0.83 | 11.9% | 6.7 | -0.61 | SUNPHARMA 21.6%, HINDUNILVR 18.3%, ITC 17.2%, ICICIBANK 14.7%, TCS 8.5%, HDFCBANK 8.3%, BHARTIARTL 4.9%, RELIANCE 2.3%, INFY 2.2%, LT 2.0% |
| Min-Volatility | SLSQP (exact) | 0.84 | 11.8% | 6.7 | -0.71 | SUNPHARMA 19.3%, ITC 18.4%, HINDUNILVR 16.1%, TCS 13.3%, HDFCBANK 11.2%, ICICIBANK 10.8%, BHARTIARTL 9.9%, RELIANCE 1.0% |

**Walk-forward, exact solver vs Monte Carlo** (02 Jan 2023 to 10 Dec 2026, after 0.1% costs)

| Portfolio | CAGR | Volatility | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown | Traded per year |
|---|---|---|---|---|---|---|
| Max-Sharpe, Monte Carlo | 16.8% | 15.6% | 0.66 | 1.73 | -27.6% | 585% |
| Max-Sharpe, SLSQP exact | 15.3% | 17.3% | 0.54 | 1.94 | -29.7% | 671% |
| Min-Volatility, Monte Carlo | 10.4% | 11.7% | 0.35 | 0.52 | -26.3% | 239% |
| Min-Volatility, SLSQP exact | 10.0% | 11.8% | 0.32 | 0.53 | -28.0% | 211% |
| Equal-Weight | 10.0% | 12.2% | 0.31 | 0.40 | -21.7% | 72% |

**How concentrated the walk-forward target weights are** (effective number of stocks = 1 / sum of squared weights, so 10 means equal weight and 1 means a single stock)

| Portfolio | Mean effective no. of stocks | Median largest weight | Months with one stock above 50% |
|---|---|---|---|
| Max-Sharpe, Monte Carlo | 3.1 | 49% | 40% (19 of 48) |
| Max-Sharpe, SLSQP exact | 2.3 | 53% | 58% (28 of 48) |
| Min-Volatility, Monte Carlo | 6.6 | 22% | 0% (0 of 48) |
| Min-Volatility, SLSQP exact | 6.4 | 22% | 0% (0 of 48) |
| Equal-Weight | 10.0 | 10% | 0% (0 of 48) |

**Risk-free sensitivity.** The whole study re-run with the rate set to 5.5% instead of 6.5%. The Monte Carlo picks are re-selected at each rate

| Risk-free rate | Max-Sharpe: expected Sharpe (avg at fit) | Max-Sharpe: delivered Sharpe (walk-forward, net) | Equal-Weight Sharpe | Nifty 50 Sharpe | Max-Sharpe static: in-sample | Max-Sharpe static: out-of-sample |
|---|---|---|---|---|---|---|
| 6.5% | 1.73 | 0.66 | 0.31 | 0.27 | 1.32 | -0.72 |
| 5.5% | 1.81 | 0.75 | 0.39 | 0.34 | 1.40 | -0.65 |
