"""Run the full study: download prices, simulate portfolios in-sample, test them out-of-sample, save results.

    python run.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from poe.backtest import portfolio_returns, split
from poe.data import load_prices
from poe.metrics import daily_returns, summary
from poe.optimiser import best_portfolios, simulate

TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
           "HINDUNILVR.NS", "ITC.NS", "LT.NS", "BHARTIARTL.NS", "SUNPHARMA.NS"]
BENCHMARK = "^NSEI"                  # Nifty 50 index (price index, excludes dividends)
START, END = "2021-12-01", "2026-12-11"
TEST_START = "2025-12-01"            # last ~12 months are held out
RISK_FREE = 0.065                    # assumed annual risk-free rate (approx. 91-day T-bill yield)
N_PORTFOLIOS, SEED = 25_000, 42

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def pct(x):
    return f"{x * 100:.1f}%"


def main():
    OUT.mkdir(exist_ok=True)
    prices = load_prices(TICKERS, START, END, ROOT / "data" / "nse_prices.csv")
    bench = load_prices([BENCHMARK], START, END, ROOT / "data" / "nifty50.csv").iloc[:, 0]
    rets = daily_returns(prices)
    bench_rets = daily_returns(bench.to_frame()).iloc[:, 0]
    train, test = split(rets, TEST_START)

    table = simulate(train, N_PORTFOLIOS, RISK_FREE, SEED)
    picks = best_portfolios(table, list(rets.columns))
    equal = pd.Series(1 / rets.shape[1], index=rets.columns)
    strategies = {"Max-Sharpe": picks["max_sharpe"], "Min-Volatility": picks["min_volatility"], "Equal-Weight": equal}

    report = {"universe": list(rets.columns), "risk_free": RISK_FREE, "n_portfolios": N_PORTFOLIOS, "seed": SEED,
              "in_sample": [str(train.index[0].date()), str(train.index[-1].date())],
              "out_of_sample": [str(test.index[0].date()), str(test.index[-1].date())],
              "weights": {k: v.round(4).to_dict() for k, v in strategies.items()}, "stats": {}}
    for period, data in (("in_sample", train), ("out_of_sample", test)):
        report["stats"][period] = {k: summary(portfolio_returns(data, w), RISK_FREE) for k, w in strategies.items()}
        b = bench_rets.reindex(data.index).dropna()
        report["stats"][period]["Nifty 50"] = summary(b, RISK_FREE)
    (OUT / "results.json").write_text(json.dumps(report, indent=2, default=float))

    # Efficient-frontier scatter of the simulated portfolios
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(table["volatility"], table["return"], c=table["sharpe"], s=3, cmap="viridis")
    for name, w, marker in (("Max-Sharpe", picks["max_sharpe"], "*"), ("Min-Volatility", picks["min_volatility"], "D")):
        row = table.loc[(table[list(rets.columns)] == w.values).all(axis=1)].iloc[0]
        ax.scatter(row["volatility"], row["return"], marker=marker, s=200, c="red", edgecolors="k", label=name)
    fig.colorbar(sc, label="Sharpe ratio")
    ax.set(xlabel="Annual volatility", ylabel="Annual expected return",
           title=f"{N_PORTFOLIOS:,} random portfolios (in-sample {report['in_sample'][0]} to {report['in_sample'][1]})")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "efficient_frontier.png", dpi=150); plt.close(fig)

    # Out-of-sample growth of Rs 1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, w in strategies.items():
        (1 + portfolio_returns(test, w)).cumprod().plot(ax=ax, label=k)
    (1 + bench_rets.reindex(test.index).dropna()).cumprod().plot(ax=ax, label="Nifty 50", ls="--", c="grey")
    ax.set(title="Out-of-sample: growth of Rs 1 (weights fixed from in-sample period)", ylabel="Value", xlabel="")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "out_of_sample.png", dpi=150); plt.close(fig)

    for period in ("in_sample", "out_of_sample"):
        print(f"\n{period} {report[period][0]} to {report[period][1]}")
        for k, s in report["stats"][period].items():
            print(f"  {k:15s} return {pct(s['annual_return']):>7s}  vol {pct(s['annual_volatility']):>6s}  "
                  f"Sharpe {s['sharpe']:5.2f}  maxDD {pct(s['max_drawdown']):>7s}  VaR95 {pct(s['var_95_1d'])}  ES95 {pct(s['es_95_1d'])}")
    print("\nMax-Sharpe weights:", {k: pct(v) for k, v in picks["max_sharpe"].items() if v >= 0.005})


if __name__ == "__main__":
    main()
