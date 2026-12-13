"""Run the full study and rewrite results/ (tables, JSON and the three charts).

    python run.py

1. Static split: fit Monte Carlo max-Sharpe / min-volatility weights once on the in-sample period,
   then hold them (rebalanced monthly, 0.1% cost) through the out-of-sample year.
2. Walk-forward: every month, re-fit on the trailing 252 trading days and trade to the new weights,
   paying 0.1% of the value traded. Every walk-forward return is out of sample.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poe.backtest import annual_turnover, fixed_weight_backtest, split, walk_forward
from poe.data import load_prices
from poe.metrics import (TRADING_DAYS, annual_return, concentration, daily_returns, drawdown_series, effective_n,
                         rolling_sharpe, summary)
from poe.optimiser import best_portfolios, simulate, solve_exact

TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
           "HINDUNILVR.NS", "ITC.NS", "LT.NS", "BHARTIARTL.NS", "SUNPHARMA.NS"]
BENCHMARK = "^NSEI"                  # Nifty 50 index (price index, excludes dividends)
START, END = "2021-12-01", "2026-12-11"
TEST_START = "2025-12-01"            # last ~12 months are held out for the static test
RISK_FREE = 0.065                    # assumed annual risk-free rate (approx. 91-day T-bill yield)
N_PORTFOLIOS, SEED = 25_000, 42
COST = 0.001                         # 0.1% of the value traded, charged at every rebalance
LOOKBACK = 252                       # walk-forward training window (trading days, ~1 year)
ROLLING = 252                        # window of the rolling-Sharpe chart
RISK_FREE_ALT = 0.055                # sensitivity run: recent 91-day T-bill auctions cleared at roughly 5.3% to 5.5%

ROOT = Path(__file__).parent
OUT = ROOT / "results"
COLORS = {"Max-Sharpe": "#257de0", "Min-Volatility": "#f47230", "Equal-Weight": "#00b894", "Nifty 50": "#666666"}
INK, INK_2, GRID = "#191919", "#666666", "#e5e7eb"


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def fmt_date(d):
    return pd.Timestamp(d).strftime("%d %b %Y")


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9ca3af")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.title.set_color(INK)


def label_line_ends(ax, series: dict, fmt):
    """Direct labels at the right end of each line, nudged apart vertically so they do not overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    placed = None
    for y, k in sorted((s.iloc[-1], k) for k, s in series.items()):
        y_txt = y if placed is None else max(y, placed + gap)
        placed = y_txt
        x = series[k].index[-1]
        ax.annotate(f"{k}  {fmt(y)}", xy=(x, y), xytext=(x + pd.Timedelta(days=8), y_txt),
                    textcoords="data", va="center", fontsize=8.5, color=INK)


def stats_row(r: pd.Series) -> dict:
    return summary(r, RISK_FREE)


def wf_row(res):
    """Walk-forward summary row (net of costs) for one walk_forward result."""
    row = summary(res["net"], RISK_FREE)
    row["avg_fit_sharpe"] = float(res["fit_sharpe"].mean())
    row["annual_turnover"] = annual_turnover(res["turnover"], len(res["net"]))
    return row


def run_extras(rets, bench_rets, train, test, assets, static_w, wf):
    """Exact (SLSQP) solver next to the Monte Carlo pick, weight concentration, and a risk-free sensitivity run.

    Nothing here changes the headline tables above; it only adds sections after them.
    """
    out, md = {}, []
    wf_index = wf["Max-Sharpe"]["net"].index

    # (a) exact solver vs Monte Carlo, fitted on the in-sample period, then held through the test year ----
    exact = solve_exact(train, RISK_FREE)
    mu, cov = train.mean().values * TRADING_DAYS, train.cov().values * TRADING_DAYS
    score = lambda w: float((w.values @ mu - RISK_FREE) / np.sqrt(w.values @ cov @ w.values))
    vol = lambda w: float(np.sqrt(w.values @ cov @ w.values))
    mc = {"max_sharpe": static_w["Max-Sharpe"], "min_volatility": static_w["Min-Volatility"]}
    out["exact_vs_monte_carlo_static"] = {}
    md += ["**Exact solver (SLSQP) vs the Monte Carlo pick**, both fitted on the in-sample period and then held "
           "through the out-of-sample year", "",
           "| Portfolio | Method | In-sample Sharpe (fixed weights, no costs) | In-sample volatility | Effective no. of stocks | Out-of-sample Sharpe, static (after costs) | Weights (0.5% or more) |",
           "|---|---|---|---|---|---|---|"]
    for key, label in (("max_sharpe", "Max-Sharpe"), ("min_volatility", "Min-Volatility")):
        for method, w in (("Monte Carlo (25,000 draws)", mc[key]), ("SLSQP (exact)", exact[key])):
            oos = summary(fixed_weight_backtest(test, w, COST)["net"], RISK_FREE)["sharpe"]
            out["exact_vs_monte_carlo_static"][f"{label} / {method}"] = {
                "in_sample_sharpe": score(w), "in_sample_volatility": vol(w), "effective_n": effective_n(w.values),
                "out_of_sample_sharpe_static": float(oos), "weights": w.round(4).to_dict()}
            ws = ", ".join(f"{a} {pct(v)}" for a, v in w.sort_values(ascending=False).items() if v >= 0.005)
            md.append(f"| {label} | {method} | {score(w):.2f} | {pct(vol(w))} | {effective_n(w.values):.1f} | {oos:.2f} | {ws} |")

    # (b) walk-forward with the exact solver -------------------------------------------------------------
    ecache = {}
    def exact_pick(window, key):
        k = window.index[-1]
        if k not in ecache:
            ecache[k] = solve_exact(window, RISK_FREE)
        return ecache[k][key]
    wf_exact_max = walk_forward(rets, lambda w: exact_pick(w, "max_sharpe"), LOOKBACK, COST, RISK_FREE)
    wf_exact_min = walk_forward(rets, lambda w: exact_pick(w, "min_volatility"), LOOKBACK, COST, RISK_FREE)
    rows = {"Max-Sharpe, Monte Carlo": wf["Max-Sharpe"], "Max-Sharpe, SLSQP exact": wf_exact_max,
            "Min-Volatility, Monte Carlo": wf["Min-Volatility"], "Min-Volatility, SLSQP exact": wf_exact_min,
            "Equal-Weight": wf["Equal-Weight"]}
    out["walk_forward_exact_vs_monte_carlo"], conc = {}, {}
    md += ["", f"**Walk-forward, exact solver vs Monte Carlo** ({fmt_date(wf_index[0])} to {fmt_date(wf_index[-1])}, "
               f"after {COST:.1%} costs)", "",
           "| Portfolio | CAGR | Volatility | Sharpe (net) | Avg in-sample Sharpe at fit | Max drawdown | Traded per year |",
           "|---|---|---|---|---|---|---|"]
    for k, res in rows.items():
        r = wf_row(res)
        out["walk_forward_exact_vs_monte_carlo"][k] = r
        conc[k] = concentration(res["targets"])
        md.append(f"| {k} | {pct(r['annual_return'])} | {pct(r['annual_volatility'])} | {r['sharpe']:.2f} "
                  f"| {r['avg_fit_sharpe']:.2f} | {pct(r['max_drawdown'])} | {pct(r['annual_turnover'], 0)} |")

    # (c) concentration of the target weights --------------------------------------------------------------
    out["walk_forward_concentration"] = conc
    md += ["", "**How concentrated the walk-forward target weights are** (effective number of stocks = 1 / sum of squared "
               f"weights, so {len(assets)} means equal weight and 1 means a single stock)", "",
           "| Portfolio | Mean effective no. of stocks | Median largest weight | Months with one stock above 50% |",
           "|---|---|---|---|"]
    for k, c in conc.items():
        md.append(f"| {k} | {c['mean_effective_n']:.1f} | {pct(c['median_max_weight'], 0)} "
                  f"| {pct(c['share_of_months_above_50pct'], 0)} ({round(c['share_of_months_above_50pct'] * c['n_rebalances'])} of {c['n_rebalances']}) |")

    # (d) risk-free sensitivity ------------------------------------------------------------------------------
    sens = {}
    md += ["", f"**Risk-free sensitivity.** The whole study re-run with the rate set to {pct(RISK_FREE_ALT)} instead of "
               f"{pct(RISK_FREE)}. The Monte Carlo picks are re-selected at each rate", "",
           "| Risk-free rate | Max-Sharpe: expected Sharpe (avg at fit) | Max-Sharpe: delivered Sharpe (walk-forward, net) "
           "| Equal-Weight Sharpe | Nifty 50 Sharpe | Max-Sharpe static: in-sample | Max-Sharpe static: out-of-sample |",
           "|---|---|---|---|---|---|---|"]
    for rf in (RISK_FREE, RISK_FREE_ALT):
        cache = {}
        def pick(window, rf=rf, cache=cache):
            k = window.index[-1]
            if k not in cache:
                cache[k] = best_portfolios(simulate(window, N_PORTFOLIOS, rf, SEED), assets)
            return cache[k]["max_sharpe"]
        res = walk_forward(rets, pick, LOOKBACK, COST, rf)
        w_static = best_portfolios(simulate(train, N_PORTFOLIOS, rf, SEED), assets)["max_sharpe"]
        s_in = summary(fixed_weight_backtest(train, w_static, COST)["net"], rf)["sharpe"]
        s_out = summary(fixed_weight_backtest(test, w_static, COST)["net"], rf)["sharpe"]
        delivered = summary(res["net"], rf)["sharpe"]
        ew = summary(wf["Equal-Weight"]["net"], rf)["sharpe"]
        nf = summary(bench_rets.loc[wf_index], rf)["sharpe"]
        expected = float(res["fit_sharpe"].mean())
        sens[f"{rf:.3f}"] = {"expected_sharpe": expected, "delivered_sharpe": float(delivered), "equal_weight_sharpe": float(ew),
                             "nifty_sharpe": float(nf), "static_in_sample": float(s_in), "static_out_of_sample": float(s_out)}
        md.append(f"| {pct(rf)} | {expected:.2f} | {delivered:.2f} | {ew:.2f} | {nf:.2f} | {s_in:.2f} | {s_out:.2f} |")
    out["risk_free_sensitivity"] = sens
    return out, md


def weights_chart(targets, assets):
    """Stacked areas of the walk-forward max-Sharpe target weights: shows how concentrated the optimiser gets."""
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=100)
    cmap = plt.get_cmap("tab10")
    ax.stackplot(targets.index, [targets[a].values for a in assets], labels=assets,
                 colors=[cmap(i) for i in range(len(assets))], lw=0)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Target weight", color=INK_2)
    ax.set_title(f"Walk-forward max-Sharpe target weights, re-fitted monthly on the trailing {LOOKBACK} days",
                 fontsize=10.5, loc="left")
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(OUT / "walk_forward_weights.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    prices = load_prices(TICKERS, START, END, ROOT / "data" / "nse_prices.csv")
    bench = load_prices([BENCHMARK], START, END, ROOT / "data" / "nifty50.csv").iloc[:, 0]
    rets = daily_returns(prices)
    bench_rets = daily_returns(bench.to_frame()).iloc[:, 0].reindex(rets.index).fillna(0.0)
    train, test = split(rets, TEST_START)
    assets = list(rets.columns)
    equal = pd.Series(1 / len(assets), index=assets)

    # ---- 1. Static split: fit once in-sample, hold out of sample -------------------------------------
    table = simulate(train, N_PORTFOLIOS, RISK_FREE, SEED)
    picks = best_portfolios(table, assets)
    static_w = {"Max-Sharpe": picks["max_sharpe"], "Min-Volatility": picks["min_volatility"], "Equal-Weight": equal}
    static = {"in_sample": {}, "out_of_sample": {}}
    static_series = {"in_sample": {}, "out_of_sample": {}}
    for period, data in (("in_sample", train), ("out_of_sample", test)):
        for k, w in static_w.items():
            static_series[period][k] = fixed_weight_backtest(data, w, COST)["net"]
        static_series[period]["Nifty 50"] = bench_rets.loc[data.index]
        static[period] = {k: stats_row(s) for k, s in static_series[period].items()}

    # ---- 2. Walk-forward: re-fit monthly on the trailing year, trade with costs ----------------------
    cache = {}

    def mc_picks(window):
        key = window.index[-1]
        if key not in cache:
            cache[key] = best_portfolios(simulate(window, N_PORTFOLIOS, RISK_FREE, SEED), assets)
        return cache[key]

    weight_fns = {"Max-Sharpe": lambda w: mc_picks(w)["max_sharpe"],
                  "Min-Volatility": lambda w: mc_picks(w)["min_volatility"],
                  "Equal-Weight": lambda w: equal}
    wf = {k: walk_forward(rets, fn, LOOKBACK, COST, RISK_FREE) for k, fn in weight_fns.items()}
    wf_index = wf["Max-Sharpe"]["net"].index
    n_days = len(wf_index)
    wf_net = {k: v["net"] for k, v in wf.items()}
    wf_net["Nifty 50"] = bench_rets.loc[wf_index]

    wf_stats = {}
    for k, s in wf_net.items():
        row = stats_row(s)
        if k in wf:
            row["gross_return"] = annual_return(wf[k]["gross"])
            row["annual_turnover"] = annual_turnover(wf[k]["turnover"], n_days)
            row["avg_fit_sharpe"] = float(wf[k]["fit_sharpe"].mean())
        else:
            row["gross_return"], row["annual_turnover"], row["avg_fit_sharpe"] = row["annual_return"], 0.0, float("nan")
        row["cost_drag"] = row["gross_return"] - row["annual_return"]
        wf_stats[k] = row
    wf_holdout = {k: stats_row(s.loc[TEST_START:]) for k, s in wf_net.items()}

    # ---- Save JSON ---------------------------------------------------------------------------------
    report = {
        "universe": assets, "risk_free": RISK_FREE, "n_portfolios": N_PORTFOLIOS, "seed": SEED,
        "cost_per_unit_traded": COST, "lookback_days": LOOKBACK, "rebalance": "first trading day of each month",
        "in_sample": [str(train.index[0].date()), str(train.index[-1].date())],
        "out_of_sample": [str(test.index[0].date()), str(test.index[-1].date())],
        "walk_forward": [str(wf_index[0].date()), str(wf_index[-1].date())],
        "n_walk_forward_rebalances": len(wf["Max-Sharpe"]["targets"]),
        "static_weights": {k: v.round(4).to_dict() for k, v in static_w.items()},
        "latest_walk_forward_weights": {k: v["targets"].iloc[-1].round(4).to_dict() for k, v in wf.items()},
        "static": static, "walk_forward_full": wf_stats, "walk_forward_holdout_year": wf_holdout,
    }
    (OUT / "results.json").write_text(json.dumps(report, indent=2, default=float))

    # ---- Markdown tables (pasted into the README) --------------------------------------------------
    names = ["Max-Sharpe", "Min-Volatility", "Equal-Weight", "Nifty 50"]
    md = [f"**In-sample vs out-of-sample** (in-sample {fmt_date(train.index[0])} to {fmt_date(train.index[-1])}; "
          f"out-of-sample {fmt_date(test.index[0])} to {fmt_date(test.index[-1])})", "",
          "| Portfolio | Sharpe: in-sample | Sharpe: out-of-sample, static | Sharpe: out-of-sample, walk-forward "
          "| CAGR: in-sample | CAGR: OOS static | CAGR: OOS walk-forward | Max DD: in-sample | Max DD: OOS static "
          "| Max DD: OOS walk-forward |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in names:
        a, b, c = static["in_sample"][k], static["out_of_sample"][k], wf_holdout[k]
        md.append(f"| {k} | {a['sharpe']:.2f} | {b['sharpe']:.2f} | {c['sharpe']:.2f} | {pct(a['annual_return'])} "
                  f"| {pct(b['annual_return'])} | {pct(c['annual_return'])} | {pct(a['max_drawdown'])} "
                  f"| {pct(b['max_drawdown'])} | {pct(c['max_drawdown'])} |")
    md += ["", f"**Walk-forward, full period** ({fmt_date(wf_index[0])} to {fmt_date(wf_index[-1])}, "
               f"{report['n_walk_forward_rebalances']} monthly rebalances, all out of sample)", "",
           "| Portfolio | CAGR before costs | CAGR after 0.1% costs | Cost drag | Volatility | Sharpe (net) "
           "| Avg in-sample Sharpe at fit | Max drawdown | 1-day VaR 95% | 1-day ES 95% | Traded per year |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in names:
        s = wf_stats[k]
        fit = "n/a" if np.isnan(s["avg_fit_sharpe"]) else f"{s['avg_fit_sharpe']:.2f}"
        md.append(f"| {k} | {pct(s['gross_return'])} | {pct(s['annual_return'])} | {pct(s['cost_drag'], 2)} "
                  f"| {pct(s['annual_volatility'])} | {s['sharpe']:.2f} | {fit} | {pct(s['max_drawdown'])} "
                  f"| {pct(s['var_95_1d'])} | {pct(s['es_95_1d'])} | {pct(s['annual_turnover'], 0)} |")
    md += ["", "**Static weights fitted on the in-sample period** (holdings of 0.5% or more)", "",
           "| Portfolio | Weights |", "|---|---|"]
    for k in ("Max-Sharpe", "Min-Volatility"):
        w = static_w[k].sort_values(ascending=False)
        md.append(f"| {k} | " + ", ".join(f"{a} {pct(v)}" for a, v in w.items() if v >= 0.005) + " |")
    (OUT / "tables.md").write_text("\n".join(md) + "\n")

    # ---- Chart 1: efficient frontier, with where the portfolios landed out of sample ---------------
    mu_tr, mu_te = train.mean() * TRADING_DAYS, test.mean() * TRADING_DAYS
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=100)
    order = table["sharpe"].argsort().values
    sc = ax.scatter(table["volatility"].values[order], table["return"].values[order],
                    c=table["sharpe"].values[order], s=3, cmap="Greys", vmin=table["sharpe"].min() - 0.4, lw=0)
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("In-sample Sharpe ratio of each random portfolio", color=INK_2, fontsize=9)
    cbar.outline.set_visible(False)
    ms = table.loc[table["sharpe"].idxmax()]
    x_cml = np.linspace(0, table["volatility"].max() * 1.05, 50)
    ax.plot(x_cml, RISK_FREE + ms["sharpe"] * x_cml, color=INK_2, lw=1, ls=":", zorder=2)
    ax.annotate("Capital market line", xy=(x_cml[12], RISK_FREE + ms["sharpe"] * x_cml[12]), fontsize=8,
                color=INK_2, xytext=(6, -10), textcoords="offset points")
    for k, w in static_w.items():
        cov_tr, cov_te = train.cov() * TRADING_DAYS, test.cov() * TRADING_DAYS
        p_in = (np.sqrt(w @ cov_tr @ w), w @ mu_tr)
        p_out = (np.sqrt(w @ cov_te @ w), w @ mu_te)
        ax.annotate("", xy=p_out, xytext=p_in, arrowprops=dict(arrowstyle="-|>", color=COLORS[k], lw=1.4,
                                                               shrinkA=6, shrinkB=6, alpha=0.8), zorder=4)
        ax.scatter(*p_in, s=110, color=COLORS[k], edgecolor="white", lw=2, zorder=5, label=f"{k}: in-sample")
        ax.scatter(*p_out, s=110, facecolor="white", edgecolor=COLORS[k], lw=2, zorder=5,
                   label=f"{k}: out-of-sample")
    vol_assets = np.sqrt(np.diag(train.cov() * TRADING_DAYS))
    ax.scatter(vol_assets, mu_tr, s=18, color=INK, zorder=3)
    for a, x, y in zip(assets, vol_assets, mu_tr):
        nudge = {"HDFCBANK": (-4, -11, "right")}.get(a, (4, 3, "left"))
        ax.annotate(a, (x, y), xytext=nudge[:2], textcoords="offset points", fontsize=7.5, color=INK_2, ha=nudge[2])
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, max(vol_assets.max(), table["volatility"].max()) * 1.08)
    ax.set_xlabel("Annual volatility", color=INK_2)
    ax.set_ylabel("Annual expected return (arithmetic)", color=INK_2)
    ax.set_title(f"Efficient frontier: {N_PORTFOLIOS:,} random portfolios fitted {fmt_date(train.index[0])} to "
                 f"{fmt_date(train.index[-1])}\nArrows: where the same weights landed out of sample "
                 f"({fmt_date(test.index[0])} to {fmt_date(test.index[-1])})", fontsize=10.5, loc="left")
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "efficient_frontier.png", dpi=170)
    plt.close(fig)

    # ---- Chart 2: walk-forward growth of Rs 1 and drawdown -----------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), dpi=100, sharex=True, height_ratios=[1.3, 1])
    growth = {k: (1 + s).cumprod() for k, s in wf_net.items()}
    dd = {k: drawdown_series(s) for k, s in wf_net.items()}
    for k in names:
        kw = dict(color=COLORS[k], lw=1.6, ls="--" if k == "Nifty 50" else "-", label=k)
        ax1.plot(growth[k].index, growth[k].values, **kw)
        ax2.plot(dd[k].index, dd[k].values, **kw)
    ax1.axhline(1, color="#9ca3af", lw=0.8)
    ax2.axhline(0, color="#9ca3af", lw=0.8)
    for ax in (ax1, ax2):
        ax.axvline(pd.Timestamp(TEST_START), color="#9ca3af", lw=0.8, ls=":")
        style(ax)
    ax1.annotate("Static hold-out year starts", xy=(pd.Timestamp(TEST_START), ax1.get_ylim()[0]), xytext=(-4, 6),
                 textcoords="offset points", ha="right", fontsize=8, color=INK_2)
    ax1.set_ylabel("Value of Rs 1 (after costs)", color=INK_2)
    ax2.set_ylabel("Drawdown from peak", color=INK_2)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax1.set_title(f"Walk-forward, monthly re-fit on trailing {LOOKBACK} days, {COST:.1%} cost per unit traded "
                  f"({fmt_date(wf_index[0])} to {fmt_date(wf_index[-1])})", fontsize=10.5, loc="left")
    ax1.set_xlim(wf_index[0], wf_index[-1] + pd.Timedelta(days=150))
    label_line_ends(ax1, {k: growth[k] for k in names}, lambda v: f"Rs {v:.2f}")
    label_line_ends(ax2, {k: dd[k] for k in names}, lambda v: pct(v))
    ax1.legend(fontsize=8, frameon=False, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "drawdown.png", dpi=170)
    plt.close(fig)

    # ---- Chart 3: rolling Sharpe -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=100)
    roll = {k: rolling_sharpe(s, RISK_FREE, ROLLING).dropna() for k, s in wf_net.items()}
    for k in names:
        ax.plot(roll[k].index, roll[k].values, color=COLORS[k], lw=1.6, ls="--" if k == "Nifty 50" else "-", label=k)
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.axvline(pd.Timestamp(TEST_START), color="#9ca3af", lw=0.8, ls=":")
    style(ax)
    ax.set_xlim(roll["Nifty 50"].index[0], roll["Nifty 50"].index[-1] + pd.Timedelta(days=110))
    label_line_ends(ax, {k: roll[k] for k in names}, lambda v: f"{v:.2f}")
    ax.set_ylabel(f"Sharpe ratio, trailing {ROLLING} days", color=INK_2)
    ax.set_title(f"Rolling {ROLLING}-day Sharpe ratio of the walk-forward portfolios (after costs, risk-free "
                 f"{RISK_FREE:.1%})", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "rolling_sharpe.png", dpi=170)
    plt.close(fig)

    # ---- Extras: exact solver, concentration, risk-free sensitivity (appended; headline tables unchanged) --
    extras, md_extra = run_extras(rets, bench_rets, train, test, assets, static_w, wf)
    report["extras"] = extras
    (OUT / "results.json").write_text(json.dumps(report, indent=2, default=float))
    with open(OUT / "tables.md", "a") as fh:
        fh.write("\n" + "\n".join(md_extra) + "\n")
    weights_chart(wf["Max-Sharpe"]["targets"], assets)

    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
