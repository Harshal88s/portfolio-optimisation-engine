"""Backtesting: monthly rebalancing with transaction costs, a static train/test split, and a walk-forward loop.

Conventions used throughout this module:

* A rebalance trades at the close of the day before a rebalance date, so new weights earn the returns
  of the rebalance date onwards. Weights are fitted only on returns strictly before the rebalance date:
  there is no look-ahead in the walk-forward test.
* Between rebalances the holdings drift with prices (no daily rebalancing).
* Trading cost is ``cost`` times the value traded, as a fraction of portfolio value:
  ``cost * sum(|w_target - w_drifted|)``. Buying in from cash at the first rebalance counts as trading.
"""
from typing import Callable

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS, sharpe_ratio


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily return of a portfolio rebalanced every day to constant weights, without costs."""
    return returns[weights.index] @ weights


def split(returns: pd.DataFrame, test_start: str):
    """In-sample (before test_start) and out-of-sample (from test_start) daily returns."""
    return returns.loc[: pd.Timestamp(test_start) - pd.Timedelta(days=1)], returns.loc[test_start:]


def rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of every calendar month in ``index`` (so the first date of ``index`` is included)."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).first().values)


def run_backtest(returns: pd.DataFrame, targets: pd.DataFrame, cost: float = 0.001) -> dict:
    """Simulate a portfolio that trades to ``targets`` (rows = rebalance dates) and drifts in between.

    Returns a dict with daily ``net`` and ``gross`` return series (starting on the first rebalance date),
    ``turnover`` (value traded at each rebalance, as a fraction of the portfolio) and ``costs``
    (fraction of the portfolio paid in costs at each rebalance).
    """
    targets = targets.reindex(columns=returns.columns).fillna(0.0)
    rets = returns.loc[targets.index[0]:]
    r = rets.to_numpy()
    tgt = targets.to_numpy()
    row_of = {d: i for i, d in enumerate(targets.index)}

    w = np.zeros(r.shape[1])  # start in cash
    gross, net = np.empty(len(r)), np.empty(len(r))
    turnover, costs = {}, {}
    for t, date in enumerate(rets.index):
        cost_frac = 0.0
        if date in row_of:
            new_w = tgt[row_of[date]]
            traded = np.abs(new_w - w).sum()
            cost_frac = cost * traded
            turnover[date], costs[date] = traded, cost_frac
            w = new_w
        g = w @ r[t]
        gross[t] = g
        net[t] = (1 - cost_frac) * (1 + g) - 1
        w = w * (1 + r[t]) / (1 + g)  # holdings drift to end-of-day weights
    return {
        "net": pd.Series(net, index=rets.index),
        "gross": pd.Series(gross, index=rets.index),
        "turnover": pd.Series(turnover, dtype=float),
        "costs": pd.Series(costs, dtype=float),
    }


def fixed_weight_backtest(returns: pd.DataFrame, weights: pd.Series, cost: float = 0.001) -> dict:
    """Hold fixed target weights, trading back to them on the first trading day of each month."""
    dates = rebalance_dates(returns.index)
    targets = pd.DataFrame([weights.values] * len(dates), index=dates, columns=weights.index)
    return run_backtest(returns, targets, cost)


def walk_forward(returns: pd.DataFrame, weight_fn: Callable[[pd.DataFrame], pd.Series], lookback: int = 252,
                 cost: float = 0.001, risk_free: float = 0.065, start=None) -> dict:
    """Re-fit weights every month on the trailing ``lookback`` days, then trade to them with costs.

    ``weight_fn`` receives only the training window (the ``lookback`` days before the rebalance date).
    Besides the ``run_backtest`` output the result holds ``targets`` (weights chosen at each rebalance) and
    ``fit_sharpe`` (the Sharpe of each chosen portfolio on its own training window, i.e. what the
    optimiser expected at the time).
    """
    pos = returns.index.get_indexer(rebalance_dates(returns.index))
    if start is not None:
        pos = pos[returns.index[pos] >= pd.Timestamp(start)]
    pos = pos[pos >= lookback]
    rows, fit_sharpe = [], []
    for i in pos:
        window = returns.iloc[i - lookback:i]
        w = weight_fn(window).reindex(returns.columns).fillna(0.0)
        rows.append(w.to_numpy())
        fit_sharpe.append(sharpe_ratio(portfolio_returns(window, w), risk_free))
    dates = returns.index[pos]
    targets = pd.DataFrame(rows, index=dates, columns=returns.columns)
    result = run_backtest(returns, targets, cost)
    result["targets"] = targets
    result["fit_sharpe"] = pd.Series(fit_sharpe, index=dates)
    return result


def annual_turnover(turnover: pd.Series, n_days: int) -> float:
    """Value traded per year, as a fraction of portfolio value."""
    return turnover.sum() * TRADING_DAYS / n_days
