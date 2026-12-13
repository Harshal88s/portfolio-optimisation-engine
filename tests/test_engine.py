import numpy as np
import pandas as pd
import pytest

from poe.backtest import (fixed_weight_backtest, portfolio_returns, rebalance_dates, run_backtest, split,
                          walk_forward)
from poe.metrics import annual_return, drawdown_series, max_drawdown, rolling_sharpe, sharpe_ratio, var_es
from poe.optimiser import best_portfolios, random_weights, simulate


def test_weights_long_only_and_sum_to_one():
    w = random_weights(1000, 5, seed=1)
    assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all()


def test_annual_return_of_constant_growth():
    r = pd.Series([0.001] * 252)
    assert annual_return(r) == pytest.approx(1.001 ** 252 - 1)


def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20])  # 1 -> 1.1 -> 0.55 -> 0.66
    assert max_drawdown(r) == pytest.approx(-0.5)


def test_sharpe_zero_when_return_equals_risk_free():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 5000))
    r = r - r.mean() + 0.05 / 252
    assert sharpe_ratio(r, 0.05) == pytest.approx(0, abs=1e-9)


def test_var_es_ordering():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 10_000))
    var, es = var_es(r)
    assert var == pytest.approx(0.01645, rel=0.05) and es > var


def test_simulation_picks_true_max_sharpe():
    rng = np.random.default_rng(3)
    rets = pd.DataFrame(rng.normal([0.001, 0.0002], [0.01, 0.01], size=(1000, 2)), columns=["A", "B"])
    table = simulate(rets, 5000, risk_free=0.0, seed=4)
    picks = best_portfolios(table, ["A", "B"])
    assert table["sharpe"].max() == pytest.approx(table.loc[table["sharpe"].idxmax(), "sharpe"])
    assert picks["max_sharpe"]["A"] > picks["max_sharpe"]["B"]  # A has the higher mean at equal risk


def test_split_and_portfolio_returns():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    rets = pd.DataFrame({"A": [0.01] * 10, "B": [0.03] * 10}, index=idx)
    train, test = split(rets, "2024-01-06")
    assert len(train) == 5 and len(test) == 5 and train.index[-1] < test.index[0]
    assert portfolio_returns(test, pd.Series({"A": 0.5, "B": 0.5})).eq(0.02).all()


def _two_assets(n=120):
    idx = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(5)
    return pd.DataFrame(rng.normal(0.0005, 0.01, size=(n, 2)), index=idx, columns=["A", "B"])


def test_rebalance_dates_are_first_trading_day_of_each_month():
    rets = _two_assets()
    d = rebalance_dates(rets.index)
    assert list(d.month) == sorted(set(rets.index.month)) and d[0] == rets.index[0]
    assert all(rets.index[rets.index.get_loc(x) - 1].month != x.month for x in d[1:])


def test_buy_and_hold_without_costs_matches_value_of_holdings():
    rets = _two_assets()
    targets = pd.DataFrame([[0.3, 0.7]], index=rets.index[:1], columns=["A", "B"])
    out = run_backtest(rets, targets, cost=0.0)
    holdings = 0.3 * (1 + rets["A"]).cumprod() + 0.7 * (1 + rets["B"]).cumprod()
    assert (1 + out["net"]).prod() == pytest.approx(holdings.iloc[-1])


def test_cost_is_charged_on_value_traded():
    rets = _two_assets()
    targets = pd.DataFrame([[1.0, 0.0]], index=rets.index[:1], columns=["A", "B"])
    out = run_backtest(rets, targets, cost=0.001)
    assert out["turnover"].iloc[0] == pytest.approx(1.0)  # buying in from cash
    assert 1 + out["net"].iloc[0] == pytest.approx(0.999 * (1 + rets["A"].iloc[0]))
    assert np.allclose(out["net"].iloc[1:], out["gross"].iloc[1:], rtol=0, atol=1e-15)  # no trades, no costs


def test_switching_assets_trades_twice_the_weight():
    rets = _two_assets()
    targets = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=rets.index[[0, 10]], columns=["A", "B"])
    out = run_backtest(rets, targets, cost=0.001)
    assert out["turnover"].iloc[1] == pytest.approx(2.0)
    assert out["costs"].iloc[1] == pytest.approx(0.002)


def test_monthly_fixed_weight_rebalance_count():
    rets = _two_assets()
    out = fixed_weight_backtest(rets, pd.Series({"A": 0.5, "B": 0.5}), cost=0.001)
    assert len(out["turnover"]) == len(rebalance_dates(rets.index)) and len(out["net"]) == len(rets)


def test_walk_forward_has_no_look_ahead():
    rets = _two_assets()
    seen = []

    def fn(window):
        seen.append(window.index[-1])
        return pd.Series({"A": 0.5, "B": 0.5})

    out = walk_forward(rets, fn, lookback=20, cost=0.001, risk_free=0.0)
    assert len(seen) == len(out["targets"]) > 0
    for last_train_day, rebalance_day in zip(seen, out["targets"].index):
        assert last_train_day < rebalance_day
        assert rets.index.get_loc(rebalance_day) - rets.index.get_loc(last_train_day) == 1


def test_drawdown_and_rolling_sharpe():
    r = pd.Series([0.10, -0.50, 0.20])
    assert drawdown_series(r).min() == pytest.approx(max_drawdown(r))
    x = pd.Series(np.random.default_rng(6).normal(0.001, 0.01, 300))
    assert rolling_sharpe(x, 0.0, 300).iloc[-1] == pytest.approx(sharpe_ratio(x, 0.0))
