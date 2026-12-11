import numpy as np
import pandas as pd
import pytest

from poe.backtest import portfolio_returns, split
from poe.metrics import annual_return, max_drawdown, sharpe_ratio, var_es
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
