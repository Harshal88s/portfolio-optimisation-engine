"""Return and risk statistics. Daily data, 252 trading days a year."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def annual_return(r: pd.Series) -> float:
    """Compound annual growth rate of a daily return series."""
    growth = (1 + r).prod()
    return growth ** (TRADING_DAYS / len(r)) - 1


def annual_volatility(r: pd.Series) -> float:
    return r.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(r: pd.Series, risk_free: float) -> float:
    """Annualised Sharpe ratio: (mean daily excess return / daily std) x sqrt(252)."""
    excess = r - risk_free / TRADING_DAYS
    return excess.mean() / r.std() * np.sqrt(TRADING_DAYS)


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough fall of the growth of 1 rupee, as a negative fraction."""
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def var_es(r: pd.Series, level: float = 0.95):
    """Historical 1-day Value at Risk and Expected Shortfall, reported as positive losses."""
    cutoff = r.quantile(1 - level)
    return -cutoff, -r[r <= cutoff].mean()


def summary(r: pd.Series, risk_free: float) -> dict:
    var95, es95 = var_es(r)
    return {
        "annual_return": annual_return(r),
        "annual_volatility": annual_volatility(r),
        "sharpe": sharpe_ratio(r, risk_free),
        "max_drawdown": max_drawdown(r),
        "var_95_1d": var95,
        "es_95_1d": es95,
    }


def drawdown_series(r: pd.Series) -> pd.Series:
    """Daily distance below the running peak of the growth of 1 rupee (0 at a new high, negative otherwise)."""
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def rolling_sharpe(r: pd.Series, risk_free: float, window: int = TRADING_DAYS) -> pd.Series:
    """Annualised Sharpe ratio over a trailing window of ``window`` trading days."""
    excess = r - risk_free / TRADING_DAYS
    return excess.rolling(window).mean() / r.rolling(window).std() * np.sqrt(TRADING_DAYS)


def effective_n(weights) -> float:
    """Effective number of holdings, 1 / sum(w^2): 10 for ten equal weights, 1 for a single stock."""
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w ** 2))


def concentration(targets: pd.DataFrame) -> dict:
    """Concentration of a series of target weights (rows = rebalance dates, columns = stocks)."""
    eff = 1.0 / (targets ** 2).sum(axis=1)
    top = targets.max(axis=1)
    return {"mean_effective_n": float(eff.mean()), "median_max_weight": float(top.median()),
            "share_of_months_above_50pct": float((top > 0.5).mean()), "n_rebalances": int(len(targets))}
