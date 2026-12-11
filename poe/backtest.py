"""Fit weights on a training window, then hold them (rebalanced daily) through a later test window."""
import pandas as pd


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily return of a portfolio held at constant weights."""
    return returns[weights.index] @ weights


def split(returns: pd.DataFrame, test_start: str):
    """In-sample (before test_start) and out-of-sample (from test_start) daily returns."""
    return returns.loc[: pd.Timestamp(test_start) - pd.Timedelta(days=1)], returns.loc[test_start:]
