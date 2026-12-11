"""Monte Carlo search for the maximum-Sharpe and minimum-volatility long-only portfolios."""
import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS


def random_weights(n_portfolios: int, n_assets: int, seed: int) -> np.ndarray:
    """Long-only weights that sum to 1, drawn uniformly from the simplex (Dirichlet with alpha = 1)."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(n_assets), size=n_portfolios)


def simulate(returns: pd.DataFrame, n_portfolios: int = 25_000, risk_free: float = 0.065, seed: int = 42) -> pd.DataFrame:
    """Score n random portfolios by annualised return, volatility and Sharpe ratio."""
    mu = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    w = random_weights(n_portfolios, len(mu), seed)
    port_ret = w @ mu
    port_vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    table = pd.DataFrame(w, columns=returns.columns)
    table["return"] = port_ret
    table["volatility"] = port_vol
    table["sharpe"] = (port_ret - risk_free) / port_vol
    return table


def best_portfolios(table: pd.DataFrame, assets) -> dict:
    """Weights of the max-Sharpe and min-volatility portfolios found by the simulation."""
    max_sharpe = table.loc[table["sharpe"].idxmax(), assets]
    min_vol = table.loc[table["volatility"].idxmin(), assets]
    return {"max_sharpe": max_sharpe, "min_volatility": min_vol}
