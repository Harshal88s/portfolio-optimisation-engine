"""Monte Carlo search for the maximum-Sharpe and minimum-volatility long-only portfolios."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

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


def _slsqp(objective, n_assets: int, start: np.ndarray) -> np.ndarray:
    """One SLSQP run: long-only (0 <= w <= 1), fully invested (sum w = 1)."""
    res = minimize(objective, start, method="SLSQP", bounds=[(0.0, 1.0)] * n_assets,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0}, options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def solve_moments(mu: np.ndarray, cov: np.ndarray, risk_free: float = 0.065) -> dict:
    """Exact long-only max-Sharpe and min-volatility weights for given annualised mean returns and covariance.

    Max-Sharpe is not a convex problem in w as written, so it is solved from several starting points (equal
    weight, and a tilt towards each asset) and the best result is kept.
    """
    n = len(mu)
    neg_sharpe = lambda w: -(w @ mu - risk_free) / np.sqrt(w @ cov @ w)
    variance = lambda w: w @ cov @ w
    starts = [np.full(n, 1.0 / n)] + [0.5 * np.eye(n)[i] + 0.5 / n for i in range(n)]
    best_sharpe = min((_slsqp(neg_sharpe, n, x0) for x0 in starts), key=neg_sharpe)
    min_vol = _slsqp(variance, n, np.full(n, 1.0 / n))
    return {"max_sharpe": best_sharpe, "min_volatility": min_vol}


def solve_exact(returns: pd.DataFrame, risk_free: float = 0.065) -> dict:
    """Same two portfolios as ``best_portfolios``, but solved exactly (SLSQP) instead of by random search."""
    mu = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    out = solve_moments(mu, cov, risk_free)
    return {k: pd.Series(v, index=returns.columns) for k, v in out.items()}
