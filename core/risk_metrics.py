from __future__ import annotations

import numpy as np
import pandas as pd


def compute_log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compute daily logarithmic returns from price series."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize mean daily log return and convert to simple return."""
    if returns.empty:
        return 0.0
    mean_log = float(returns.mean())
    return float(np.exp(mean_log * periods_per_year) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize sample standard deviation of daily returns."""
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Compute annualized Sharpe ratio using daily log returns."""
    vol = annualized_volatility(returns, periods_per_year=periods_per_year)
    if vol == 0.0 or returns.empty:
        return 0.0
    ann_rf_log = np.log(1.0 + risk_free_rate)
    daily_rf_log = ann_rf_log / periods_per_year
    excess_mean = float((returns - daily_rf_log).mean()) * periods_per_year
    return float(excess_mean / vol)


def max_drawdown(returns: pd.Series) -> tuple[float, pd.Series]:
    """Return (max_drawdown_decimal, drawdown_series) from log returns."""
    if returns.empty:
        return 0.0, pd.Series(dtype=float)
    equity = np.exp(returns.cumsum())
    running_peak = equity.cummax()
    drawdown = (equity - running_peak) / running_peak
    return float(drawdown.min()), drawdown


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Compute historical daily VaR as a positive loss fraction (e.g., 0.02 = 2% loss)."""
    if returns.empty:
        return 0.0
    alpha = 1.0 - confidence
    quantile_val = float(np.percentile(returns.dropna(), alpha * 100.0))
    return float(max(0.0, -quantile_val))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Compute normal/parametric daily VaR as a positive loss fraction."""
    if len(returns) < 2:
        return 0.0
    mu = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    # Standard normal z-score approximation via inverse CDF without extra scipy dependency
    from math import erf, sqrt

    # Use Acklam-style / bisection or simple lookup for common levels with fallback
    z_map = {0.90: 1.28155, 0.95: 1.64485, 0.99: 2.32635}
    z = z_map.get(round(confidence, 2))
    if z is None:
        # Bisection on normal CDF: 0.5 * (1 + erf(x / sqrt(2))) = confidence
        lo, hi = -6.0, 6.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + erf(mid / sqrt(2.0)))
            if cdf < confidence:
                lo = mid
            else:
                hi = mid
        z = 0.5 * (lo + hi)
    var_return = mu - z * sigma
    return float(max(0.0, -var_return))
