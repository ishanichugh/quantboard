"""Portfolio analytics: returns, risk, and drawdown calculations.

All functions operate on pandas Series/DataFrames of daily close prices
indexed by date. Annualization assumes 252 trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.Series) -> pd.Series:
    """Simple daily returns from a price series."""
    return prices.pct_change().dropna()


def cumulative_return(prices: pd.Series) -> float:
    """Total return over the full period, e.g. 0.25 == +25%."""
    if len(prices) < 2:
        return 0.0
    return float(prices.iloc[-1] / prices.iloc[0] - 1.0)


def annualized_return(prices: pd.Series) -> float:
    """Geometric annualized return (CAGR) based on trading days elapsed."""
    n = len(prices)
    if n < 2:
        return 0.0
    total = prices.iloc[-1] / prices.iloc[0]
    years = (n - 1) / TRADING_DAYS
    return float(total ** (1.0 / years) - 1.0)


def annualized_volatility(prices: pd.Series) -> float:
    """Annualized standard deviation of daily returns."""
    r = daily_returns(prices)
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(prices: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualized Sharpe ratio. `risk_free_rate` is an annual rate."""
    r = daily_returns(prices)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free_rate / TRADING_DAYS
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(prices: pd.Series) -> float:
    """Maximum peak-to-trough decline, returned as a negative number."""
    if len(prices) < 2:
        return 0.0
    running_max = prices.cummax()
    drawdowns = prices / running_max - 1.0
    return float(drawdowns.min())


def drawdown_series(prices: pd.Series) -> pd.Series:
    """Full drawdown curve for charting."""
    running_max = prices.cummax()
    return prices / running_max - 1.0


def correlation_matrix(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise correlation of daily returns across instruments."""
    return prices_df.pct_change().dropna(how="all").corr()


def portfolio_value_series(
    prices_df: pd.DataFrame, weights: dict[str, float], initial_value: float = 100.0
) -> pd.Series:
    """Buy-and-hold portfolio value, normalized to `initial_value` at start.

    Weights are applied on the first date and positions are held (no
    rebalancing), matching a simple fund NAV backtest.
    """
    cols = [c for c in weights if c in prices_df.columns]
    if not cols:
        raise ValueError("No overlapping symbols between weights and price data")
    df = prices_df[cols].dropna()
    if df.empty:
        raise ValueError("Price data is empty after dropping missing rows")
    w = pd.Series({c: weights[c] for c in cols}, dtype=float)
    w = w / w.sum()  # normalize defensively
    normalized = df / df.iloc[0]  # growth of $1 per instrument
    return (normalized * w).sum(axis=1) * initial_value


def kpi_summary(prices: pd.Series, risk_free_rate: float = 0.0) -> dict[str, float]:
    """All headline KPIs for a price/NAV series in one call."""
    return {
        "cumulative_return": cumulative_return(prices),
        "annualized_return": annualized_return(prices),
        "annualized_volatility": annualized_volatility(prices),
        "sharpe_ratio": sharpe_ratio(prices, risk_free_rate),
        "max_drawdown": max_drawdown(prices),
    }
