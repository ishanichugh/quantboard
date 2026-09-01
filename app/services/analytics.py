"""Analytics service layer.

One domain layer, two interfaces: the GraphQL API and the MCP server
both call these functions, so business logic lives in exactly one place.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import DailyBar, Instrument, Portfolio, QuoteCache
from app.metrics import calcs


def load_close_prices(session: Session, symbols: list[str]) -> pd.DataFrame:
    """Wide DataFrame of daily closes: index=date, columns=symbols."""
    rows = session.execute(
        select(Instrument.symbol, DailyBar.date, DailyBar.close)
        .join(DailyBar, DailyBar.instrument_id == Instrument.id)
        .where(Instrument.symbol.in_(symbols))
        .order_by(DailyBar.date)
    ).all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["symbol", "date", "close"])
    return df.pivot(index="date", columns="symbol", values="close")


def get_portfolio(session: Session, slug: str) -> Portfolio | None:
    return session.scalar(
        select(Portfolio)
        .options(selectinload(Portfolio.positions))
        .where(Portfolio.slug == slug)
    )


def list_portfolios(session: Session) -> list[Portfolio]:
    return list(
        session.scalars(
            select(Portfolio).options(selectinload(Portfolio.positions)).order_by(Portfolio.name)
        )
    )


def portfolio_weights(session: Session, portfolio: Portfolio) -> dict[str, float]:
    return {p.instrument.symbol: p.weight for p in portfolio.positions}


def portfolio_nav(
    session: Session, portfolio: Portfolio, days: int | None = None
) -> pd.Series:
    """Buy-and-hold NAV series (base 100). Empty series if no price data."""
    weights = portfolio_weights(session, portfolio)
    prices = load_close_prices(session, list(weights))
    if prices.empty:
        return pd.Series(dtype=float)
    nav = calcs.portfolio_value_series(prices, weights)
    if days:
        nav = nav.iloc[-days:]
        nav = nav / nav.iloc[0] * 100.0  # re-base to 100 at window start
    return nav


def portfolio_kpis(
    session: Session, portfolio: Portfolio, days: int | None = None
) -> dict[str, float] | None:
    nav = portfolio_nav(session, portfolio, days)
    if len(nav) < 2:
        return None
    return calcs.kpi_summary(nav)


def portfolio_drawdown(
    session: Session, portfolio: Portfolio, days: int | None = None
) -> pd.Series:
    nav = portfolio_nav(session, portfolio, days)
    if nav.empty:
        return pd.Series(dtype=float)
    return calcs.drawdown_series(nav)


def portfolio_correlations(session: Session, portfolio: Portfolio) -> pd.DataFrame:
    weights = portfolio_weights(session, portfolio)
    prices = load_close_prices(session, list(weights))
    if prices.empty:
        return pd.DataFrame()
    return calcs.correlation_matrix(prices)


def instrument_kpis(session: Session, symbol: str) -> dict[str, float] | None:
    prices = load_close_prices(session, [symbol])
    if prices.empty or symbol not in prices.columns:
        return None
    series = prices[symbol].dropna()
    if len(series) < 2:
        return None
    return calcs.kpi_summary(series)


def latest_quote(session: Session, instrument: Instrument) -> QuoteCache | None:
    return session.get(QuoteCache, instrument.id)
