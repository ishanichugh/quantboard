"""Ingestion pipeline: seed the universe, backfill history, refresh quotes.

Usage:
    python -m app.ingestion.pipeline seed        # create tables + portfolios
    python -m app.ingestion.pipeline backfill    # 2y of daily bars (Twelve Data)
    python -m app.ingestion.pipeline refresh     # latest bars + live quotes
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    DailyBar,
    Instrument,
    Portfolio,
    Position,
    QuoteCache,
    SessionLocal,
    init_db,
)
from app.ingestion.providers.finnhub import FinnhubProvider
from app.ingestion.providers.twelve_data import TwelveDataProvider, polite_sleep

log = logging.getLogger("ingestion")

# Mock fund definitions: symbol -> weight
PORTFOLIOS: dict[str, dict] = {
    "us-tech-growth": {
        "name": "US Tech Growth",
        "description": "Large-cap technology growth basket",
        "weights": {"AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.20, "GOOGL": 0.15, "AMZN": 0.15},
    },
    "defensive-income": {
        "name": "Defensive Income",
        "description": "Low-beta dividend payers",
        "weights": {"JNJ": 0.25, "PG": 0.25, "KO": 0.20, "PEP": 0.15, "VZ": 0.15},
    },
    "diversified-core": {
        "name": "Diversified Core",
        "description": "Cross-sector core holding",
        "weights": {"AAPL": 0.20, "JPM": 0.20, "XOM": 0.20, "JNJ": 0.20, "MSFT": 0.20},
    },
}


def universe() -> list[str]:
    syms: set[str] = set()
    for p in PORTFOLIOS.values():
        syms.update(p["weights"].keys())
    return sorted(syms)


def seed(session: Session) -> None:
    init_db()
    for symbol in universe():
        if not session.scalar(select(Instrument).where(Instrument.symbol == symbol)):
            session.add(Instrument(symbol=symbol, name=symbol))
    session.flush()
    for slug, spec in PORTFOLIOS.items():
        pf = session.scalar(select(Portfolio).where(Portfolio.slug == slug))
        if not pf:
            pf = Portfolio(slug=slug, name=spec["name"], description=spec["description"])
            session.add(pf)
            session.flush()
        for symbol, weight in spec["weights"].items():
            inst = session.scalar(select(Instrument).where(Instrument.symbol == symbol))
            existing = session.scalar(
                select(Position).where(
                    Position.portfolio_id == pf.id, Position.instrument_id == inst.id
                )
            )
            if not existing:
                session.add(Position(portfolio_id=pf.id, instrument_id=inst.id, weight=weight))
    session.commit()
    log.info("Seeded %d instruments, %d portfolios", len(universe()), len(PORTFOLIOS))


def upsert_bars(session: Session, instrument: Instrument, bars: list) -> int:
    existing_dates = set(
        session.scalars(
            select(DailyBar.date).where(DailyBar.instrument_id == instrument.id)
        ).all()
    )
    new = [b for b in bars if b.date not in existing_dates]
    for b in new:
        session.add(
            DailyBar(
                instrument_id=instrument.id,
                date=b.date,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
        )
    session.commit()
    return len(new)


def backfill(session: Session, years: int = 2) -> None:
    provider = TwelveDataProvider()
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * years)
    symbols = universe()
    for i, symbol in enumerate(symbols):
        inst = session.scalar(select(Instrument).where(Instrument.symbol == symbol))
        bars = provider.fetch_daily_bars(symbol, start, end)
        n = upsert_bars(session, inst, bars)
        log.info("%s: inserted %d bars", symbol, n)
        if i < len(symbols) - 1:
            polite_sleep()  # respect 8 req/min free-tier cap


def refresh(session: Session) -> None:
    """Daily job: append any new bars and refresh live quotes + profiles."""
    backfill(session, years=1)  # upsert skips existing dates, so this is cheap
    fh = FinnhubProvider()
    for symbol in universe():
        inst = session.scalar(select(Instrument).where(Instrument.symbol == symbol))
        try:
            quote = fh.fetch_quote(symbol)
            profile = fh.fetch_profile(symbol)
        except Exception:
            log.exception("Finnhub refresh failed for %s", symbol)
            continue
        inst.name = profile.name
        inst.sector = profile.sector
        inst.currency = profile.currency
        cache = session.get(QuoteCache, inst.id)
        if cache:
            cache.price = quote.price
            cache.change_percent = quote.change_percent
            cache.as_of = quote.as_of.replace(tzinfo=None)
        else:
            session.add(
                QuoteCache(
                    instrument_id=inst.id,
                    price=quote.price,
                    change_percent=quote.change_percent,
                    as_of=quote.as_of.replace(tzinfo=None),
                )
            )
    session.commit()
    log.info("Quotes refreshed for %d symbols", len(universe()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["seed", "backfill", "refresh"])
    parser.add_argument("--years", type=int, default=2)
    args = parser.parse_args()

    init_db()
    with SessionLocal() as session:
        if args.command == "seed":
            seed(session)
        elif args.command == "backfill":
            seed(session)
            backfill(session, years=args.years)
        elif args.command == "refresh":
            refresh(session)


if __name__ == "__main__":
    main()
