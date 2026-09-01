"""Provider abstraction: a common interface over market-data vendors.

Twelve Data supplies historical daily bars (its free tier includes full
history); Finnhub supplies real-time quotes and company profiles (its
free tier restricts historical candles). The ingestion layer only talks
to these interfaces, so vendors can be swapped without touching the
pipeline.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Bar:
    date: dt.date
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float
    change_percent: float | None
    as_of: dt.datetime


@dataclass(frozen=True)
class Profile:
    symbol: str
    name: str
    sector: str | None
    currency: str


class HistoricalBarsProvider(Protocol):
    def fetch_daily_bars(self, symbol: str, start: dt.date, end: dt.date) -> list[Bar]: ...


class QuoteProvider(Protocol):
    def fetch_quote(self, symbol: str) -> Quote: ...
    def fetch_profile(self, symbol: str) -> Profile: ...
