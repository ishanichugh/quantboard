"""Twelve Data adapter: historical daily OHLCV via /time_series.

Free tier: ~800 credits/day, 8/minute. A 2-year daily backfill for one
symbol costs a single call (outputsize up to 5000), so a 15-symbol
universe backfills well within limits.
"""

from __future__ import annotations

import datetime as dt
import os
import time

import httpx

from .base import Bar

BASE_URL = "https://api.twelvedata.com"


class TwelveDataError(RuntimeError):
    pass


class TwelveDataProvider:
    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key or os.environ.get("TWELVE_DATA_API_KEY", "")
        self._client = client or httpx.Client(timeout=30)

    def fetch_daily_bars(self, symbol: str, start: dt.date, end: dt.date) -> list[Bar]:
        resp = self._client.get(
            f"{BASE_URL}/time_series",
            params={
                "symbol": symbol,
                "interval": "1day",
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "outputsize": 5000,
                "apikey": self.api_key,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        return self.parse_time_series(payload)

    @staticmethod
    def parse_time_series(payload: dict) -> list[Bar]:
        if payload.get("status") == "error":
            raise TwelveDataError(payload.get("message", "unknown Twelve Data error"))
        values = payload.get("values", [])
        bars = [
            Bar(
                date=dt.date.fromisoformat(v["datetime"][:10]),
                open=float(v["open"]),
                high=float(v["high"]),
                low=float(v["low"]),
                close=float(v["close"]),
                volume=float(v.get("volume") or 0.0),
            )
            for v in values
        ]
        bars.sort(key=lambda b: b.date)
        return bars


def polite_sleep(seconds: float = 8.0) -> None:
    """Stay under the free tier's 8 req/min cap during backfills."""
    time.sleep(seconds)
