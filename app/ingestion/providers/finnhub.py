"""Finnhub adapter: real-time quotes and company profiles.

Free tier: 60 req/min. Note: historical candles are NOT available on
the free tier (403) — that's why history comes from Twelve Data.
"""

from __future__ import annotations

import datetime as dt
import os

import httpx

from .base import Profile, Quote

BASE_URL = "https://finnhub.io/api/v1"


class FinnhubProvider:
    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key or os.environ.get("FINNHUB_API_KEY", "")
        self._client = client or httpx.Client(timeout=15)

    def fetch_quote(self, symbol: str) -> Quote:
        resp = self._client.get(
            f"{BASE_URL}/quote", params={"symbol": symbol, "token": self.api_key}
        )
        resp.raise_for_status()
        return self.parse_quote(symbol, resp.json())

    def fetch_profile(self, symbol: str) -> Profile:
        resp = self._client.get(
            f"{BASE_URL}/stock/profile2", params={"symbol": symbol, "token": self.api_key}
        )
        resp.raise_for_status()
        return self.parse_profile(symbol, resp.json())

    @staticmethod
    def parse_quote(symbol: str, payload: dict) -> Quote:
        ts = payload.get("t") or 0
        return Quote(
            symbol=symbol,
            price=float(payload.get("c") or 0.0),
            change_percent=float(payload["dp"]) if payload.get("dp") is not None else None,
            as_of=dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
            if ts
            else dt.datetime.now(dt.timezone.utc),
        )

    @staticmethod
    def parse_profile(symbol: str, payload: dict) -> Profile:
        return Profile(
            symbol=symbol,
            name=payload.get("name") or symbol,
            sector=payload.get("finnhubIndustry"),
            currency=payload.get("currency") or "USD",
        )
