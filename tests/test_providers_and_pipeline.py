import datetime as dt

import pytest

from app.ingestion.providers.finnhub import FinnhubProvider
from app.ingestion.providers.twelve_data import TwelveDataError, TwelveDataProvider

TWELVE_DATA_FIXTURE = {
    "meta": {"symbol": "AAPL", "interval": "1day"},
    "values": [
        {"datetime": "2024-01-03", "open": "184.2", "high": "185.9", "low": "183.4", "close": "184.25", "volume": "58414500"},
        {"datetime": "2024-01-02", "open": "187.1", "high": "188.4", "low": "183.9", "close": "185.64", "volume": "82488700"},
    ],
    "status": "ok",
}

FINNHUB_QUOTE_FIXTURE = {"c": 227.55, "d": 1.2, "dp": 0.53, "h": 228.2, "l": 224.9, "o": 225.1, "pc": 226.35, "t": 1724457600}
FINNHUB_PROFILE_FIXTURE = {"name": "Apple Inc", "finnhubIndustry": "Technology", "currency": "USD", "ticker": "AAPL"}


class TestTwelveDataParsing:
    def test_parses_and_sorts_ascending(self):
        bars = TwelveDataProvider.parse_time_series(TWELVE_DATA_FIXTURE)
        assert len(bars) == 2
        assert bars[0].date == dt.date(2024, 1, 2)  # sorted oldest-first
        assert bars[0].close == pytest.approx(185.64)
        assert bars[1].volume == pytest.approx(58414500)

    def test_error_payload_raises(self):
        with pytest.raises(TwelveDataError):
            TwelveDataProvider.parse_time_series({"status": "error", "message": "rate limit"})

    def test_empty_values(self):
        assert TwelveDataProvider.parse_time_series({"status": "ok", "values": []}) == []


class TestFinnhubParsing:
    def test_quote(self):
        q = FinnhubProvider.parse_quote("AAPL", FINNHUB_QUOTE_FIXTURE)
        assert q.price == pytest.approx(227.55)
        assert q.change_percent == pytest.approx(0.53)
        assert q.as_of.tzinfo is not None

    def test_quote_missing_fields(self):
        q = FinnhubProvider.parse_quote("XYZ", {})
        assert q.price == 0.0
        assert q.change_percent is None

    def test_profile(self):
        p = FinnhubProvider.parse_profile("AAPL", FINNHUB_PROFILE_FIXTURE)
        assert p.name == "Apple Inc"
        assert p.sector == "Technology"


class TestPipeline:
    @pytest.fixture()
    def session(self, tmp_path, monkeypatch):
        # isolated on-disk SQLite per test
        import importlib

        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
        import app.db.models as models

        importlib.reload(models)
        import app.ingestion.pipeline as pipeline

        importlib.reload(pipeline)
        models.init_db()
        with models.SessionLocal() as s:
            yield s, pipeline, models

    def test_seed_is_idempotent(self, session):
        s, pipeline, models = session
        pipeline.seed(s)
        pipeline.seed(s)  # second run must not duplicate
        from sqlalchemy import func, select

        n_portfolios = s.scalar(select(func.count(models.Portfolio.id)))
        assert n_portfolios == len(pipeline.PORTFOLIOS)
        n_instruments = s.scalar(select(func.count(models.Instrument.id)))
        assert n_instruments == len(pipeline.universe())

    def test_portfolio_weights_sum_to_one(self, session):
        _, pipeline, _ = session
        for slug, spec in pipeline.PORTFOLIOS.items():
            assert sum(spec["weights"].values()) == pytest.approx(1.0), slug

    def test_upsert_skips_existing_dates(self, session):
        s, pipeline, models = session
        pipeline.seed(s)
        from sqlalchemy import select

        inst = s.scalar(select(models.Instrument).limit(1))
        bars = TwelveDataProvider.parse_time_series(TWELVE_DATA_FIXTURE)
        assert pipeline.upsert_bars(s, inst, bars) == 2
        assert pipeline.upsert_bars(s, inst, bars) == 0  # no duplicates
