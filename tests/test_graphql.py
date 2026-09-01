"""End-to-end GraphQL tests against an isolated SQLite DB with synthetic bars."""

import datetime as dt
import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/gql.db")

    import app.db.models as models

    importlib.reload(models)
    import app.services.analytics as analytics

    importlib.reload(analytics)
    import app.ingestion.pipeline as pipeline

    importlib.reload(pipeline)
    import app.gql.schema as schema

    importlib.reload(schema)
    import app.main as main

    importlib.reload(main)

    models.init_db()
    with models.SessionLocal() as session:
        pipeline.seed(session)
        _insert_synthetic_bars(session, models, pipeline.universe())

    with TestClient(main.app) as c:
        yield c


def _insert_synthetic_bars(session, models, symbols, n_days=120):
    """Deterministic upward-drifting series, distinct per symbol."""
    from sqlalchemy import select

    start = dt.date(2025, 1, 6)  # a Monday
    dates = []
    d = start
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)

    for i, symbol in enumerate(symbols):
        inst = session.scalar(select(models.Instrument).where(models.Instrument.symbol == symbol))
        rng = np.random.default_rng(i)
        rets = rng.normal(0.0005, 0.01, n_days)
        prices = 100.0 * np.cumprod(1 + rets)
        for date, close in zip(dates, prices):
            session.add(
                models.DailyBar(
                    instrument_id=inst.id,
                    date=date,
                    open=close,
                    high=close * 1.01,
                    low=close * 0.99,
                    close=float(close),
                    volume=1e6,
                )
            )
    session.commit()


def gql(client, query, variables=None):
    resp = client.post("/graphql", json={"query": query, "variables": variables or {}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "errors" not in body, body.get("errors")
    return body["data"]


def test_list_portfolios(client):
    data = gql(client, "{ portfolios { slug name } }")
    slugs = {p["slug"] for p in data["portfolios"]}
    assert {"us-tech-growth", "defensive-income", "diversified-core"} <= slugs


def test_portfolio_kpis_and_positions(client):
    data = gql(
        client,
        """
        query($slug: String!) {
          portfolio(slug: $slug) {
            name
            kpis { cumulativeReturn annualizedVolatility sharpeRatio maxDrawdown }
            positions { weight instrument { symbol } }
          }
        }
        """,
        {"slug": "us-tech-growth"},
    )
    pf = data["portfolio"]
    assert pf["name"] == "US Tech Growth"
    assert pf["kpis"]["annualizedVolatility"] > 0
    assert pf["kpis"]["maxDrawdown"] <= 0
    weights = [p["weight"] for p in pf["positions"]]
    assert sum(weights) == pytest.approx(1.0)
    assert weights == sorted(weights, reverse=True)  # sorted by weight desc


def test_nav_series_window_rebased(client):
    data = gql(
        client,
        """
        {
          portfolio(slug: "diversified-core") {
            navSeries(days: 30) { date value }
          }
        }
        """,
    )
    series = data["portfolio"]["navSeries"]
    assert len(series) == 30
    assert series[0]["value"] == pytest.approx(100.0)  # re-based at window start
    # dates strictly increasing
    dates = [s["date"] for s in series]
    assert dates == sorted(dates)


def test_drawdown_series_non_positive(client):
    data = gql(
        client,
        '{ portfolio(slug: "defensive-income") { drawdownSeries { value } } }',
    )
    values = [p["value"] for p in data["portfolio"]["drawdownSeries"]]
    assert values and all(v <= 1e-9 for v in values)


def test_correlations_symmetric_with_unit_diagonal(client):
    data = gql(
        client,
        '{ portfolio(slug: "us-tech-growth") { correlations { symbolA symbolB value } } }',
    )
    entries = {(e["symbolA"], e["symbolB"]): e["value"] for e in data["portfolio"]["correlations"]}
    for (a, b), v in entries.items():
        if a == b:
            assert v == pytest.approx(1.0)
        assert v == pytest.approx(entries[(b, a)])


def test_unknown_portfolio_returns_null(client):
    data = gql(client, '{ portfolio(slug: "does-not-exist") { name } }')
    assert data["portfolio"] is None


def test_instruments_with_kpis(client):
    data = gql(client, "{ instruments { symbol kpis { cumulativeReturn } } }")
    assert len(data["instruments"]) == 12
    assert all(i["kpis"] is not None for i in data["instruments"])
