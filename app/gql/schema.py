"""GraphQL schema (Strawberry).

Thin resolvers over app.services.analytics — no business logic here.
Field names are snake_case in Python and auto-exposed as camelCase.
"""

from __future__ import annotations

import datetime as dt

import strawberry
from fastapi import Depends
from sqlalchemy.orm import Session
from strawberry.fastapi import GraphQLRouter
from strawberry.types import Info

from app.db.models import Instrument as InstrumentModel
from app.db.models import Portfolio as PortfolioModel
from app.db.models import SessionLocal
from app.services import analytics


@strawberry.type
class Quote:
    price: float
    change_percent: float | None
    as_of: dt.datetime


@strawberry.type
class KpiSummary:
    cumulative_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float


@strawberry.type
class TimePoint:
    date: dt.date
    value: float


@strawberry.type
class CorrelationEntry:
    symbol_a: str
    symbol_b: str
    value: float


def _session(info: Info) -> Session:
    return info.context["session"]


@strawberry.type
class InstrumentType:
    symbol: str
    name: str
    sector: str | None
    currency: str

    @staticmethod
    def from_model(m: InstrumentModel) -> "InstrumentType":
        return InstrumentType(symbol=m.symbol, name=m.name, sector=m.sector, currency=m.currency)

    @strawberry.field
    def quote(self, info: Info) -> Quote | None:
        session = _session(info)
        from sqlalchemy import select

        inst = session.scalar(
            select(InstrumentModel).where(InstrumentModel.symbol == self.symbol)
        )
        q = analytics.latest_quote(session, inst) if inst else None
        if not q:
            return None
        return Quote(price=q.price, change_percent=q.change_percent, as_of=q.as_of)

    @strawberry.field
    def kpis(self, info: Info) -> KpiSummary | None:
        k = analytics.instrument_kpis(_session(info), self.symbol)
        return KpiSummary(**k) if k else None


@strawberry.type
class PositionType:
    weight: float
    instrument: InstrumentType


@strawberry.type
class PortfolioType:
    slug: str
    name: str
    description: str | None

    @staticmethod
    def from_model(m: PortfolioModel) -> "PortfolioType":
        return PortfolioType(slug=m.slug, name=m.name, description=m.description)

    def _model(self, session: Session) -> PortfolioModel:
        return analytics.get_portfolio(session, self.slug)

    @strawberry.field
    def positions(self, info: Info) -> list[PositionType]:
        session = _session(info)
        pf = self._model(session)
        return [
            PositionType(weight=p.weight, instrument=InstrumentType.from_model(p.instrument))
            for p in sorted(pf.positions, key=lambda p: -p.weight)
        ]

    @strawberry.field(description="Headline KPIs over the window (default: full history).")
    def kpis(self, info: Info, days: int | None = None) -> KpiSummary | None:
        session = _session(info)
        k = analytics.portfolio_kpis(session, self._model(session), days)
        return KpiSummary(**k) if k else None

    @strawberry.field(description="Buy-and-hold NAV, base 100 at window start.")
    def nav_series(self, info: Info, days: int | None = None) -> list[TimePoint]:
        session = _session(info)
        nav = analytics.portfolio_nav(session, self._model(session), days)
        return [TimePoint(date=d, value=float(v)) for d, v in nav.items()]

    @strawberry.field(description="Drawdown curve (0 to negative fractions).")
    def drawdown_series(self, info: Info, days: int | None = None) -> list[TimePoint]:
        session = _session(info)
        dd = analytics.portfolio_drawdown(session, self._model(session), days)
        return [TimePoint(date=d, value=float(v)) for d, v in dd.items()]

    @strawberry.field(description="Pairwise return correlations between holdings.")
    def correlations(self, info: Info) -> list[CorrelationEntry]:
        session = _session(info)
        corr = analytics.portfolio_correlations(session, self._model(session))
        entries: list[CorrelationEntry] = []
        for a in corr.columns:
            for b in corr.columns:
                entries.append(CorrelationEntry(symbol_a=a, symbol_b=b, value=float(corr.loc[a, b])))
        return entries


@strawberry.type
class Query:
    @strawberry.field
    def portfolios(self, info: Info) -> list[PortfolioType]:
        return [PortfolioType.from_model(m) for m in analytics.list_portfolios(_session(info))]

    @strawberry.field
    def portfolio(self, info: Info, slug: str) -> PortfolioType | None:
        m = analytics.get_portfolio(_session(info), slug)
        return PortfolioType.from_model(m) if m else None

    @strawberry.field
    def instruments(self, info: Info) -> list[InstrumentType]:
        from sqlalchemy import select

        session = _session(info)
        return [
            InstrumentType.from_model(m)
            for m in session.scalars(select(InstrumentModel).order_by(InstrumentModel.symbol))
        ]


schema = strawberry.Schema(query=Query)


def _get_session():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


async def get_context(session: Session = Depends(_get_session)) -> dict:
    return {"session": session}


def create_graphql_router() -> GraphQLRouter:
    return GraphQLRouter(schema, context_getter=get_context, path="/graphql")
