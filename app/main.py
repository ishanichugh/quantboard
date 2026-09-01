"""FastAPI entrypoint: health check + GraphQL at /graphql."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.models import init_db
from app.gql.schema import create_graphql_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="QuantBoard API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tightened to the Vercel domain at deploy time
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(create_graphql_router())


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
