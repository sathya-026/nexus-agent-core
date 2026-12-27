"""
Database connection for the agent-core.

We use SQLAlchemy's async engine (via asyncpg driver) so that DB calls
don't block FastAPI's event loop. Every await db.execute(...) yields
control back while Postgres is thinking — letting other requests run.

We do NOT use SQLAlchemy ORM models here. The NestJS side owns schema
migrations. Here we talk to the DB using raw SQL via text() — it's
simpler, easier to debug, and the queries are straightforward enough
that an ORM adds no value.

pgvector: The `vector` type is not a native Postgres type from SQLAlchemy's
perspective. We register it at connection time so asyncpg knows how to
serialize/deserialize Python lists ↔ Postgres vector columns.
"""

import logging
import ssl
from typing import Any, AsyncGenerator

from psycopg_pool import AsyncConnectionPool
from sqlalchemy.engine.url import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy import text
from pgvector.asyncpg import register_vector

from app.config import settings
from sqlalchemy import event

logger = logging.getLogger(__name__)

# ── Engine ───────────────────────────────────────────────────────────────────
#
# pool_size=10: up to 10 persistent connections
# max_overflow=20: up to 20 extra connections when the pool is full
# pool_pre_ping=True: test connections before using them (handles DB restarts)

def get_asyncpg_ssl_args(url: str | URL) -> tuple[URL, dict[str, Any]]:
    """Return the URL and connect_args for a CA-verified asyncpg connection."""
    parsed: URL = make_url(url)
    if not settings.db_ssl_ca_path:
        return parsed, {}

    # asyncpg's connect() rejects these libpq-style params when SQLAlchemy passes them through
    parsed = parsed.difference_update_query(["sslmode", "sslrootcert", "ssl"])
    # Verifies both the certificate chain and the hostname
    context: ssl.SSLContext = ssl.create_default_context(cafile=settings.db_ssl_ca_path)
    return parsed, {"ssl": context}

def new_async_engine(uri: URL) -> AsyncEngine:
    url, connect_args = get_asyncpg_ssl_args(uri)
    return create_async_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        pool_timeout=30.0,
        pool_recycle=600,
        hide_parameters=True,
    )


_ASYNC_ENGINE = new_async_engine(settings.database_url)
_ASYNC_SESSIONMAKER = async_sessionmaker(_ASYNC_ENGINE, expire_on_commit=False)


@event.listens_for(_ASYNC_ENGINE.sync_engine, "connect")
def register_vector_event(dbapi_connection, connection_record):
    dbapi_connection.run_async(register_vector)

# ── LangGraph / psycopg Pool ──────────────────────────────────────────────────

def get_psycopg_conninfo(url_or_str: str | URL) -> str:
    """Strip +asyncpg driver prefix so psycopg can parse the URL."""
    url: URL = make_url(url_or_str)
    return url.set(drivername="postgresql").render_as_string(hide_password=False)

_CHECKPOINTER_POOL: AsyncConnectionPool | None = None

def get_psycopg_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"autocommit": True}
    if settings.db_ssl_ca_path:
        # These override any sslmode/sslrootcert in the URL
        kwargs["sslmode"] = "verify-full"
        kwargs["sslrootcert"] = settings.db_ssl_ca_path
    return kwargs

def get_checkpointer_pool() -> AsyncConnectionPool:
    global _CHECKPOINTER_POOL
    if _CHECKPOINTER_POOL is None:
        _CHECKPOINTER_POOL = AsyncConnectionPool(
            conninfo=get_psycopg_conninfo(settings.database_url),
            max_size=10,
            kwargs=get_psycopg_kwargs(),
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
    return _CHECKPOINTER_POOL

# ── Dependency ────────────────────────────────────────────────────────────────
#
# FastAPI routes declare `db: AsyncSession = Depends(get_db)`.
# This function yields a session, runs the route, then commits or rolls back.


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with _ASYNC_SESSIONMAKER() as session:
        try:
            yield session
        except Exception as e:
            await session.rollback()
            raise

# ── Health check ──────────────────────────────────────────────────────────────
async def check_db_connection() -> bool:
    is_healthy = False
    async with _ASYNC_SESSIONMAKER() as session:
        try:        
            await session.execute(text("SELECT 1"))
            is_healthy = True
        except Exception as e:
            logger.warning("database health check failed", extra={"error_type": type(e).__name__})
            is_healthy = False
    return is_healthy
