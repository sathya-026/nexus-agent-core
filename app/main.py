import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import check_db_connection, _ASYNC_ENGINE, _ASYNC_SESSIONMAKER, get_checkpointer_pool
from app.routers import chat
from app.agent.planner import ChatTurn
from app.jobs.index_document import IndexDocument
from app.jobs.sweep import run_sweeper
from app.jobs.worker import Worker

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.core.redis import create_redis_client

from app.core.observability import RequestContextMiddleware, setup_logging

setup_logging()  # LOG_LEVEL env, defaults to INFO
logger = logging.getLogger(__name__)

# ── Lifespan ──────────────────────────────────────────────────────────────────
#
# Code before `yield` runs at startup, code after runs at shutdown.
# This is where you'd warm up connection pools, load models into memory, etc.


logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):    
    logger.info("🚀 Nexus agent-core starting...")

    pool = get_checkpointer_pool()
    await pool.open()

    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()

    app.state.checkpointer = checkpointer
    db_ok = await check_db_connection()
    if not db_ok:
        raise RuntimeError("Cannot connect to Postgres — check DATABASE_URL")
    logger.info("✅ Database connected")
    logger.info(
        "models configured",
        extra={"embed_model": settings.embedding_model, "chat_model": settings.chat_model},
    )

    app.state.redis = create_redis_client(settings.redis_url)
    logger.info("Redis client created.")

    worker = Worker(
        _ASYNC_SESSIONMAKER,
        {
            "index_document": IndexDocument(_ASYNC_SESSIONMAKER, app.state.redis),
            "chat_turn": ChatTurn(_ASYNC_SESSIONMAKER, app.state.redis, checkpointer),  # resumes
        },
        concurrency=settings.worker_concurrency,
        reserved={"chat_turn": settings.chat_recovery_concurrency},  # a visitor is waiting
    )
    app.state.worker = worker  # live chat turns run through it even when polling is off
    sweeper: asyncio.Task | None = None
    if settings.run_worker:
        worker.start()
        sweeper = asyncio.create_task(run_sweeper(_ASYNC_SESSIONMAKER))

    yield
    # Shutdown
    if sweeper:
        sweeper.cancel()
        await asyncio.gather(sweeper, return_exceptions=True)
    await worker.stop()  # before the pools it uses are closed
    await pool.close()
    await _ASYNC_ENGINE.dispose()
    await app.state.redis.aclose()
    logger.info("disposed database engine and closed connections...")
    logger.info("agent-core shutting down")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Nexus Agent Core",
    description="RAG pipeline, ReAct planner, tool executor",
    version="0.1.0",
    lifespan=lifespan,
    root_path="/api",
    # Only expose docs in development
    docs_url="/docs" if settings.environment == "development" else None,
    redoc_url=None,
)

# CORS — only NestJS and the widget need to reach this service

allowed_origins = [settings.nestjs_url, settings.frontend_url]
allowed_origins.extend(
    [origin.strip() for origin in settings.cors_allowed_origins if origin.strip()]
)

app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["POST", "GET"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(chat.router)


# ── Health ────────────────────────────────────────────────────────────────────


@app.get("/health", tags=["Health"])
async def health():
    db_ok = await check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unreachable",
        "models": {
            "embedding": settings.embedding_model,
            "chat": settings.chat_model,
        },
    }
