"""
Removes checkpoints whose conversation no longer exists.

Conversations are deleted by NestJS (on their own or through a cascade from an
agent or organization), and nothing links LangGraph's tables to them. Sweeping
covers every such path, including rows left behind before this existed.
"""
import asyncio
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

logger = logging.getLogger(__name__)

_INTERVAL_S = 3600
_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints")


async def delete_orphaned_checkpoints(db: AsyncSession) -> int:
    """Only touches chat threads ({org}:conv:{conversation}). Safe to run anywhere, anytime."""
    removed = 0
    for table in _TABLES:
        result = await db.execute(text(f"""
            DELETE FROM {table} t
            WHERE t.thread_id LIKE '%:conv:%'
              AND NOT EXISTS (
                  SELECT 1 FROM conversations c
                  WHERE CAST(c.id AS text) = split_part(t.thread_id, ':conv:', 2)
              )
        """))
        removed += result.rowcount
    await db.commit()
    return removed


async def run_sweeper(sessions: async_sessionmaker[AsyncSession]) -> None:
    """Once at startup, then hourly, until cancelled."""
    while True:
        try:
            async with sessions() as db:
                removed = await delete_orphaned_checkpoints(db)
            if removed:
                logger.info("removed orphaned checkpoint rows", extra={"rows": removed})
        except Exception:
            logger.warning("checkpoint sweep failed", exc_info=True)
        await asyncio.sleep(_INTERVAL_S)
