import logging

from langchain_core.messages import BaseMessage

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


async def save_message(
    db: AsyncSession,
    conversation_id: str,
    role: str,
    content: str,
    tokens_used: int = None,
    latency_ms: int = None,
) -> int:
    """
    Persist one message. sequence_number is assigned by the Postgres
    BEFORE INSERT trigger — never set by application code.

    Returns the inserted message id.
    """
    try:
        result = await db.execute(
            text("""
                INSERT INTO messages
                    (conversation_id, role, content, tokens_used, latency_ms)
                VALUES
                    (:conv_id, :role, :content, :tokens_used, :latency_ms)
                RETURNING *
            """),
            {
                "conv_id": conversation_id,
                "role": role,
                "content": content,
                "tokens_used": tokens_used,
                "latency_ms": latency_ms,
            },
        )
        row = result.fetchone()
        await db.commit()
        return row.id
    except Exception as e:
        logger.exception(f"Error during inserting message {str(e)}")
        await db.rollback()

async def update_message(
    db: AsyncSession,
    message_id: int,
    tokens_used: int = None,
    latency_ms: int = None,
) -> int:
    """
    Persist one message. sequence_number is assigned by the Postgres
    BEFORE INSERT trigger — never set by application code.

    Returns the trigger-assigned sequence_number.
    """
    try:
        result = await db.execute(
            text("""
                UPDATE messages
                SET tokens_used = :tokens_used, latency_ms = :latency_ms
                WHERE id = :message_id
                RETURNING *
            """),
            {
                "message_id": message_id,
                "tokens_used": tokens_used,
                "latency_ms": latency_ms,
            },
        )
        row = result.fetchone()
        await db.commit()
        return row.id
    except Exception as e:
        logger.exception(f"Error during updating message {str(e)}")
        await db.rollback()