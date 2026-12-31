
import logging
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import db_error

logger = logging.getLogger(__name__)


async def get_or_create_conversation(
    db: AsyncSession,
    agent_id: str,
    session_id: str,
    end_user_id: Optional[str] = None,
) -> str:
    """
    Return the conversation_id for (agent_id, session_id), creating the row
    if this is the widget's first message in this browser session.

    ON CONFLICT DO NOTHING handles the race where two tab-duplicated requests
    arrive simultaneously — only one INSERT wins, both then SELECT the winner.
    """
    try:
        await db.execute(
            text("""
                INSERT INTO conversations
                    (agent_id, session_id, end_user_id, status,
                     total_tokens, message_count, started_at, last_message_at)
                VALUES
                    (:agent_id, :session_id, :end_user_id, 'active',
                     0, 0, NOW(), NOW())
                ON CONFLICT (session_id) DO NOTHING
            """),
            {
                "agent_id": agent_id,
                "session_id": session_id,
                "end_user_id": end_user_id,
            },
        )

        result = await db.execute(
            text("SELECT id FROM conversations WHERE session_id = :sid"),
            {"sid": session_id},
        )
        await db.commit()
        return str(result.fetchone().id)

    except Exception as e:
        db_error("get_or_create_conversation", e)
        await db.rollback()
