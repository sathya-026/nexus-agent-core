import json
import logging

from app.common.constants import AnalyticEvent
from app.core.observability import db_error, event_append, get_request_id

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


async def log_event(
    db: AsyncSession,
    org_id: str,
    agent_id: str,
    event_type: AnalyticEvent,
    payload: dict,
    conversation_id: str = None,
) -> None:
    try:
        await db.execute(
            text("""
                INSERT INTO analytics_events
                    (org_id, agent_id, event_type, payload, conversation_id)
                VALUES
                    (:org_id, :agent_id, :event_type, :payload, :conversation_id)
            """),
            {
                "org_id": org_id,
                "agent_id": agent_id,
                "event_type": event_type,
                "payload": json.dumps({**payload, **({"request_id": rid} if (rid := get_request_id()) else {})}),
                "conversation_id": conversation_id,
            },
        )
        await db.commit()
        event_append("analytics_events", getattr(event_type, "value", event_type))
    except Exception as exc:
        db_error("log_event", exc)
        await db.rollback()
