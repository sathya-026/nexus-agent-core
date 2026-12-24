import json
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import db_error

logger = logging.getLogger(__name__)


async def save_tool_call(
    db: AsyncSession,
    message_id: int,
    tool_id: int | None,
    input_data: dict,
    output: dict,
    status: str,
    latency_ms: int,
    tool_name: str | None = None,
) -> int:
    try:
        result = await db.execute(
            text("""
                INSERT INTO tool_calls
                    (message_id, tool_id, tool_name, input, output, status, latency_ms)
                VALUES
                    (:message_id, :tool_id, :tool_name, :input, :output, :status, :latency_ms)
                RETURNING id
            """),
            {
                "message_id": message_id, "tool_id": tool_id, "tool_name": tool_name,
                "input": json.dumps(input_data), "output": json.dumps(output),
                "status": status, "latency_ms": latency_ms,
            },
        )
        await db.commit()
        return result.fetchone().id
    except Exception as e:
        db_error("save_tool_call", e)
        await db.rollback()
