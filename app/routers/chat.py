# app/routers/chat.py
"""
Internal chat endpoint — called only by NestJS, never by the widget directly.

Auth: X-Internal-Secret header (same pattern as the indexing router).
      All widget-facing auth (API key, domain check, conversation management)
      is handled upstream by NestJS before this endpoint is reached.

Request body carries pre-resolved context:
    agent_id        — validated and org-scoped by NestJS
    org_id          — resolved from the widget's X-Api-Key by NestJS
    conversation_id — created or fetched by NestJS
    message         — raw user text, validated (non-empty, max length) by NestJS

Response: text/event-stream (SSE).
Each event is a JSON object so the widget has a single parsing path.

Event shapes:
    {"type": "token",  "content": "Hello"}   — one per streamed token
    {"type": "done"}                          — stream complete, widget stops reading
    {"type": "error",  "message": "..."}      — planner failed, widget shows fallback
"""

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from typing import AsyncGenerator

from app.core.redis import get_redis
from app.core.security.widget_session import SessionDep
from app.database import get_db
from app.agent import planner

from app.db.conversations import get_or_create_conversation


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    agent_id: str = Field(..., description="Agent UUID, validated by NestJS")
    access_type: str = Field(..., description="Determines if agent is public or private")
    session_id: str = Field(
        ..., description="Session UUID"
    )
    message: str = Field(..., min_length=1, max_length=4000)


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

async def _sse_stream(
    generator: AsyncGenerator[tuple[str, str | None], None], conversation_id: str
):
    try:
        yield f"data: {json.dumps({'type': 'start', 'conversationId': conversation_id})}\n\n"

        async for event_type, payload in generator:
            if event_type == "token":
                yield f"data: {json.dumps({'type': 'token', 'content': payload})}\n\n"
            elif event_type == "done":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            elif event_type == "error":
                yield f"data: {json.dumps({'type': 'error', 'message': 'The agent encountered an error. Please try again.'})}\n\n"

    except (GeneratorExit, asyncio.CancelledError):
        logger.info(
            "Client disconnected mid-stream for conversation %s; planner task continues in background",
            conversation_id,
        )
        raise
    except Exception as exc:
        logger.exception("SSE wrapper failed: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'message': 'The agent encountered an error. Please try again.'})}\n\n"

# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.post("", status_code=status.HTTP_200_OK)
async def chat(
    request: Request,
    session: SessionDep,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis)
) -> StreamingResponse:
    """
    Run the ReAct planner and stream the response to Widget
    """

    if body.access_type == 'private' and session.email == None:
        raise HTTPException(status_code=403, detail="Forbidden")
    if body.agent_id != session.agent_id:
        raise HTTPException(status_code=403, detail="Agent mismatch")
    if body.session_id != session.session_id:
        raise HTTPException(status_code=403, detail="Session mismatch")    

    conversation_id = await get_or_create_conversation(db=db, agent_id=body.agent_id, session_id=body.session_id)

    checkpointer = request.app.state.checkpointer

    generator = planner.stream(
        redis=redis,
        checkpointer=checkpointer,  # plug in your p1-2 accessor
        agent_id=body.agent_id,
        org_id=session.org_id,
        conversation_id=conversation_id,
        user_message=body.message,
    )

    return StreamingResponse(
        _sse_stream(generator, conversation_id),
        media_type="text/event-stream",
        headers={
            # Prevent any intermediate proxy from buffering the stream.
            # nginx needs `proxy_buffering off` on the /chat location block.
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
