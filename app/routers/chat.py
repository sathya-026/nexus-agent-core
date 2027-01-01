"""
Chat endpoint — called directly by the widget (NestJS is not in this path).

Auth: widget session JWT (SessionDep). body.agent_id and body.session_id must
      match the session; private agents also require a session email.
      org_id comes from the session. The conversation is created or fetched here.
"""

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from typing import Any, AsyncGenerator

from app.core.observability import bind, get_request_id
from app.core.redis import get_redis
from app.core.security.widget_session import SessionDep
from app.database import _ASYNC_SESSIONMAKER, get_db
from app.agent import planner
from app.agent.errors import Failure

from app.db.conversations import get_or_create_conversation
from app.db.turns import request_stop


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
    edit_last: bool = Field(False, description="Replace the last user message and its reply")


class StopRequest(BaseModel):
    agent_id: str
    access_type: str
    session_id: str


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

async def _sse_stream(
    generator: AsyncGenerator[tuple[str, Any], None], conversation_id: str
):
    try:
        yield f"data: {json.dumps({'type': 'start', 'conversationId': conversation_id})}\n\n"

        async for event_type, payload in generator:
            if event_type == "token":
                yield f"data: {json.dumps({'type': 'token', 'content': payload})}\n\n"
            elif event_type == "thinking":
                yield f"data: {json.dumps({'type': 'thinking', 'content': payload})}\n\n"
            elif event_type == "step":
                yield f"data: {json.dumps({'type': 'step', **payload})}\n\n"
            elif event_type == "done":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            elif event_type == "error":
                yield f"data: {json.dumps({'type': 'error', 'code': payload.code, 'message': payload.message, 'retryable': payload.retryable, 'requestId': get_request_id()})}\n\n"
    except (GeneratorExit, asyncio.CancelledError):
        logger.info(
            "Client disconnected mid-stream for conversation %s; planner task continues in background",
            conversation_id,
        )
        raise
    except Exception as exc:
        logger.exception("SSE wrapper failed: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'message': 'The agent encountered an error. Please try again.', 'requestId': get_request_id()})}\n\n"

async def _turn_in_progress() -> AsyncGenerator[tuple[str, Any], None]:
    yield "error", Failure(
        "turn_in_progress", "TURN_IN_PROGRESS",
        "I'm still working on your previous message. Please try again in a moment.",
        True, False,
    )


def _authorize(session: Any, access_type: str, agent_id: str, session_id: str) -> None:
    if access_type == 'private' and session.email == None:
        raise HTTPException(status_code=403, detail="Forbidden")
    if agent_id != session.agent_id:
        raise HTTPException(status_code=403, detail="Agent mismatch")
    if session_id != session.session_id:
        raise HTTPException(status_code=403, detail="Session mismatch")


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

    _authorize(session, body.access_type, body.agent_id, body.session_id)

    conversation_id = await get_or_create_conversation(db=db, agent_id=body.agent_id, session_id=body.session_id)

    bind(agent_id=body.agent_id, org_id=session.org_id, conversation_id=conversation_id)

    checkpointer = request.app.state.checkpointer

    try:
        generator = await planner.stream(
            worker=request.app.state.worker,
            sessions=_ASYNC_SESSIONMAKER,
            redis=redis,
            checkpointer=checkpointer,
            agent_id=body.agent_id,
            org_id=session.org_id,
            conversation_id=conversation_id,
            user_message=body.message,
            replace_last=body.edit_last,
        )
    except planner.TurnInProgress:
        generator = _turn_in_progress()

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


@router.post("/stop", status_code=status.HTTP_200_OK)
async def stop(
    session: SessionDep,
    body: StopRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, bool]:
    """
    Stop the reply being written. The open /chat stream then ends with `done`.
    Closing that stream does not stop anything.
    """
    _authorize(session, body.access_type, body.agent_id, body.session_id)
    conversation_id = await get_or_create_conversation(db=db, agent_id=body.agent_id, session_id=body.session_id)
    bind(agent_id=body.agent_id, org_id=session.org_id, conversation_id=conversation_id)
    return {"stopping": await request_stop(db, conversation_id)}
