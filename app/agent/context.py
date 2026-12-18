from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from redis.asyncio.client import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.agents import _AgentRow


@dataclass
class TenantContext:
    """Per-invocation, request-scoped. Nothing here is persisted by the
    checkpointer — a fresh one is built per turn, see planner._run_turn."""
    db: AsyncSession
    redis: Redis
    agent_id: str
    org_id: str
    conversation_id: str
    agent: _AgentRow
    model: BaseChatModel


def to_context_string(
    messages: list[BaseMessage],
    max_messages: int = 8,
    max_chars_per_message: int = 500,
) -> str:
    """Replaces ConversationMemory.to_context_string() — same output shape,
    built straight from the checkpointer's message list instead of a
    Postgres reload."""
    lines: list[str] = []
    for m in messages[-max_messages:]:
        if m.type not in ("human", "ai") or not m.content:
            continue
        content = " ".join(str(m.content).split())
        if not content:
            continue
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message].rstrip() + "..."
        label = "User" if m.type == "human" else "Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines)