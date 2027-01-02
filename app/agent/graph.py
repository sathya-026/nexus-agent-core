# app/agent/graph.py
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime

from app.agent.context import TenantContext, to_context_string
from app.agent.history import model_view
from app.agent.query_router.router import route as semantic_router
from app.agent.query_router.types import RouteResult
from app.ai.prompts import build_system_prompt
from app.common.constants import AnalyticEvent
from app.config import settings
from app.db.analytics import log_event

from app.core.observability import event_add, event_set

logger = logging.getLogger(__name__)


class ChatState(MessagesState):
    """MessagesState + routing metadata. `route_result` is written once per
    turn by `route_node` and read nowhere downstream yet — it exists for
    analytics and for whatever the search_knowledge_base tool wants to use
    as a contextualized query override."""
    route_result: RouteResult | None


def _recent_context(messages: list[BaseMessage], turns: int = 10) -> str:
    """Replaces memory.to_context_string(). Built straight from checkpointer
    state instead of a Postgres reload — only Human/AI text, tool chatter
    stripped, same as before."""
    lines = []
    for m in messages[-turns:]:
        if m.type == "human" and m.content:
            lines.append(f"user: {m.content}")
        elif m.type == "ai" and m.content:
            lines.append(f"assistant: {m.content}")
    return "\n".join(lines)


async def route_node(state: ChatState, runtime: Runtime[TenantContext]) -> dict[str, Any]:
    ctx = runtime.context
    user_message = state["messages"][-1].content
    conversation_context = _recent_context(state["messages"][:-1])

    t0 = time.monotonic()

    result = await semantic_router(
        db=ctx.db,
        redis=ctx.redis,
        agent_id=ctx.agent_id,
        conversation_id=ctx.conversation_id,
        user_message=user_message,
        conversation_context=conversation_context,
    )

    event_set(route=result.route.value, route_ms=int((time.monotonic() - t0) * 1000))

    await log_event(
        ctx.db, ctx.org_id, ctx.agent_id, AnalyticEvent.SEMANTIC_ROUTING,
        {
            "route": result.route.value,
            "matched_tools": result.matched_tools,
            "contextualized_query": bool(result.query_text and result.query_text != user_message),
        },
        conversation_id=ctx.conversation_id,
    )
    return {"route_result": result}


async def agent_node(state: ChatState, runtime: Runtime[TenantContext]) -> dict[str, Any]:
    ctx = runtime.context
    # rag_context="" — RAG is a tool call now, nothing to pre-inject.
    system = SystemMessage(content=build_system_prompt(ctx.agent.system_prompt, rag_context=""))
    history = model_view(
        state["messages"],
        max_tokens=settings.history_max_tokens,
        keep_tokens=settings.history_keep_tokens,
        tool_result_tokens=settings.tool_result_max_tokens,
    )
    if len(history) < len(state["messages"]):
        event_set(history_messages_left_out=len(state["messages"]) - len(history))
    t0 = time.monotonic()
    try:
        response = await ctx.model.ainvoke([system, *history])
    finally:
        event_add("llm_calls")
        event_add("llm_ms", int((time.monotonic() - t0) * 1000))
    return {"messages": [response]}


def build_chat_graph(tools: list[BaseTool], checkpointer: AsyncPostgresSaver):
    """Compiled per-turn — tools are tenant-specific, so there's no single
    static graph to reuse across agents. Building a StateGraph is pure
    Python wiring (no I/O), so this is cheap; the checkpointer and its
    Postgres pool are the only things actually shared across calls."""
    graph = StateGraph(ChatState, context_schema=TenantContext)

    # graph.add_node("route", route_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    # graph.add_edge(START, "route")
    # graph.add_edge("route", "agent")
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer)