"""
One automatic retry for transient failures, before the user has seen anything.

stream_with_retry() wraps graph.astream() for a chat turn. If the graph fails with a
rate limit, an overloaded provider or a dropped database connection, and the node
that failed has not streamed any text yet, it waits briefly and resumes the graph.

Resuming (astream(None)) continues from the last checkpoint, so tools that already
ran are not run again. If the failure happened before this turn's input was saved
(for example the checkpoint read itself failed), the input is sent again instead.
"""
import asyncio
import random
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from app.agent.context import TenantContext
from app.agent.errors import classify
from app.core.observability import event_add, event_append

MAX_RETRIES = 1
# kind -> seconds to wait before the retry (rate limits need longer than a dropped connection)
_RETRY_DELAY = {"rate_limited": 2.0, "overloaded": 0.5, "db_unavailable": 0.3}


async def resume_input(
    graph: CompiledStateGraph, config: RunnableConfig, turn_message: HumanMessage,
) -> dict[str, Any] | None:
    """None: this turn's message is already in the checkpoint, resume from it.
    Otherwise: nothing was saved yet, send the message again."""
    state = await graph.aget_state(config)
    saved = any(m.id == turn_message.id for m in state.values.get("messages", []))
    return None if saved else {"messages": [turn_message]}


async def stream_with_retry(
    graph: CompiledStateGraph, turn_message: HumanMessage, context: TenantContext, config: RunnableConfig,
) -> AsyncIterator[tuple[Any, dict[str, Any]]]:
    """Same items as graph.astream(..., stream_mode="messages"). turn_message needs an explicit id."""
    graph_input: dict[str, Any] | None = {"messages": [turn_message]}
    retries = 0
    streamed = False  # has the node attempt that is running now sent text to the user?
    while True:
        try:
            async for message, metadata in graph.astream(
                graph_input, context=context, config=config, stream_mode="messages",
                # tool calls must be saved before they run, or a resume can't know about them
                durability="sync",
            ):
                node = metadata.get("langgraph_node")
                if node == "agent" and isinstance(message, AIMessageChunk) and message.text:
                    streamed = True
                elif node == "tools":
                    streamed = False  # a new model call starts after the tools ran
                yield message, metadata
            return
        except GraphRecursionError:
            raise
        except Exception as exc:
            failure = classify(exc)
            delay = _RETRY_DELAY.get(failure.kind)
            if delay is None or streamed or retries >= MAX_RETRIES:
                raise
            try:
                graph_input = await resume_input(graph, config, turn_message)
            except Exception:
                raise exc  # can't tell what was saved: don't risk a duplicate
            retries += 1
            event_add("llm_retries")
            event_append("retries", {"kind": failure.kind, "status": failure.status})
            await asyncio.sleep(delay + random.uniform(0, 0.25))