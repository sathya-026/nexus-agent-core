import asyncio
import time
import uuid
import logging

from langgraph.errors import GraphRecursionError

from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage

from app.database import _ASYNC_SESSIONMAKER as async_sessionmaker
from app.agent.context import TenantContext
from app.agent.errors import classify
from app.agent.errors import classify
from app.agent.retry import stream_with_retry
from app.agent.graph import build_chat_graph
from app.agent.memory import update_conversation_intent
from app.ai.llm import get_provider
from app.ai.tool_helper import build_tools, ToolRun
from app.ai.tools import search_knowledge_base, list_capabilities
from app.db.agents import load_agent
from app.db.tools import load_tools
from app.db.messages import save_message
from app.db.tool_call import save_tool_call
from app.db.conversations import update_conversation_stats
from app.db.analytics import log_event
from app.common.constants import AnalyticEvent, MAX_ITERATIONS
from app.core.observability import (
    event_fail,
    event_append,
    event_set,
    event_setdefault,
    wide_event,
)

logger = logging.getLogger(__name__)


async def _run_turn(
    redis, checkpointer, agent_id, org_id, conversation_id, user_message, queue
):
    """Detached task body. Owns this turn's wide event: it is created here, inside
    the task, so it is independent of the HTTP request that spawned it (the task
    keeps running after a client disconnect)."""
    async with wide_event("chat_turn"):
        await _observed_run_turn(
            redis, checkpointer, agent_id, org_id, conversation_id, user_message, queue
        )


async def _observed_run_turn(
    redis, checkpointer, agent_id, org_id, conversation_id, user_message, queue
):
    async with async_sessionmaker() as db:
        try:
            agent = await load_agent(db, agent_id, org_id)
            tool_rows = await load_tools(db, agent_id)
            tools = build_tools(tool_rows) + [search_knowledge_base, list_capabilities]

            event_set(
                provider=agent.llm_provider,
                model=agent.llm_model,
                tools_available=len(tools),
            )

            llm = get_provider(agent.llm_provider, agent.llm_model)
            model = llm.bind_tools(tools)
            graph = build_chat_graph(tools, checkpointer)

            context = TenantContext(
                db=db,
                redis=redis,
                agent_id=agent_id,
                org_id=org_id,
                conversation_id=conversation_id,
                agent=agent,
                model=model,
            )
            config = {
                "configurable": {"thread_id": f"{org_id}:conv:{conversation_id}"},
                "recursion_limit": 2 * MAX_ITERATIONS + 2,
            }

            turn_content: list[str] = []
            prompt_tokens = completion_tokens = total_tokens = 0
            start_ms = time.monotonic()
            await save_message(db, conversation_id, role="user", content=user_message)
            try:
                turn_message = HumanMessage(content=user_message, id=str(uuid.uuid4()))
                async for message, metadata in stream_with_retry(
                    graph, turn_message, context, config
                ):
                    node = metadata.get("langgraph_node")

                    if node == "agent" and isinstance(message, AIMessageChunk):
                        for block in message.content_blocks:
                            if block["type"] == "reasoning" and block.get("reasoning"):
                                await queue.put(("thinking", block["reasoning"]))
                        for call in message.tool_call_chunks:
                            if call.get("name") and call.get("id"):
                                await queue.put(("step", {"id": call["id"], "name": call["name"], "state": "running"}))
                        if message.text:
                            turn_content.append(message.text)
                            event_setdefault(
                                ttft_ms=int((time.monotonic() - start_ms) * 1000)
                            )
                            await queue.put(("token", message.text))
                        if message.usage_metadata:
                            usage = message.usage_metadata
                            prompt_tokens += usage.get("input_tokens", 0)
                            completion_tokens += usage.get("output_tokens", 0)
                            total_tokens += usage.get("total_tokens", 0)

                    elif node == "tools" and isinstance(message, ToolMessage):
                        run: ToolRun = _run_from(message)
                        await queue.put(("step", {
                            "id": message.tool_call_id,
                            "name": message.name,
                            "state": "done" if run.status == "success" else "failed",
                        }))
                        event_append(
                            "tool_calls",
                            {
                                "name": message.name,
                                "status": run.status,
                                "ms": run.latency_ms,
                            },
                        )
                        tool_msg_id = await save_message(
                            db, conversation_id, role="tool", content=None
                        )
                        await save_tool_call(
                            db,
                            message_id=tool_msg_id,
                            tool_id=run.tool_id,
                            tool_name=message.name,
                            input_data=run.input,
                            output=run.output,
                            status=run.status,
                            latency_ms=run.latency_ms,
                        )
                        if run.status != "success":
                            await log_event(
                                db,
                                org_id,
                                agent_id,
                                AnalyticEvent.TOOL_FAILURE,
                                {"tool_name": message.name, "status": run.status},
                                conversation_id=conversation_id,
                            )
            except GraphRecursionError:
                event_set(outcome="recursion_limit")
                # logger.warning(
                #     "Recursion limit (%d) hit for conversation %s",
                #     config["recursion_limit"], conversation_id,
                # )
                await log_event(
                    db,
                    org_id,
                    agent_id,
                    AnalyticEvent.TOOL_ITERATION_LIMIT,
                    {"recursion_limit": config["recursion_limit"]},
                    conversation_id=conversation_id,
                )
                fallback = (
                    "I wasn't able to finish this within my step limit — I may have been "
                    "going back and forth between tools too long. Could you try rephrasing "
                    "or narrowing the request?"
                    if not turn_content
                    else "\n\n_(stopped early — reached my step limit before finishing)_"
                )
                turn_content.append(fallback)
                await queue.put(("token", fallback))

            event_set(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
            await save_message(
                db,
                conversation_id,
                role="assistant",
                content="".join(turn_content) or None,
                tokens_used=completion_tokens,
                latency_ms=int((time.monotonic() - start_ms) * 1000),
            )
            await update_conversation_stats(
                db, conversation_id, tokens_delta=total_tokens
            )

            final_state = await graph.aget_state(config)
            # await update_conversation_intent(redis, conversation_id, final_state.values["messages"])

            await queue.put(("done", None))

        except Exception as exc:
            event_fail(exc)
            failure = classify(exc)
            event_set(
                failure_kind=failure.kind,
                provider_status=failure.status,
                provider_code=failure.provider_code,
                retryable=failure.retryable,
            )
            if failure.kind == "unknown":
                logger.exception(
                    "Turn failed for conversation %s: %s", conversation_id, exc
                )
            elif failure.operator_action:
                # quota / bad key / bad model: someone on our side has to act. One line,
                # no traceback (the chat_turn event has provider, model and request_id).
                logger.error(
                    "LLM failure needs attention",
                    extra={
                        "failure_kind": failure.kind,
                        "provider_status": failure.status,
                        "provider_code": failure.provider_code,
                    },
                )
            # transient failures (rate limit, overloaded) only appear on the chat_turn event
            await queue.put(("error", failure))
        finally:
            await queue.put((None, None))  # sentinel — always sent, success or failure

def _run_from(message: ToolMessage) -> ToolRun:
    """ToolNode's own error messages (e.g. unknown tool) carry no artifact."""
    if isinstance(message.artifact, ToolRun):
        return message.artifact
    detail: str = str(message.content)[:500]
    logger.warning(
        "tool call rejected before execution",
        extra={"tool": message.name, "detail": detail},
    )
    return ToolRun(
        tool_id=None, input={}, output={"error": detail}, status="failed", latency_ms=0
    )

def _log_task_crash(task: asyncio.Task) -> None:
    if task.cancelled():
        logger.warning("Planner task was cancelled unexpectedly")
        return
    exc = task.exception()
    if exc:
        logger.error("Planner task crashed outside its own try/except: %r", exc)


def stream(redis, checkpointer, agent_id, org_id, conversation_id, user_message):
    """Spawns the turn as an independent task so an HTTP disconnect can't
    cancel it mid-write, then yields (event_type, payload) as they arrive.
    The task keeps running and keeps committing even if nothing is reading
    this generator anymore."""

    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(
        _run_turn(
            redis, checkpointer, agent_id, org_id, conversation_id, user_message, queue
        )
    )
    task.add_done_callback(_log_task_crash)

    async def _reader():
        while True:
            event_type, payload = await queue.get()
            if event_type is None:
                break
            yield event_type, payload

    return _reader()
