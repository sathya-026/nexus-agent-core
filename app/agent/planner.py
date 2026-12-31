"""
Chat turns.

A live turn streams from this process. It is also a job this process holds a
lease on, so if the process dies, a worker finds the expired lease and finishes
the turn from the LangGraph checkpoint; the reply then shows up in history.

The reply and tool rows are built from the checkpoint, not from the stream, so a
resumed turn writes the same rows a live one would.
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.context import TenantContext
from app.agent.errors import Failure, classify
from app.agent.graph import build_chat_graph
from app.agent.retry import resume_input, stream_with_retry
from app.ai.llm import get_provider
from app.ai.tool_helper import ToolRun, build_tools
from app.ai.tools import list_capabilities, search_knowledge_base
from app.common.constants import AnalyticEvent, MAX_ITERATIONS
from app.core.observability import (
    event_append,
    event_set,
    event_setdefault,
    get_request_id,
)
from app.db.agents import load_agent
from app.db.analytics import log_event
from app.db.tools import load_tools
from app.db.turns import CHAT_TURN, load_turn, record_tool_call, save_reply, start_turn
from app.jobs.queue import Job
from app.jobs.types import Commit, PermanentJobError
from app.jobs.worker import Worker

logger = logging.getLogger(__name__)

# A reply that arrives later than this is no longer useful to the visitor
_MAX_RESUME_AGE_S = 900

_BUILT_IN = [search_knowledge_base, list_capabilities]

_STEP_LIMIT_ALONE = (
    "I wasn't able to finish this within my step limit — I may have been "
    "going back and forth between tools too long. Could you try rephrasing "
    "or narrowing the request?"
)
_STEP_LIMIT_SUFFIX = "\n\n_(stopped early — reached my step limit before finishing)_"
_GAVE_UP = "Sorry, I was interrupted and couldn't finish this reply. Please send your message again."
_INTERRUPTED = Failure(
    "interrupted",
    "TURN_INTERRUPTED",
    "The reply was interrupted. It should appear in your chat history shortly.",
    False,
    False,
)


class TurnInProgress(Exception):
    """The conversation's previous turn has not finished."""


class ChatTurn:
    """Job handler for chat_turn. With a `stream` queue it is the live request."""

    event_name = CHAT_TURN

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        redis: Redis,
        checkpointer: AsyncPostgresSaver,
        stream: asyncio.Queue | None = None,
    ) -> None:
        self._sessions = sessions
        self._redis = redis
        self._checkpointer = checkpointer
        self._stream = stream
        self.failure: Failure | None = None
        self.finished = False  # a final event has been sent to the stream

    # ── JobHandler ───────────────────────────────────────────────────────────

    async def run(self, job: Job) -> Commit:
        try:
            return await self._run(job)
        except PermanentJobError:
            raise
        except Exception as exc:
            failure = classify(exc)
            self.failure = failure
            event_set(
                failure_kind=failure.kind,
                provider_status=failure.status,
                provider_code=failure.provider_code,
                retryable=failure.retryable,
            )
            if failure.kind == "unknown":
                logger.exception("Turn failed: %s", type(exc).__name__)
            elif failure.operator_action:
                logger.error(
                    "LLM failure needs attention",
                    extra={
                        "failure_kind": failure.kind,
                        "provider_status": failure.status,
                        "provider_code": failure.provider_code,
                    },
                )
            # A live visitor has seen the error and can retry: never answer behind their back.
            # A resumed turn retries anything that might pass.
            if self._stream or not (failure.retryable or failure.kind == "unknown"):
                raise PermanentJobError(failure.kind) from exc
            raise RuntimeError(failure.kind) from exc

    async def on_failed(self, db: AsyncSession, job: Job, error: str) -> None:
        if self._stream is None:  # nobody is waiting on a stream: say so in history
            await save_reply(db, job.input["conversation_id"], _GAVE_UP)

    async def after(self, job: Job, succeeded: bool, error: str | None) -> None:
        if not succeeded:
            await self._close_tool_calls(job)
        if self._stream:
            self.finished = True
            self._stream.put_nowait(
                ("done", None) if succeeded else ("error", self.failure or _INTERRUPTED)
            )

    # ── The turn ─────────────────────────────────────────────────────────────

    async def _run(self, job: Job) -> Commit:
        conversation_id: str = job.input["conversation_id"]
        async with self._sessions() as db:
            turn = await load_turn(db, job, _MAX_RESUME_AGE_S)
        if turn is None:
            raise PermanentJobError("The turn's message no longer exists")
        if self._stream is None:
            event_set(resumed=True)
            if turn.expired:
                raise PermanentJobError("Too old to resume")

        start = time.monotonic()
        async with self._graph(job) as (graph, context, config, safe_tools):
            message = HumanMessage(content=turn.content, id=job.id)
            note = ""
            try:
                if self._stream:
                    await self._stream_turn(job, graph, message, context, config, start)
                else:
                    await self._resume_turn(graph, message, context, config, safe_tools)
            except GraphRecursionError:
                event_set(outcome="recursion_limit")
                async with self._sessions() as db:
                    await log_event(
                        db,
                        job.org_id,
                        job.agent_id,
                        AnalyticEvent.TOOL_ITERATION_LIMIT,
                        {"recursion_limit": config["recursion_limit"]},
                        conversation_id=conversation_id,
                    )
                note = "limit"

            replies, tool_messages = await self._turn_messages(graph, config, job)
            await self._record(job, tool_messages)
            if note:
                await self._close_tool_calls(job, graph, config)

        content = "".join(m.text for m in replies)
        if note:
            suffix = _STEP_LIMIT_SUFFIX if content else _STEP_LIMIT_ALONE
            content += suffix
            if self._stream:
                self._stream.put_nowait(("token", suffix))

        usage = [m.usage_metadata for m in replies if m.usage_metadata]
        prompt_tokens = sum(u.get("input_tokens", 0) for u in usage)
        completion_tokens = sum(u.get("output_tokens", 0) for u in usage)
        total_tokens = sum(u.get("total_tokens", 0) for u in usage)
        event_set(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        latency_ms = int((time.monotonic() - start) * 1000)

        async def commit(db: AsyncSession) -> None:
            await save_reply(
                db,
                conversation_id,
                content or None,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
            )

        return commit

    async def _stream_turn(
        self,
        job: Job,
        graph: CompiledStateGraph,
        message: HumanMessage,
        context: TenantContext,
        config: RunnableConfig,
        start: float,
    ) -> None:
        async for chunk, metadata in stream_with_retry(graph, message, context, config):
            node = metadata.get("langgraph_node")
            if node == "agent" and isinstance(chunk, AIMessageChunk):
                for block in chunk.content_blocks:
                    if block["type"] == "reasoning" and block.get("reasoning"):
                        self._stream.put_nowait(("thinking", block["reasoning"]))
                for call in chunk.tool_call_chunks:
                    if call.get("name") and call.get("id"):
                        self._stream.put_nowait(
                            (
                                "step",
                                {
                                    "id": call["id"],
                                    "name": call["name"],
                                    "state": "running",
                                },
                            )
                        )
                if chunk.text:
                    event_setdefault(ttft_ms=int((time.monotonic() - start) * 1000))
                    self._stream.put_nowait(("token", chunk.text))
            elif node == "tools" and isinstance(chunk, ToolMessage):
                self._stream.put_nowait(
                    (
                        "step",
                        {
                            "id": chunk.tool_call_id,
                            "name": chunk.name,
                            "state": (
                                "done"
                                if _run_from(chunk).status == "success"
                                else "failed"
                            ),
                        },
                    )
                )
                await self._record(
                    job, [chunk]
                )  # as they happen, so history keeps their order

    async def _resume_turn(
        self,
        graph: CompiledStateGraph,
        message: HumanMessage,
        context: TenantContext,
        config: RunnableConfig,
        safe_tools: set[str],
    ) -> None:
        graph_input = await resume_input(graph, config, message)
        if graph_input is None:
            state = await graph.aget_state(config)
            if not state.next:
                return  # the graph had finished; only the rows were missing
            last = state.values["messages"][-1]
            calls = getattr(last, "tool_calls", None)
            if calls and any(c["name"] not in safe_tools for c in calls):
                # They may already have run. Running a webhook twice is worse than
                # not knowing, so tell the model instead of calling again.
                event_set(tools_not_rerun=[c["name"] for c in calls])
                await graph.aupdate_state(
                    config,
                    {"messages": [_unknown_outcome(c) for c in calls]},
                    as_node="tools",
                )
        await graph.ainvoke(
            graph_input, context=context, config=config, durability="sync"
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    @asynccontextmanager
    async def _graph(
        self, job: Job
    ) -> AsyncIterator[
        tuple[CompiledStateGraph, TenantContext, RunnableConfig, set[str]]
    ]:
        conversation_id: str = job.input["conversation_id"]
        async with self._sessions() as db:
            agent = await load_agent(db, job.agent_id, job.org_id)
            rows = await load_tools(db, job.agent_id)
            custom = build_tools(rows)
            tools = custom + _BUILT_IN
            event_set(
                provider=agent.llm_provider,
                model=agent.llm_model,
                tools_available=len(tools),
            )
            # Only reads may be repeated after a crash
            safe = {t.name for t in _BUILT_IN} | {
                t.name
                for t, row in zip(custom, rows)
                if row.type in ("http", "webhook") and row.http_method.upper() == "GET"
            }
            context = TenantContext(
                db=db,
                redis=self._redis,
                agent_id=job.agent_id,
                org_id=job.org_id,
                conversation_id=conversation_id,
                agent=agent,
                model=get_provider(agent.llm_provider, agent.llm_model).bind_tools(
                    tools
                ),
            )
            config: RunnableConfig = {
                "configurable": {"thread_id": f"{job.org_id}:conv:{conversation_id}"},
                "recursion_limit": 2 * MAX_ITERATIONS + 2,
            }
            yield build_chat_graph(tools, self._checkpointer), context, config, safe

    async def _turn_messages(
        self, graph: CompiledStateGraph, config: RunnableConfig, job: Job
    ) -> tuple[list[AIMessage], list[ToolMessage]]:
        """What the model and tools produced after this turn's message."""
        messages = (await graph.aget_state(config)).values.get("messages", [])
        start = next(
            (i for i, m in enumerate(messages) if m.id == job.id), len(messages)
        )
        turn = messages[start + 1 :]
        return (
            [m for m in turn if isinstance(m, AIMessage)],
            [m for m in turn if isinstance(m, ToolMessage)],
        )

    async def _record(self, job: Job, messages: list[ToolMessage]) -> None:
        for message in messages:
            run = _run_from(message)
            async with self._sessions() as db:
                written = await record_tool_call(
                    db,
                    job,
                    call_id=message.tool_call_id,
                    tool_id=run.tool_id,
                    tool_name=message.name,
                    input_data=run.input,
                    output=run.output,
                    status=run.status,
                    latency_ms=run.latency_ms,
                )
                if not written:
                    continue
                event_append(
                    "tool_calls",
                    {"name": message.name, "status": run.status, "ms": run.latency_ms},
                )
                if run.status != "success":
                    await log_event(
                        db,
                        job.org_id,
                        job.agent_id,
                        AnalyticEvent.TOOL_FAILURE,
                        {"tool_name": message.name, "status": run.status},
                        conversation_id=job.input["conversation_id"],
                    )

    async def _close_tool_calls(
        self,
        job: Job,
        graph: CompiledStateGraph | None = None,
        config: RunnableConfig | None = None,
    ) -> None:
        """
        A turn that ends on unanswered tool calls would make the provider reject
        every later message in the conversation. Answer them.
        """
        if graph is None:
            graph = build_chat_graph(_BUILT_IN, self._checkpointer)
            config = {
                "configurable": {
                    "thread_id": f"{job.org_id}:conv:{job.input['conversation_id']}"
                }
            }
        messages = (await graph.aget_state(config)).values.get("messages", [])
        calls = getattr(messages[-1], "tool_calls", None) if messages else None
        if calls:
            await graph.aupdate_state(
                config,
                {"messages": [_unknown_outcome(c) for c in calls]},
                as_node="tools",
            )


def _unknown_outcome(call: dict[str, Any]) -> ToolMessage:
    out = {
        "error": "Interrupted before a result was saved. The call may or may not have run. "
        "Do not repeat it; tell the user to check."
    }
    return ToolMessage(
        content=json.dumps(out),
        tool_call_id=call["id"],
        name=call["name"],
        artifact=ToolRun(
            tool_id=None, input=call["args"], output=out, status="failed", latency_ms=0
        ),
    )


def _run_from(message: ToolMessage) -> ToolRun:
    """ToolNode's own error messages (e.g. unknown tool) carry no artifact."""
    if isinstance(message.artifact, ToolRun):
        return message.artifact
    if isinstance(
        message.artifact, dict
    ):  # how a ToolRun comes back from the checkpoint
        return ToolRun(**message.artifact)
    detail: str = str(message.content)[:500]
    logger.warning(
        "tool call rejected before execution",
        extra={"tool": message.name, "detail": detail},
    )
    return ToolRun(
        tool_id=None, input={}, output={"error": detail}, status="failed", latency_ms=0
    )


async def stream(
    worker: Worker,
    sessions: async_sessionmaker[AsyncSession],
    redis: Redis,
    checkpointer: AsyncPostgresSaver,
    agent_id: str,
    org_id: str,
    conversation_id: str,
    user_message: str,
) -> AsyncIterator[tuple[str, Any]]:
    """
    Start a turn and return its (event_type, payload) events. The turn runs as its
    own task, so a client disconnect does not stop it.
    """
    async with sessions() as db:
        job = await start_turn(
            db,
            worker_id=worker.id,
            lease_s=worker.lease_s,
            org_id=org_id,
            agent_id=agent_id,
            conversation_id=conversation_id,
            content=user_message,
            request_id=get_request_id(),
        )
    if job is None:
        raise TurnInProgress

    events: asyncio.Queue = asyncio.Queue()
    handler = ChatTurn(sessions, redis, checkpointer, events)

    def finished(task: asyncio.Task) -> None:
        if not handler.finished:  # shutdown, lost lease or a crash
            events.put_nowait(("error", handler.failure or _INTERRUPTED))
        events.put_nowait((None, None))

    worker.submit(job, handler).add_done_callback(finished)

    async def _reader() -> AsyncIterator[tuple[str, Any]]:
        while True:
            event_type, payload = await events.get()
            if event_type is None:
                break
            yield event_type, payload

    return _reader()
