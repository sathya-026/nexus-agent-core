import time
from app.core.observability import event_add, event_set

from langchain_core.tools import tool
from langgraph.runtime import get_runtime

from app.agent.query_router.cache import get_or_build_route_cache

from app.ai.tool_helper import ToolRun
from app.common.constants import AnalyticEvent
from app.db.analytics import log_event
from app.retrieval.retriever import retrieve, format_context_for_prompt



# TenantContext imported lazily to avoid a circular import — graph.py imports
# from this module's build_tools(), and would import TenantContext from graph.py.
# If that bites you, move TenantContext into its own app/agent/context.py and
# have both graph.py and tools.py import it from there instead.
from app.agent.context import TenantContext


@tool(response_format="content_and_artifact")
async def search_knowledge_base(query: str) -> tuple[str, ToolRun]:
    """Search this agent's knowledge base for information relevant to the
    user's question. Call this whenever the user asks something that might
    be answered by uploaded documents — write a self-contained enhanced query based
    on what they're actually asking, using conversation context if needed."""
    ctx = get_runtime(TenantContext).context

    t0 = time.monotonic()
    chunks = await retrieve(ctx.db, agent_id=ctx.agent_id, query=query)
    hit = bool(chunks)
    event_add("rag_searches")
    event_set(rag_hit=hit, rag_chunks=len(chunks))

    if not hit:
        await log_event(
            ctx.db, ctx.org_id, ctx.agent_id, AnalyticEvent.RAG_MISS,
            {"query": query}, conversation_id=ctx.conversation_id,
        )
        content = "No relevant information found in the knowledge base."
    else:
        content = format_context_for_prompt(chunks)

    run = ToolRun(
        tool_id=None,
        input={"query": query},
        output={"hit": hit, "chunks_returned": len(chunks)},
        status="success",
        latency_ms=int((time.monotonic() - t0) * 1000),
    )
    return content, run


@tool(response_format="content_and_artifact")
async def list_capabilities() -> tuple[str, ToolRun]:
    """Describe what you can do — list your available tools and knowledge
    base documents. Call this when the user asks what you can help with,
    what tools or documents you have, or similar capability questions."""

    t0 = time.monotonic()
    ctx = get_runtime(TenantContext).context
    cached = await get_or_build_route_cache(ctx.db, ctx.redis, ctx.agent_id)

    lines: list[str] = []
    if cached["tool_names"]:
        lines.append("**Tools I can use:**")
        lines += [f"- {n}: {d}" for n, d in zip(cached["tool_names"], cached["tool_descriptions"])]
    if cached["doc_names"]:
        lines.append("**Documents I can reference:**")
        lines += [f"- {n}: {d}" for n, d in zip(cached["doc_names"], cached["doc_descriptions"])]
    content = "\n".join(lines) if lines else "I don't have any tools or documents configured yet."

    run = ToolRun(
        tool_id=None,
        input={},
        output={"tool_count": len(cached["tool_names"]), "doc_count": len(cached["doc_names"])},
        status="success",
        latency_ms=int((time.monotonic() - t0) * 1000),
    )
    return content, run