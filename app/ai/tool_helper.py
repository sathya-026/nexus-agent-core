from __future__ import annotations

import json
import re
import time

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.runtime import get_runtime
from app.agent.context import TenantContext

from app.agent import tool_executor as Executor

_RESERVED = {"search_knowledge_base", "list_capabilities"}  # built-in tools

if TYPE_CHECKING:
    from app.db.tools import _ToolRow

@dataclass
class ToolRun:
    """Rides on ToolMessage.artifact — everything the planner persists per call."""
    tool_id: int | None
    input: dict
    output: dict
    status: str          # success | failed | timeout
    latency_ms: int


def _schema(row: "_ToolRow") -> dict[str, Any]:
    s = dict(row.parameters_schema or {})
    s.setdefault("type", "object")
    s.setdefault("properties", {})
    return s


def _make_tool(row: "_ToolRow", name: str) -> StructuredTool:
    async def _run(**kwargs: Any) -> tuple[str, ToolRun]:
        t0 = time.monotonic()
        agent_id = get_runtime(TenantContext).context.agent_id
        tool_id, res = await Executor.run_assigned_tool(agent_id, row.id, kwargs)
        run = ToolRun(
            tool_id=tool_id,
            input=kwargs,
            output=res.output,
            status=res.status,
            latency_ms=int((time.monotonic() - t0) * 1000),
        )
        return json.dumps(res.output), run  # (content for the LLM, artifact for us)

    return StructuredTool(
        name=name,
        description=row.description,
        args_schema=_schema(row),   # raw JSON Schema dict, no pydantic model needed
        coroutine=_run,
        response_format="content_and_artifact",
    )

def _base_name(name: str) -> str:
    # OpenAI: [a-zA-Z0-9_-], max 64. Gemini: must start with a letter or "_".
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    if not re.match(r"[a-zA-Z_]", safe):
        safe = f"_{safe}"
    return safe[:64]


def _model_names(rows: list["_ToolRow"]) -> list[str]:
    """One unique model-visible name per row. Clashing names all get the tool id."""
    bases = [_base_name(r.name) for r in rows]
    counts = Counter(bases)
    taken = _RESERVED | {b for b in bases if counts[b] == 1 and b not in _RESERVED}
    names = []
    for row, base in zip(rows, bases):
        name = base
        if counts[base] > 1 or base in _RESERVED:
            suffix = f"_{row.id}"
            name = base[: 64 - len(suffix)] + suffix
            while name in taken:
                suffix = f"_x{suffix}"
                name = base[: 64 - len(suffix)] + suffix
            taken.add(name)
        names.append(name)
    return names


def build_tools(rows: list["_ToolRow"]) -> list[StructuredTool]:
    return [_make_tool(r, n) for r, n in zip(rows, _model_names(rows))]


def unknown_tool_message(tc: dict[str, Any]) -> ToolMessage:
    out = {"error": f"Tool '{tc['name']}' not found"}
    return ToolMessage(
        content=json.dumps(out),
        tool_call_id=tc["id"],
        name=tc["name"],
        artifact=ToolRun(tool_id=None, output=out, status="failed", latency_ms=0),
    )
