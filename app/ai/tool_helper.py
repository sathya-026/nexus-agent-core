from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

from app.agent import tool_executor as Executor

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


def _make_tool(row: "_ToolRow") -> StructuredTool:
    async def _run(**kwargs: Any) -> tuple[str, ToolRun]:
        t0 = time.monotonic()
        res = await Executor.execute(row, kwargs)
        run = ToolRun(
            tool_id=row.id,
            input=kwargs,
            output=res.output,
            status=res.status,
            latency_ms=int((time.monotonic() - t0) * 1000),
        )
        return json.dumps(res.output), run  # (content for the LLM, artifact for us)

    return StructuredTool(
        name=row.name,
        description=row.description,
        args_schema=_schema(row),   # raw JSON Schema dict, no pydantic model needed
        coroutine=_run,
        response_format="content_and_artifact",
    )


def build_tools(rows: list["_ToolRow"]) -> list[StructuredTool]:
    return [_make_tool(r) for r in rows]


def unknown_tool_message(tc: dict[str, Any]) -> ToolMessage:
    out = {"error": f"Tool '{tc['name']}' not found"}
    return ToolMessage(
        content=json.dumps(out),
        tool_call_id=tc["id"],
        name=tc["name"],
        artifact=ToolRun(tool_id=None, output=out, status="failed", latency_ms=0),
    )