from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import db_error


@dataclass
class _ToolRow:
    id: int
    name: str
    description: str
    type: str
    endpoint_url: str
    http_method: str
    headers_encrypted: dict
    parameters_schema: dict
    mcp_tool_name: str | None
    mcp_endpoint_url: str | None
    mcp_headers_encrypted: dict


# The only source of what an agent may call. Used for discovery and for the
# re-check at execution time, so the two can't drift apart.
_ASSIGNED_TOOLS_SQL = """
    SELECT t.id, t.name,
           COALESCE(NULLIF(ag.description_override, ''), t.description) AS description,
           t.type, t.endpoint_url, t.http_method, t.headers, t.parameters_schema,
           t.mcp_tool_name,
           m.endpoint_url AS mcp_endpoint_url,
           m.headers      AS mcp_headers
    FROM   agent_tools ag
    JOIN   agents a ON a.id = ag.agent_id
    JOIN   tools  t ON t.id = ag.tool_id AND t.org_id = a.org_id
    LEFT JOIN mcp m ON m.id = t.mcp_server_id AND m.org_id = a.org_id
    WHERE  ag.agent_id = :agent_id
      AND  a.is_active
      AND  ag.is_enabled
      AND  t.is_active
      AND  (
             t.type IN ('http', 'webhook')
             OR (
                  m.status
                  AND t.mcp_tool_name <> ''
                  AND (t.type, m.server_type) IN
                      (('mcp_internal', 'internal'), ('mcp_external', 'external'))
                )
           )
"""


def _to_row(row) -> _ToolRow:
    return _ToolRow(
        id=row.id,
        name=row.name,
        description=row.description or row.name,
        type=row.type,
        endpoint_url=row.endpoint_url,
        http_method=row.http_method,
        headers_encrypted=row.headers or {},
        parameters_schema=row.parameters_schema or {},
        mcp_tool_name=row.mcp_tool_name,
        mcp_endpoint_url=row.mcp_endpoint_url,
        mcp_headers_encrypted=row.mcp_headers or {},
    )


async def load_tools(db: AsyncSession, agent_id: str) -> list[_ToolRow]:
    try:
        result = await db.execute(
            text(_ASSIGNED_TOOLS_SQL + " ORDER BY t.id"), {"agent_id": agent_id}
        )
        return [_to_row(r) for r in result.fetchall()]
    except Exception as e:
        db_error("load_tools", e)
        await db.rollback()
        raise


async def load_tool(db: AsyncSession, agent_id: str, tool_id: int) -> _ToolRow | None:
    """Fresh read just before execution. None means the agent may no longer call it."""
    try:
        result = await db.execute(
            text(_ASSIGNED_TOOLS_SQL + " AND t.id = :tool_id"),
            {"agent_id": agent_id, "tool_id": tool_id},
        )
        row = result.fetchone()
        return _to_row(row) if row else None
    except Exception as e:
        db_error("load_tool", e)
        await db.rollback()
        raise