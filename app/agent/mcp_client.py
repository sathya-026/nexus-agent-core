"""
Minimal MCP client over HTTP, ported from NestJS McpService.

One session per call: initialize -> notifications/initialized -> tools/call.
No retries (a tool may have side effects). Error messages raised from here are
safe to show the model: they never contain header values.
"""
import asyncio
import json
from typing import Any

import httpx

from app.agent.url_guard import UnsafeUrlError, assert_public_url
from app.config import settings

PROTOCOL_VERSION = "2024-11-05"
MAX_RESPONSE_BYTES = 1_000_000


class McpError(Exception):
    def __init__(self, message: str, status: str = "failed") -> None:
        super().__init__(message)
        self.status: str = status


async def call_tool(
    url: str,
    headers: dict[str, str],
    tool_name: str,
    arguments: dict[str, Any],
    internal: bool,
) -> tuple[dict[str, Any], bool]:
    """Returns (output, is_error). Raises McpError for everything else."""
    if internal:
        headers = _with_internal_secret(headers)
    elif not settings.mcp_allow_private_urls:
        try:
            await assert_public_url(url)
        except UnsafeUrlError as exc:
            raise McpError(str(exc)) from None

    secrets = _secret_values(headers)
    try:
        # follow_redirects is off by default, so a 3xx is treated as a failure
        async with httpx.AsyncClient(timeout=None) as client:
            init, session_id = await _post(
                client, url, headers,
                {
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "nexus", "version": "1.0.0"},
                    },
                },
            )
            version = init.get("protocolVersion") if init else None
            if not isinstance(version, str):
                raise McpError("MCP server returned an invalid initialize response")

            session_headers = {**headers, "MCP-Protocol-Version": version}
            if session_id:
                session_headers["MCP-Session-Id"] = session_id

            await _post(
                client, url, session_headers,
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            result, _ = await _post(
                client, url, session_headers,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                },
            )
    except McpError as exc:
        raise McpError(_redact(str(exc), secrets), exc.status) from None
    except (TimeoutError, httpx.TimeoutException):
        raise McpError("MCP server request timed out", "timeout") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        raise McpError("Unable to reach MCP server") from None
    except ValueError:  # bad JSON or bad UTF-8
        raise McpError("MCP server returned an invalid response") from None

    if result is None:
        raise McpError("MCP server returned no result")
    return _redact(_normalise(result), secrets), bool(result.get("isError"))


def _with_internal_secret(headers: dict[str, str]) -> dict[str, str]:
    secret = settings.mcp_internal_secret
    if not secret:
        raise McpError("Internal MCP is not configured")
    name = settings.mcp_internal_secret_header
    # header names are case-insensitive: drop any stored variant first
    kept = {k: v for k, v in headers.items() if k.lower() != name.lower()}
    return {**kept, name: secret}


async def _post(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """One JSON-RPC message. Returns (result, session id)."""
    request_headers = {
        **headers,
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    # total deadline per request, including reading the body
    async with asyncio.timeout(settings.mcp_request_timeout_ms / 1000):
        async with client.stream("POST", url, headers=request_headers, json=payload) as response:
            if not response.is_success:
                raise McpError(f"MCP server request failed with status {response.status_code}")
            session_id = response.headers.get("mcp-session-id")
            if "id" not in payload:  # notification: nothing to read
                return None, session_id
            message = await _read_reply(response, payload["id"])

    if "error" in message:
        error = message["error"]
        detail = error.get("message") if isinstance(error, dict) else None
        raise McpError(f"MCP server error: {str(detail or 'request failed')[:500]}")
    result = message.get("result")
    if not isinstance(result, dict):
        raise McpError("MCP server returned an invalid response")
    return result, session_id


def _is_reply(message: Any, request_id: int) -> bool:
    return isinstance(message, dict) and message.get("id") == request_id and "method" not in message


async def _read_reply(response: httpx.Response, request_id: int) -> dict[str, Any]:
    """Reads a JSON body, or an SSE stream until the matching reply arrives."""
    is_sse = "text/event-stream" in response.headers.get("content-type", "")
    buffer = b""
    data: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > MAX_RESPONSE_BYTES:
            raise McpError("MCP response is too large")
        buffer += chunk
        if not is_sse:
            continue
        *lines, buffer = buffer.split(b"\n")
        for raw in lines:
            line = raw.rstrip(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:  # blank line ends an event
                message = json.loads(b"\n".join(data))
                data = []
                if _is_reply(message, request_id):
                    return message

    if is_sse:  # stream closed without a trailing blank line
        if buffer.startswith(b"data:"):
            data.append(buffer[5:].strip())
        buffer = b"\n".join(data)
    message = json.loads(buffer) if buffer else None
    if not _is_reply(message, request_id):
        raise McpError("MCP server returned no matching reply")
    return message


def _normalise(result: dict[str, Any]) -> dict[str, Any]:
    """MCP CallToolResult -> the same dict shape HTTP tools produce."""
    output: dict[str, Any]
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        output = structured
    else:
        parts: list[str] = []
        for block in result.get("content") or []:
            if not isinstance(block, dict):
                continue
            resource = block.get("resource")
            text = block.get("text")
            if text is None and isinstance(resource, dict):
                text = resource.get("text")
            parts.append(str(text) if text is not None else f"[{block.get('type', 'unknown')} content omitted]")
        joined = "\n".join(parts)
        try:
            parsed = json.loads(joined)
        except ValueError:
            parsed = None
        output = parsed if isinstance(parsed, dict) else {"result": joined}

    if result.get("isError"):
        return {"error": "The tool reported an error.", "detail": output}
    return output


def _secret_values(headers: dict[str, str]) -> list[str]:
    values: set[str] = set()
    for value in headers.values():
        # the whole value, and the token after a scheme such as "Bearer "
        for candidate in (str(value), str(value).split(" ")[-1]):
            if len(candidate) >= 8:
                values.add(candidate)
    return sorted(values, key=len, reverse=True)


def _redact(value: Any, secrets: list[str]) -> Any:
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, dict):
        return {_redact(k, secrets): _redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, secrets) for v in value]
    return value