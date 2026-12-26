"""
Request-scoped observability: JSON logs, request IDs, and wide events.

- bind(**fields)        add fields to every log line of the current request/task
- wide_event(name)      one structured event per unit of work (chat turn, indexing run)
- event_set/add/...     record facts into the active wide event (no-ops if none)

Everything is stdlib. Contexts are ContextVars: a new asyncio task gets a *copy*
of its parent's context, so bind() inside a task never leaks back out, and a
wide event created inside a task is independent of the request that spawned it.
"""
import hmac
import json
import logging
import os
import sys
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from app.config import settings

# ASGI types spelled out here so this module only depends on starlette's helpers, not its typing aliases
Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("app.request")
event_logger = logging.getLogger("app.event")
db_logger = logging.getLogger("app.db")

_ctx: ContextVar[dict] = ContextVar("log_ctx", default={})
_event: ContextVar["Event | None"] = ContextVar("wide_event", default=None)

_STD_ATTRS = set(logging.makeLogRecord({}).__dict__) | {
    "message", "asctime", "color_message", "_wide",
}
_LEVELS = {"warning": "warn", "critical": "error"}
_QUIET_PATHS = ("/health",)
_MAX_LIST = 20  # cap per list field so one event can't grow without bound


# ── Context fields ────────────────────────────────────────────────────────────


def bind(**fields) -> None:
    """Add fields to every log line for the rest of this request, including tasks it spawns."""
    _ctx.set({**_ctx.get(), **fields})


def get_request_id() -> str | None:
    return _ctx.get().get("request_id")


# ── Wide events ───────────────────────────────────────────────────────────────


class Event:
    """Collects facts about one unit of work and emits them as a single log line."""

    def __init__(self, name: str):
        self.name = name
        self.fields: dict = {}
        self._t0 = time.perf_counter()
        self._stage: str | None = None
        self._stage_t0 = 0.0

    def stage(self, name: str) -> None:
        """Mark the start of a stage; the previous one is closed and timed."""
        self._close_stage()
        self._stage, self._stage_t0 = name, time.perf_counter()

    def _close_stage(self) -> None:
        if self._stage:
            ms = round((time.perf_counter() - self._stage_t0) * 1000)
            self.fields.setdefault("stage_ms", {})[self._stage] = ms
            self._stage = None

    def fail(self, exc: BaseException) -> None:
        self.fields["outcome"] = "error"
        self.fields["error_type"] = type(exc).__name__
        if self._stage:
            self.fields["failed_stage"] = self._stage

    def emit(self) -> None:
        self._close_stage()
        f = self.fields
        f.setdefault("outcome", "ok")
        f["duration_ms"] = round((time.perf_counter() - self._t0) * 1000)
        level = logging.INFO if f["outcome"] == "ok" else logging.WARNING
        event_logger.log(level, self.name, extra={"_wide": {"event": self.name, **f}})


@asynccontextmanager
async def wide_event(name: str):
    """Open a wide event for this task. Emitted exactly once, even on cancellation."""
    ev = Event(name)
    token = _event.set(ev)
    try:
        yield ev
    except BaseException as exc:  # includes CancelledError
        ev.fail(exc)
        raise
    finally:
        ev.emit()
        _event.reset(token)


def event_set(**kw) -> None:
    ev = _event.get()
    if ev:
        ev.fields.update(kw)


def event_setdefault(**kw) -> None:
    ev = _event.get()
    if ev:
        for k, v in kw.items():
            ev.fields.setdefault(k, v)


def event_add(key: str, n: int | float = 1) -> None:
    ev = _event.get()
    if ev:
        ev.fields[key] = ev.fields.get(key, 0) + n


def event_append(key: str, item: Any) -> None:
    ev = _event.get()
    if ev:
        items = ev.fields.setdefault(key, [])
        if len(items) < _MAX_LIST:
            items.append(item)
        else:
            ev.fields[f"{key}_dropped"] = ev.fields.get(f"{key}_dropped", 0) + 1


def event_stage(name: str) -> None:
    ev = _event.get()
    if ev:
        ev.stage(name)


def event_fail(exc: BaseException) -> None:
    ev = _event.get()
    if ev:
        ev.fail(exc)


def safe_stack(exc: BaseException) -> str:
    """Stack frames only. The usual traceback ends with str(exc), which can hold secrets."""
    return "".join(traceback.format_tb(exc.__traceback__))


def db_error(op: str, exc: BaseException) -> None:
    """Record a DB failure that the caller swallows (persistence helpers).

    Logs the exception type and only the first line of the driver message: no
    traceback, because traceback text ends with str(exc), which can carry
    SQL parameters (message text) or asyncpg's DETAIL line (failing row values).
    Also counts it on the active wide event and marks the turn as degraded.
    """
    orig = getattr(exc, "orig", exc)
    cause = (str(orig).splitlines() or [""])[0][:200]
    db_logger.error(
        "db operation failed",
        extra={"op": op, "error_type": type(exc).__name__, "cause": cause, "stack": safe_stack(exc)},
    )
    event_add("db_errors")
    event_setdefault(outcome="degraded")


# ── JSON logging ──────────────────────────────────────────────────────────────


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        extra = {k: v for k, v in record.__dict__.items() if k not in _STD_ATTRS}
        level = record.levelname.lower()
        entry = {
            **_ctx.get(),
            **extra,
            **(record.__dict__.get("_wide") or {}),
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": _LEVELS.get(level, level),
            "message": record.getMessage(),
            "service": "agent-core",
            "env": settings.environment,
            "logger": record.name,
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(), handlers=[handler], force=True
    )
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    access = logging.getLogger("uvicorn.access")  # replaced by our own request line
    access.handlers.clear()
    access.propagate = False
    for name in ("httpx", "httpcore"):  # one line per outbound call is noise
        logging.getLogger(name).setLevel(logging.WARNING)


# ── HTTP middleware ───────────────────────────────────────────────────────────


class RequestContextMiddleware:
    """Pure ASGI (not BaseHTTPMiddleware) so contextvars reach streaming bodies.

    The context is deliberately not reset on exit: uvicorn runs each request in
    its own task, and resetting would drop request_id from uvicorn's own
    crash log for the same request.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        secret = settings.internal_secret
        trusted = bool(secret) and hmac.compare_digest(
            headers.get("x-internal-secret", "").encode(), secret.encode()
        )
        incoming = headers.get("x-request-id", "")[:64] if trusted else ""
        request_id = incoming or str(uuid.uuid4())
        _ctx.set({"request_id": request_id})

        status_code, started, logged = 500, False, False
        t0 = time.perf_counter()

        def log_request() -> None:
            nonlocal logged
            if logged:
                return
            logged = True
            if scope["path"].endswith(_QUIET_PATHS):
                return
            logger.info("request", extra={
                "method": scope["method"], "path": scope["path"],
                "status": status_code,
                "duration_ms": round((time.perf_counter() - t0) * 1000),
            })

        async def send_with_id(message: Message) -> None:
            nonlocal status_code, started
            if message["type"] == "http.response.start":
                started = True
                status_code = message["status"]
                MutableHeaders(scope=message)["x-request-id"] = request_id
            await send(message)
            # Log when the response is complete, not when the app returns:
            # BackgroundTasks run after the body, inside the app call.
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                log_request()

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            if started:
                raise  # headers already sent; uvicorn logs it once, with request_id
            logger.exception("Unhandled error")
            await JSONResponse(
                {"errorCode": "INTERNAL_UNEXPECTED", "message": "Something went wrong",
                 "requestId": request_id},  # same shape as the NestJS filter
                status_code=500,
            )(scope, receive, send_with_id)
        finally:
            log_request()  # no-op if already logged; covers disconnects/crashes