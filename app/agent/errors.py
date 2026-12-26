"""
Turn a model-provider failure into something the widget can show.

classify(exc) -> Failure
    kind        what happened (goes on the chat_turn log line)
    code        the small set the widget switches on
    message     safe to show an end user: never names the provider or model
    retryable   whether the widget should offer "Try again"
    status      HTTP status from the provider, when there is one
    provider_code  short provider error code ("credit_balance_exhausted"), when present

Works on langchain's typed errors (langchain_core.exceptions.ModelError and its
subclasses, which langchain-openai / langchain-google-genai raise) and falls back to
status codes for anything untyped. The provider's message text is never returned:
it can echo parts of the prompt.
"""
from dataclasses import dataclass

import httpx
import psycopg
import sqlalchemy.exc
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelTimeoutError,
)

_UNAVAILABLE = "This assistant is temporarily unavailable. Please try again later."
_BUSY = "The assistant is busy right now. Please try again in a moment."
_RATE = "The assistant is getting a lot of requests right now. Please try again in a minute."
_LONG = "This conversation has become too long for me to continue. Please start a new chat."
_REFUSED = "I can't help with that request."
_INTERNAL = "Something went wrong. Please try again."

# kind -> (widget code, user message, retryable, needs someone on our side to act)
_KINDS: dict[str, tuple[str, str, bool, bool]] = {
    "quota_exhausted":  ("unavailable",  _UNAVAILABLE, False, True),
    "auth":             ("unavailable",  _UNAVAILABLE, False, True),
    "bad_model":        ("unavailable",  _UNAVAILABLE, False, True),
    "rate_limited":     ("rate_limited", _RATE,        True,  False),
    "overloaded":       ("busy",         _BUSY,        True,  False),
    "db_unavailable":   ("busy",         _BUSY,        True,  False),
    "context_too_long": ("too_long",     _LONG,        False, False),
    "refused":          ("refused",      _REFUSED,     False, False),
    "bad_request":      ("internal",     _INTERNAL,    False, True),
    "unknown":          ("internal",     _INTERNAL,    True,  False),
}

# Present in a 429 body when the account/project is out of quota or credit, as
# opposed to a per-minute limit. Gemini's daily free-tier limit shows up as
# "...PerDay...-FreeTier"; OpenAI as insufficient_quota / credit_balance_exhausted.
_QUOTA_MARKERS = ("insufficient_quota", "credit_balance", "perday", "per day")


class UnsupportedModelError(Exception):
    """The agent's provider/model pair cannot be right. Raised before any provider call."""


@dataclass(frozen=True)
class Failure:
    kind: str
    code: str
    message: str
    retryable: bool
    operator_action: bool
    status: int | None = None
    provider_code: str | None = None


def _chain(exc: BaseException, limit: int = 6):
    seen = 0
    while exc is not None and seen < limit:
        yield exc
        exc = exc.__cause__ or exc.__context__
        seen += 1


def _status(e: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        v = getattr(e, attr, None)
        if isinstance(v, int) and 100 <= v <= 599:
            return v
    resp = getattr(e, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def _provider_code(e: BaseException) -> str | None:
    # openai: .code ("credit_balance_exhausted"); google: .status ("RESOURCE_EXHAUSTED")
    for attr in ("code", "status"):
        v = getattr(e, attr, None)
        if isinstance(v, str) and v:
            return v[:60]
    return None


_CONTEXT_MARKERS = ("context_length_exceeded", "maximum context length", "context window", "input token count")
# Gemini reports a bad API key as 400 INVALID_ARGUMENT, not 401
_AUTH_MARKERS = ("api_key_invalid", "api key not valid", "invalid_api_key")


def _text(e: BaseException) -> str:
    return f"{e} {getattr(e, 'body', '')} {getattr(e, 'details', '')}".lower()


def _has(e: BaseException, markers: tuple[str, ...]) -> bool:
    t = _text(e)
    return any(m in t for m in markers)


def _is_quota(e: BaseException) -> bool:
    return _has(e, _QUOTA_MARKERS)


def _bad_request_kind(e: BaseException) -> str:
    if _has(e, _CONTEXT_MARKERS):
        return "context_too_long"
    if _has(e, _AUTH_MARKERS):
        return "auth"
    return "bad_request"


_DB_DOWN = (
    psycopg.OperationalError, psycopg.InterfaceError,                     # checkpointer pool
    sqlalchemy.exc.OperationalError, sqlalchemy.exc.InterfaceError,       # app sessions
)


def _kind_for(e: BaseException) -> str | None:
    if isinstance(e, UnsupportedModelError):
        return "bad_model"
    # our own database dropped the connection (not the model provider)
    if isinstance(e, _DB_DOWN) or getattr(e, "connection_invalidated", False):
        return "db_unavailable"
    # 1) langchain's typed errors, most specific first
    if isinstance(e, ContextOverflowError):
        return "context_too_long"
    if isinstance(e, ModelRefusalError):
        return "refused"
    if isinstance(e, ModelRateLimitError):
        return "quota_exhausted" if _is_quota(e) else "rate_limited"
    if isinstance(e, (ModelAuthenticationError, ModelPermissionDeniedError)):
        return "auth"
    if isinstance(e, ModelNotFoundError):
        return "bad_model"
    if isinstance(e, ModelInvalidRequestError):
        return _bad_request_kind(e)
    if isinstance(e, (ModelAPIError, ModelConnectionError, ModelTimeoutError)):
        return "overloaded"
    if isinstance(e, (httpx.TransportError, TimeoutError, ConnectionError)):
        return "overloaded"
    # 2) untyped: go by HTTP status
    s = _status(e)
    if s == 429:
        return "quota_exhausted" if _is_quota(e) else "rate_limited"
    if s in (401, 403):
        return "auth"
    if s == 404:
        return "bad_model"
    if s == 408 or (s is not None and s >= 500):
        return "overloaded"
    if s in (400, 422):
        return _bad_request_kind(e)
    return None


def classify(exc: BaseException) -> Failure:
    """Look through the cause chain (langchain wraps the SDK error) for the first
    error we recognise."""
    chain = list(_chain(exc))
    for e in chain:
        kind = _kind_for(e)
        if kind:
            code, message, retryable, op = _KINDS[kind]
            # langchain's wrapper drops the HTTP status; the SDK error underneath still has it
            status = next((v for v in map(_status, chain) if v), None)
            pcode = next((v for v in map(_provider_code, chain) if v), None)
            return Failure(kind, code, message, retryable, op, status, pcode)
    code, message, retryable, op = _KINDS["unknown"]
    return Failure("unknown", code, message, retryable, op)