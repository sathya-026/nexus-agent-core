"""
What the model is sent from a conversation. The checkpoint keeps every message in
full; only this view of it is trimmed.

- Whole turns only (a visitor's message and everything it led to), so a tool call
  is never separated from its result.
- Old turns are dropped in batches: past `max_tokens`, cut down to `keep_tokens`.
  The start of the history then stays put for several turns, which lets the
  provider's prompt cache work.
- The turn being answered is always sent.

Token counts are estimates (about four characters each).
"""
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

_CHARS_PER_TOKEN = 4


def _shorten(message: BaseMessage, max_tokens: int) -> BaseMessage:
    if not isinstance(message, ToolMessage):
        return message
    text = message.text
    limit = max_tokens * _CHARS_PER_TOKEN
    if len(text) <= limit:
        return message
    note = f"\n[Result shortened: first {limit} of {len(text)} characters shown]"
    return message.model_copy(update={"content": text[:limit] + note})


def model_view(
    messages: list[BaseMessage], *, max_tokens: int, keep_tokens: int, tool_result_tokens: int
) -> list[BaseMessage]:
    turns: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, HumanMessage) or not turns:
            turns.append([])
        turns[-1].append(_shorten(message, tool_result_tokens))

    # Worked out afresh from the first turn every time: the same history always
    # cuts at the same place, so nothing about the cut has to be stored.
    sizes = [count_tokens_approximately(turn) for turn in turns]
    start = total = 0
    for end, size in enumerate(sizes):
        total += size
        if total > max_tokens:
            while start < end and total > keep_tokens:
                total -= sizes[start]
                start += 1
    return [message for turn in turns[start:] for message in turn]
