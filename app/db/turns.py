"""
Rows belonging to a chat turn. A turn is a `jobs` row of type chat_turn, so
"one active turn per conversation" and crash recovery come from the queue.
"""
import json
import uuid
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.jobs.queue import Job

CHAT_TURN = "chat_turn"


async def start_turn(
    db: AsyncSession,
    *,
    worker_id: str,
    lease_s: int,
    org_id: str,
    agent_id: str,
    conversation_id: str,
    content: str,
    request_id: str | None,
    replace_last: bool = False,
) -> Job | None:
    """
    Save the user's message and the turn's job in one transaction, already held by
    this process. None if the conversation still has a turn in progress.
    """
    job_id = str(uuid.uuid4())
    # One statement, so one round trip. The message id is taken from its sequence up
    # front because the job's input needs it. No text in input: it is logged.
    # A conflicting job inserts nothing, and the message is only inserted from the job.
    result = await db.execute(
        text("""
            WITH job AS (
                INSERT INTO jobs (id, org_id, agent_id, type, input, status, attempts, max_attempts,
                                  locked_by, lease_expires_at, dedupe_key, request_id)
                VALUES (:id, :org_id, :agent_id, :type,
                        jsonb_strip_nulls(jsonb_build_object(
                            'conversation_id', CAST(:conversation_key AS text),
                            'user_message_id', nextval('messages_id_seq'),
                            'replaces_message_id', CASE WHEN CAST(:replace_last AS boolean) THEN (
                                SELECT id FROM messages
                                WHERE conversation_id = :conversation_id AND role = 'user'
                                ORDER BY sequence_number DESC LIMIT 1
                            ) END)),
                        'running', 1, 3,
                        :worker, now() + make_interval(secs => :lease), :dedupe, :request_id)
                ON CONFLICT (dedupe_key) WHERE status IN ('queued', 'running') DO NOTHING
                RETURNING input
            ), message AS (
                INSERT INTO messages (id, conversation_id, role, content)
                SELECT CAST(input ->> 'user_message_id' AS bigint), :conversation_id, 'user', :content
                FROM job
            )
            SELECT input FROM job
        """),
        {
            "id": job_id, "org_id": org_id, "agent_id": agent_id, "type": CHAT_TURN,
            "worker": worker_id, "lease": lease_s,
            "dedupe": f"{CHAT_TURN}:{conversation_id}", "request_id": request_id,
            "conversation_id": conversation_id, "conversation_key": conversation_id,
            "content": content, "replace_last": replace_last,
        },
    )
    row = result.first()
    if row is None:
        await db.rollback()
        return None
    await db.commit()
    return Job(
        id=job_id, org_id=org_id, agent_id=agent_id, type=CHAT_TURN, input=row.input,
        attempts=1, max_attempts=3, worker_id=worker_id, request_id=request_id,
    )


async def load_turn(db: AsyncSession, job: Job, max_age_s: int) -> Any | None:
    """The user's text, and whether the turn is too old to still be worth answering."""
    result = await db.execute(
        text("""
            SELECT m.content, j.created_at < now() - make_interval(secs => :age) AS expired
            FROM jobs j
            JOIN messages m ON m.id = :message_id AND m.conversation_id = :conversation_id
            WHERE j.id = :job_id
        """),
        {
            "job_id": job.id, "age": max_age_s,
            "message_id": job.input["user_message_id"],
            "conversation_id": job.input["conversation_id"],
        },
    )
    return result.first()


async def replaced_content(db: AsyncSession, conversation_id: str, message_id: int) -> Any | None:
    """The message an edit replaces. None once it has been removed."""
    result = await db.execute(
        text("SELECT content FROM messages WHERE id = :id AND conversation_id = :conversation_id"),
        {"id": message_id, "conversation_id": conversation_id},
    )
    return result.first()


async def delete_replaced(
    db: AsyncSession, conversation_id: str, first_id: int, new_id: int
) -> None:
    """Remove the edited message and everything it led to, up to the new message."""
    params = {"conversation_id": conversation_id, "first": first_id, "new": new_id}
    doomed = """
        SELECT id FROM messages
        WHERE conversation_id = :conversation_id
          AND sequence_number >= (SELECT sequence_number FROM messages WHERE id = :first)
          AND sequence_number < (SELECT sequence_number FROM messages WHERE id = :new)
    """
    await db.execute(text(f"DELETE FROM tool_calls WHERE message_id IN ({doomed})"), params)
    removed = await db.execute(text(f"DELETE FROM messages WHERE id IN ({doomed}) RETURNING role"), params)
    counted = sum(row.role == "assistant" for row in removed.fetchall())
    # message_count goes up once per saved reply. total_tokens stays: those were spent
    await db.execute(
        text("UPDATE conversations SET message_count = GREATEST(message_count - :n, 0) WHERE id = :id"),
        {"n": counted, "id": conversation_id},
    )
    await db.commit()


async def request_stop(db: AsyncSession, conversation_id: str) -> bool:
    """Flag the conversation's unfinished turn. Whoever runs it sees the flag."""
    result = await db.execute(
        text("""
            UPDATE jobs SET result = jsonb_set(COALESCE(result, '{}'), '{stop}', 'true'), updated_at = now()
            WHERE dedupe_key = :dedupe AND status IN ('queued', 'running')
        """),
        {"dedupe": f"{CHAT_TURN}:{conversation_id}"},
    )
    await db.commit()
    return result.rowcount == 1


async def stop_requested(db: AsyncSession, job_id: str) -> bool:
    result = await db.execute(
        text("SELECT result->>'stop' FROM jobs WHERE id = :id"), {"id": job_id}
    )
    return result.scalar_one_or_none() == "true"


async def insert_message(
    db: AsyncSession,
    conversation_id: str,
    role: str,
    content: str | None,
    tokens_used: int | None = None,
    latency_ms: int | None = None,
) -> int:
    """Does not commit. sequence_number is set by the Postgres trigger."""
    result = await db.execute(
        text("""
            INSERT INTO messages (conversation_id, role, content, tokens_used, latency_ms)
            VALUES (:conversation_id, :role, :content, :tokens_used, :latency_ms)
            RETURNING id
        """),
        {
            "conversation_id": conversation_id, "role": role, "content": content,
            "tokens_used": tokens_used, "latency_ms": latency_ms,
        },
    )
    return result.scalar_one()


async def record_tool_call(
    db: AsyncSession,
    job: Job,
    *,
    call_id: str,
    tool_id: int | None,
    tool_name: str,
    input_data: dict,
    output: dict,
    status: str,
    latency_ms: int,
) -> bool:
    """
    Write a tool call's rows once, however many times the turn is run. The call id
    is noted on the job in the same transaction. False: already recorded, or this
    process no longer owns the turn.
    """
    claimed = await db.execute(
        text("""
            UPDATE jobs
            SET result = jsonb_set(
                    COALESCE(result, '{}'), '{recorded}',
                    COALESCE(result->'recorded', '[]') || to_jsonb(CAST(:call_id AS text)))
            WHERE id = :id AND status = 'running' AND locked_by = :worker AND attempts = :attempts
              AND NOT jsonb_exists(COALESCE(result->'recorded', '[]'), :call_id)
        """),
        {"id": job.id, "worker": job.worker_id, "attempts": job.attempts, "call_id": call_id},
    )
    if claimed.rowcount != 1:
        await db.rollback()
        return False

    message_id = await insert_message(db, job.input["conversation_id"], "tool", None)
    await db.execute(
        text("""
            INSERT INTO tool_calls (message_id, tool_id, tool_name, input, output, status, latency_ms)
            VALUES (:message_id, :tool_id, :tool_name, :input, :output, :status, :latency_ms)
        """),
        {
            "message_id": message_id, "tool_id": tool_id, "tool_name": tool_name,
            "input": json.dumps(input_data), "output": json.dumps(output),
            "status": status, "latency_ms": latency_ms,
        },
    )
    await db.commit()
    return True


async def save_reply(
    db: AsyncSession,
    conversation_id: str,
    content: str | None,
    *,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    latency_ms: int | None = None,
) -> None:
    """Does not commit: the worker commits this with the job's status."""
    await insert_message(db, conversation_id, "assistant", content, completion_tokens, latency_ms)
    await db.execute(
        text("""
            UPDATE conversations
            SET total_tokens = total_tokens + :tokens, message_count = message_count + 1,
                last_message_at = NOW()
            WHERE id = :id
        """),
        {"id": conversation_id, "tokens": total_tokens},
    )
