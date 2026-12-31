"""
Postgres-backed job queue. The only module that touches the `jobs` table
(schema owned by NestJS migrations).

Ownership rule: every write by a worker is guarded by (id, locked_by, attempts).
A worker that lost its lease matches zero rows and cannot change anything.
"""
import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Job:
    id: str
    org_id: str
    agent_id: str
    type: str
    input: dict[str, Any]
    attempts: int
    max_attempts: int
    worker_id: str
    request_id: str | None = None


_COLUMNS = "id, org_id, agent_id, type, input, attempts, max_attempts, locked_by, request_id"
_OWNED = "id = :id AND status = 'running' AND locked_by = :worker AND attempts = :attempts"


def _to_job(row: Any) -> Job:
    return Job(
        id=str(row.id),
        org_id=str(row.org_id),
        agent_id=str(row.agent_id),
        type=row.type,
        input=json.loads(row.input) if isinstance(row.input, str) else row.input,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        worker_id=row.locked_by,
        request_id=row.request_id,
    )


def _owner(job: Job) -> dict[str, Any]:
    return {"id": job.id, "worker": job.worker_id, "attempts": job.attempts}


async def claim(db: AsyncSession, worker_id: str, types: list[str], lease_s: int) -> Job | None:
    """Atomically take the oldest due job. SKIP LOCKED lets workers claim in parallel."""
    result = await db.execute(
        text(f"""
            UPDATE jobs
            SET status = 'running', attempts = attempts + 1, locked_by = :worker,
                lease_expires_at = now() + make_interval(secs => :lease), updated_at = now()
            WHERE id = (
                SELECT id FROM jobs
                WHERE status = 'queued' AND run_after <= now() AND type = ANY(:types)
                ORDER BY run_after
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING {_COLUMNS}
        """),
        {"worker": worker_id, "types": types, "lease": lease_s},
    )
    row = result.first()
    await db.commit()
    return _to_job(row) if row else None


async def heartbeat(db: AsyncSession, job: Job, lease_s: int) -> bool:
    """Extend the lease. False means this worker no longer owns the job."""
    result = await db.execute(
        text(f"""
            UPDATE jobs
            SET lease_expires_at = now() + make_interval(secs => :lease), updated_at = now()
            WHERE {_OWNED}
        """),
        {**_owner(job), "lease": lease_s},
    )
    await db.commit()
    return result.rowcount == 1


# The functions below do NOT commit: the caller commits them together with the
# job's own database writes, so the two can never disagree.


async def mark_succeeded(db: AsyncSession, job: Job) -> bool:
    result = await db.execute(
        text(f"""
            UPDATE jobs
            SET status = 'succeeded', error = NULL, locked_by = NULL,
                lease_expires_at = NULL, updated_at = now()
            WHERE {_OWNED}
        """),
        _owner(job),
    )
    return result.rowcount == 1


async def mark_failed(db: AsyncSession, job: Job, error: str) -> bool:
    result = await db.execute(
        text(f"""
            UPDATE jobs
            SET status = 'failed', error = :error, locked_by = NULL,
                lease_expires_at = NULL, updated_at = now()
            WHERE {_OWNED}
        """),
        {**_owner(job), "error": error},
    )
    return result.rowcount == 1


async def mark_retry(db: AsyncSession, job: Job, error: str, delay_s: float) -> bool:
    result = await db.execute(
        text(f"""
            UPDATE jobs
            SET status = 'queued', error = :error, locked_by = NULL, lease_expires_at = NULL,
                run_after = now() + make_interval(secs => :delay), updated_at = now()
            WHERE {_OWNED}
        """),
        {**_owner(job), "error": error, "delay": delay_s},
    )
    return result.rowcount == 1


async def release(db: AsyncSession, job: Job) -> None:
    """Hand a job back on shutdown without spending an attempt."""
    await db.execute(
        text(f"""
            UPDATE jobs
            SET status = 'queued', attempts = attempts - 1, locked_by = NULL,
                lease_expires_at = NULL, updated_at = now()
            WHERE {_OWNED}
        """),
        _owner(job),
    )
    await db.commit()


async def lock_expired(db: AsyncSession, limit: int = 20) -> list[Job]:
    """Jobs whose worker stopped heartbeating. Rows stay locked until the caller commits."""
    result = await db.execute(
        text(f"""
            SELECT {_COLUMNS} FROM jobs
            WHERE status = 'running' AND lease_expires_at < now()
            ORDER BY lease_expires_at
            FOR UPDATE SKIP LOCKED
            LIMIT :limit
        """),
        {"limit": limit},
    )
    return [_to_job(row) for row in result.fetchall()]


async def purge_succeeded(db: AsyncSession, older_than_days: int = 7) -> None:
    """Failed rows are kept for debugging."""
    await db.execute(
        text("""
            DELETE FROM jobs
            WHERE status = 'succeeded' AND updated_at < now() - make_interval(days => :days)
        """),
        {"days": older_than_days},
    )
