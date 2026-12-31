from typing import Awaitable, Callable, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from app.jobs.queue import Job

# Writes a job's results. Runs in the same transaction that marks it succeeded.
Commit = Callable[[AsyncSession], Awaitable[None]]


class PermanentJobError(Exception):
    """Retrying cannot help (unsupported file, no text, ...)."""


class JobHandler(Protocol):
    async def run(self, job: Job) -> Commit:
        """Do the slow work without writing results. Must be safe to run again."""

    async def on_failed(self, db: AsyncSession, job: Job, error: str) -> None:
        """Writes for a final failure. Same transaction as marking the job failed; no commit."""

    async def after(self, job: Job, succeeded: bool, error: str | None) -> None:
        """Best-effort side effects once the outcome is committed."""
